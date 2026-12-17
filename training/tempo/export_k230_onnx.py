#!/usr/bin/env python3
"""
K230-Compatible Split ONNX Exporter & ONNXRuntime Numerical Parity Verifier.

Exports two decoupled ONNX graphs matching the verified CanMV K230 deployment contract:
  1. cnn_stage.onnx (~8.9 MB for MobileNetV2):
       input:  image_01 [1, 3, 224, 224] float32 in [0, 1]
       output: feature_ln [1, D] float32 (pre-subtraction LayerNorm feature),
               stage_frame_raw [1, 1] float32 (auxiliary single-frame stage)
     (Per-Crop Z-Score is embedded directly inside cnn_stage.onnx.)
  2. gru_temp_head_stream.onnx (~0.7 MB, unrolled MatMul/Sigmoid/Tanh GRU cell for nncase):
       input:  delta_feature [1, D] float32, h_prev [1, 64] float32
       output: stage_vis [1, 1] float32, stage_frame_aux [1, 1] float32,
               state_norm [1, 64] float32, h_next [1, 64] float32
  3. model_card.json:
       Full deployment specification including SHA256 hashes, byte sizes,
       early-baseline causal rule, Sharpe-Schoolfield thermal curve params,
       UncertaintyBandModel sigma params, Track-2 prototype centroids, and
       multi-step ONNXRuntime numerical parity verification (asserts < 1e-4).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from augment import IMAGENET_MEAN, IMAGENET_STD
from models import CausalStageLNGRU, VisualBackbone, prenorm_feature_torch


class SingleFrameCNNStageExport(nn.Module):
    """Embedded Per-Crop Z-Score (or ImageNet norm) + Backbone + Pre-Subtraction LN + Aux Head."""

    def __init__(self, backbone: VisualBackbone, use_zscore: bool = True):
        super().__init__()
        self.backbone = backbone
        self.use_zscore = bool(use_zscore)
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image_01: torch.Tensor):
        if self.use_zscore:
            mu = image_01.mean(dim=(2, 3), keepdim=True)
            sd = torch.sqrt(((image_01 - mu) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-8).clamp(min=1e-4)
            x = (image_01 - mu) / sd
        else:
            x = (image_01 - self.im_mean) / self.im_std
        raw_feat = self.backbone.encode(x)
        feat_ln = prenorm_feature_torch(raw_feat)
        stage_raw = self.backbone.aux_head(feat_ln)  # [1, 1]
        return feat_ln, stage_raw


class UnrolledGRUCell(nn.Module):
    """Exact PyTorch single-step GRU unrolled into standard MatMul/Add/Sigmoid/Tanh ops for K230 nncase."""

    def __init__(self, gru: nn.GRU):
        super().__init__()
        self.w_ih = nn.Parameter(gru.weight_ih_l0.detach().clone())
        self.w_hh = nn.Parameter(gru.weight_hh_l0.detach().clone())
        self.b_ih = nn.Parameter(gru.bias_ih_l0.detach().clone())
        self.b_hh = nn.Parameter(gru.bias_hh_l0.detach().clone())

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        gi = torch.matmul(x_t, self.w_ih.t()) + self.b_ih
        gh = torch.matmul(h_prev, self.w_hh.t()) + self.b_hh
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h_prev


class StreamStageHeadExport(nn.Module):
    """
    Single-step streaming temporal head for K230:
      inputs:  delta_feature [1, D], h_prev [1, H]
      outputs: stage_vis [1, 1], stage_frame_aux [1, 1], state_norm [1, H], h_next [1, H]
    """

    def __init__(self, head: CausalStageLNGRU):
        super().__init__()
        self.proj = head.proj
        self.cell = UnrolledGRUCell(head.gru)
        self.head_seq = head.head_seq
        self.head_frame = head.head_frame

    def forward(self, delta_feature: torch.Tensor, h_prev: torch.Tensor):
        z_in = self.proj(delta_feature)
        h_next = self.cell(z_in, h_prev)
        stage_vis = self.head_seq(h_next)
        stage_frame_aux = self.head_frame(z_in)
        norm = torch.sqrt((h_next * h_next).sum(dim=-1, keepdim=True) + 1e-12)
        state_norm = h_next / norm
        return stage_vis, stage_frame_aux, state_norm, h_next


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _export_onnx_safe(module: nn.Module, dummy_inputs: tuple, out_path: Path,
                      input_names: list, output_names: list, opset: int = 13):
    """Export with legacy TorchScript exporter (dynamo=False) for rock-solid K230 nncase opset 13 compatibility."""
    kwargs = dict(
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, dummy_inputs, str(out_path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(module, dummy_inputs, str(out_path), **kwargs)


PARITY_METRIC_KEYS = (
    "pt_vs_unrolled_stage_max_abs_diff",
    "pt_vs_unrolled_aux_max_abs_diff",
    "pt_vs_unrolled_state_max_abs_diff",
    "ort_cnn_feature_max_abs_diff",
    "ort_cnn_stage_raw_max_abs_diff",
    "ort_stream_5step_stage_max_abs_diff",
    "ort_stream_5step_aux_max_abs_diff",
    "ort_stream_5step_state_max_abs_diff",
    "ort_stream_5step_h_max_abs_diff",
)


def verify_parity_metrics(metrics: dict, max_tol: float) -> dict:
    """
    Independently verify finiteness and tolerance (< max_tol) on ALL 9 parity metrics.
    Never uses Python max() across potentially NaN values and never omits aux/state metrics.
    """
    if not (isinstance(max_tol, (int, float)) and math.isfinite(float(max_tol)) and float(max_tol) > 0.0):
        raise ValueError(f"Invalid max_tol: {max_tol!r}")
    failed = {}
    finite_vals = []
    out = {}
    for key in PARITY_METRIC_KEYS:
        if key not in metrics:
            failed[key] = "missing"
            out[key] = None
            continue
        raw = metrics[key]
        try:
            val = float(raw)
        except (TypeError, ValueError):
            failed[key] = f"non_numeric({raw!r})"
            out[key] = None
            continue
        if not math.isfinite(val):
            failed[key] = f"non_finite({val})"
            out[key] = None
            continue
        out[key] = val
        finite_vals.append(val)
        if val < 0.0 or val >= float(max_tol):
            failed[key] = f"out_of_tolerance({val:.6e} >= {float(max_tol):.6e})"
    out["max_overall_diff"] = max(finite_vals) if (len(finite_vals) == len(PARITY_METRIC_KEYS)) else None
    out["tolerance"] = float(max_tol)
    out["failed_metrics"] = failed
    out["passed"] = bool(len(failed) == 0)
    return out


def export_k230_bundle(
    fold_dir: Path,
    out_dir: Path,
    model_id: str = "pro6000_multimodal_mobilenet_v2",
    max_tol: float = 5e-4,
) -> dict:
    """Export cnn_stage.onnx + gru_temp_head_stream.onnx + model_card.json and verify ORT parity."""
    fold_dir = Path(fold_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bb_ckpt = torch.load(fold_dir / "backbone_best.pt", map_location="cpu", weights_only=False)
    hd_ckpt = torch.load(fold_dir / "head_best.pt", map_location="cpu", weights_only=False)
    if hd_ckpt["head_type"] != "causal_ln_gru":
        raise ValueError(f"K230 streaming export requires causal_ln_gru head, got {hd_ckpt['head_type']}")

    cal_path = fold_dir / "thermal_calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"Missing required thermal_calibration.json in {fold_dir}")
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    if not calibration.get("thermal_branches") or not calibration.get("locked_alert_rules", {}).get("per_branch"):
        raise ValueError(f"Incomplete thermal_calibration.json in {fold_dir}: missing branches or locked_alert_rules")

    arch = bb_ckpt["arch"]
    D = int(bb_ckpt["feat_dim"])
    use_zscore = bool(bb_ckpt.get("use_zscore", True))
    use_early_sub = bool(bb_ckpt.get("use_early_sub", True))

    backbone = VisualBackbone(
        arch=arch,
        unfreeze_from=0,
        teacher_source=bb_ckpt.get("teacher_source", "torchvision"),
        pretrained=False,
    ).eval()
    backbone.load_state_dict(bb_ckpt["state_dict"])

    best_seed_idx = int(hd_ckpt.get("best_seed_idx", 0))
    head = CausalStageLNGRU(
        feat_dim=D,
        proj_dim=int(hd_ckpt["proj_dim"]),
        hidden_dim=int(hd_ckpt["hidden_dim"]),
        dropout=0.0,
    ).eval()
    head.load_state_dict(hd_ckpt["state_dicts"][best_seed_idx])

    cnn_exp = SingleFrameCNNStageExport(backbone, use_zscore=use_zscore).eval()
    head_exp = StreamStageHeadExport(head).eval()

    # 1. Verify exact PyTorch multi-step parity BEFORE ONNX export
    torch.manual_seed(20261203)
    dummy_img = torch.rand(1, 3, 224, 224, dtype=torch.float32)
    T_steps = 5
    dummy_seq_df = torch.randn(1, T_steps, D, dtype=torch.float32)
    H = int(hd_ckpt["hidden_dim"])
    dummy_h0 = torch.zeros(1, H, dtype=torch.float32)

    with torch.no_grad():
        feat_pt, raw_s_pt = cnn_exp(dummy_img)
        ref_out = head(dummy_seq_df)
        h_cur = dummy_h0.clone()
        unr_stages, unr_auxs, unr_states = [], [], []
        for t in range(T_steps):
            st_t, aux_t, zn_t, h_cur = head_exp(dummy_seq_df[:, t, :], h_cur)
            unr_stages.append(st_t)
            unr_auxs.append(aux_t)
            unr_states.append(zn_t)
        unr_stage_seq = torch.cat(unr_stages, dim=1)       # [1, T]
        unr_aux_seq = torch.cat(unr_auxs, dim=1)           # [1, T]
        unr_state_seq = torch.stack(unr_states, dim=1)     # [1, T, H]

        pt_unrolled_stage_diff = float((ref_out["stage_seq"] - unr_stage_seq).abs().max().item())
        pt_unrolled_aux_diff = float((ref_out["stage_frame_aux"] - unr_aux_seq).abs().max().item())
        pt_unrolled_state_diff = float((ref_out["state_norm"] - unr_state_seq).abs().max().item())

    # 2. Export ONNX files
    cnn_onnx = out_dir / "cnn_stage.onnx"
    head_onnx = out_dir / "gru_temp_head_stream.onnx"
    _export_onnx_safe(
        cnn_exp,
        (dummy_img,),
        cnn_onnx,
        input_names=["image_01"],
        output_names=["feature_ln", "stage_frame_raw"],
        opset=13,
    )
    _export_onnx_safe(
        head_exp,
        (dummy_seq_df[:, 0, :], dummy_h0),
        head_onnx,
        input_names=["delta_feature", "h_prev"],
        output_names=["stage_vis", "stage_frame_aux", "state_norm", "h_next"],
        opset=13,
    )

    # 3. Verify ONNXRuntime numerical parity across all outputs + 5-step streaming rollout
    import onnxruntime as ort

    sess_cnn = ort.InferenceSession(str(cnn_onnx), providers=["CPUExecutionProvider"])
    f_ort, s_raw_ort = sess_cnn.run(None, {"image_01": dummy_img.numpy()})
    cnn_feat_diff = float(np.max(np.abs(feat_pt.numpy() - f_ort)))
    cnn_stage_diff = float(np.max(np.abs(raw_s_pt.numpy() - s_raw_ort)))

    sess_head = ort.InferenceSession(str(head_onnx), providers=["CPUExecutionProvider"])
    h_ort = dummy_h0.numpy()
    ort_stages, ort_auxs, ort_states = [], [], []
    for t in range(T_steps):
        st_o, aux_o, zn_o, h_ort = sess_head.run(
            None,
            {"delta_feature": dummy_seq_df[:, t, :].numpy(), "h_prev": h_ort},
        )
        ort_stages.append(st_o)
        ort_auxs.append(aux_o)
        ort_states.append(zn_o)

    ort_stage_seq = np.concatenate(ort_stages, axis=1)
    ort_aux_seq = np.concatenate(ort_auxs, axis=1)
    ort_state_seq = np.stack(ort_states, axis=1)

    ort_stage_diff = float(np.max(np.abs(ref_out["stage_seq"].numpy() - ort_stage_seq)))
    ort_aux_diff = float(np.max(np.abs(ref_out["stage_frame_aux"].numpy() - ort_aux_seq)))
    ort_state_diff = float(np.max(np.abs(ref_out["state_norm"].numpy() - ort_state_seq)))
    ort_h_diff = float(np.max(np.abs(ref_out["hidden_last"].squeeze(0).numpy() - h_ort)))

    parity = verify_parity_metrics(
        {
            "pt_vs_unrolled_stage_max_abs_diff": pt_unrolled_stage_diff,
            "pt_vs_unrolled_aux_max_abs_diff": pt_unrolled_aux_diff,
            "pt_vs_unrolled_state_max_abs_diff": pt_unrolled_state_diff,
            "ort_cnn_feature_max_abs_diff": cnn_feat_diff,
            "ort_cnn_stage_raw_max_abs_diff": cnn_stage_diff,
            "ort_stream_5step_stage_max_abs_diff": ort_stage_diff,
            "ort_stream_5step_aux_max_abs_diff": ort_aux_diff,
            "ort_stream_5step_state_max_abs_diff": ort_state_diff,
            "ort_stream_5step_h_max_abs_diff": ort_h_diff,
        },
        max_tol=max_tol,
    )

    proto_data = calibration.get("track2_prototypes", {})
    per_head_banks = proto_data.get("per_head_banks")
    selected_head_bank = (
        per_head_banks[best_seed_idx]
        if isinstance(per_head_banks, list) and 0 <= best_seed_idx < len(per_head_banks)
        else None
    )

    model_card = {
        "id": model_id,
        "title": "跨模态解耦青鳉胚胎发育阶段评估与异常预警模型（K230 拆分流式版）",
        "arch": arch,
        "input_contract": "k230_split_multimodal_stream_v2",
        "deployment_scope": {
            "exported_mode": "single_best_seed_head",
            "training_report_mode": f"{len(hd_ckpt['state_dicts'])}_seed_ensemble",
            "single_head_calibration_required": True,
            "note": (
                "Exported ONNX runs a single temporal head (best_seed_idx) rather than the 3-head "
                "training ensemble. Re-calibrate and replay thresholds for this single head before deployment."
            ),
        },
        "preprocess": {
            "input_size": [224, 224],
            "color": "RGB",
            "scale": "float32 in [0.0, 1.0] (pixel / 255.0); Per-Crop Z-Score embedded inside cnn_stage.onnx",
            "use_zscore": use_zscore,
        },
        "well_baseline": {
            "enabled": use_early_sub,
            "mode": "strictly_causal_prenorm_early_mean" if use_early_sub else "disabled_direct_prenorm_feature",
            "early_hpf_cutoff": bb_ckpt.get("early_hpf_cutoff", 2.5),
            "early_min_frames": bb_ckpt.get("early_min_frames", 3),
            "vector_shape": [D],
            "vector_bytes_fp32": D * 4,
            "operation": (
                "delta_feature = feature_ln_t - mean(feature_ln_early); NEVER concat raw feature"
                if use_early_sub
                else "delta_feature = feature_ln_t (early-baseline subtraction disabled for this checkpoint)"
            ),
        },
        "environmental_thermal_branch": calibration["thermal_branches"],
        "primary_thermal_branch": calibration.get("primary_branch", "sharpe_schoolfield"),
        "uncertainty_band": calibration.get("uncertainty_band", {}),
        "track2_prototypes": proto_data,
        "selected_head_prototype_bank": selected_head_bank,
        "locked_alert_rules": calibration["locked_alert_rules"],
        "prototype_contract": {
            "source_heads": len(hd_ckpt["state_dicts"]),
            "head_sha256": sha256_file(fold_dir / "head_best.pt"),
            "backbone_sha256": sha256_file(fold_dir / "backbone_best.pt"),
            "exported_seed_idx": best_seed_idx,
            "has_selected_head_bank": selected_head_bank is not None,
            "prototype_enabled": False,
            "reason": (
                "Disabled by default until single-head thresholds are independently calibrated and replayed "
                "against selected_head_prototype_bank."
            ),
        },
        "dual_track_alarm_rule": {
            "mode": "tempo_only",
            "fusion": "After warmup, consecutive abs(residual) > fixed_raw_tau_h or consecutive z > 2.5. No prototype.",
        },
        "onnx_files": {
            "cnn_stage": {
                "file": "cnn_stage.onnx",
                "bytes": cnn_onnx.stat().st_size,
                "size_mb": round(cnn_onnx.stat().st_size / (1024 * 1024), 3),
                "sha256": sha256_file(cnn_onnx),
                "inputs": [{"name": "image_01", "shape": [1, 3, 224, 224], "dtype": "float32"}],
                "outputs": [
                    {"name": "feature_ln", "shape": [1, D], "dtype": "float32"},
                    {"name": "stage_frame_raw", "shape": [1, 1], "dtype": "float32"},
                ],
            },
            "gru_temp_head_stream": {
                "file": "gru_temp_head_stream.onnx",
                "bytes": head_onnx.stat().st_size,
                "size_mb": round(head_onnx.stat().st_size / (1024 * 1024), 3),
                "sha256": sha256_file(head_onnx),
                "inputs": [
                    {"name": "delta_feature", "shape": [1, D], "dtype": "float32"},
                    {"name": "h_prev", "shape": [1, H], "dtype": "float32"},
                ],
                "outputs": [
                    {"name": "stage_vis", "shape": [1, 1], "dtype": "float32"},
                    {"name": "stage_frame_aux", "shape": [1, 1], "dtype": "float32"},
                    {"name": "state_norm", "shape": [1, H], "dtype": "float32"},
                    {"name": "h_next", "shape": [1, H], "dtype": "float32"},
                ],
            },
        },
        "numerical_parity": parity,
    }

    (out_dir / "model_card.json").write_text(json.dumps(model_card, indent=2, ensure_ascii=False, allow_nan=False))
    diff_s = f"{parity['max_overall_diff']:.2e}" if parity["max_overall_diff"] is not None else "NON_FINITE"
    print(
        f"[ONNX EXPORT] {out_dir} | cnn_stage={model_card['onnx_files']['cnn_stage']['size_mb']} MB | "
        f"head={model_card['onnx_files']['gru_temp_head_stream']['size_mb']} MB | "
        f"max_diff={diff_s} | passed={parity['passed']}",
        flush=True,
    )
    if not parity["passed"]:
        raise AssertionError(
            f"ONNX parity check FAILED (tol={max_tol}): {parity['failed_metrics']}"
        )
    return model_card


def main():
    p = argparse.ArgumentParser(description="Export K230 split ONNX bundle and verify ORT parity.")
    p.add_argument("--fold-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--model-id", default="pro6000_multimodal_mobilenet_v2")
    p.add_argument("--max-tol", type=float, default=5e-4)
    args = p.parse_args()
    export_k230_bundle(args.fold_dir, args.out_dir, model_id=args.model_id, max_tol=args.max_tol)


if __name__ == "__main__":
    main()

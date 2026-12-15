import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_v2 import DecoupledEmbryoNetV2
from phase_e_eval_all import StreamingLNGRU, WindowLNGRU


class SingleFrameCNNExport(nn.Module):
    """Per-frame Z-Score normalized CNN encoder: input [1, 3, 224, 224] float32 in [0,1] -> [1, D] feature."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, img_01):
        mu = img_01.mean(dim=(2, 3), keepdim=True)
        sd = torch.sqrt(((img_01 - mu) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-8).clamp(min=1e-4)
        x = (img_01 - mu) / sd
        return self.encoder(x)


class UnrolledGRUCell(nn.Module):
    """Exact PyTorch single-step GRU unrolled into standard matmul/sigmoid/tanh ops for K230 nncase compatibility."""
    def __init__(self, gru: nn.GRU):
        super().__init__()
        self.w_ih = nn.Parameter(gru.weight_ih_l0.detach().clone())
        self.w_hh = nn.Parameter(gru.weight_hh_l0.detach().clone())
        self.b_ih = nn.Parameter(gru.bias_ih_l0.detach().clone())
        self.b_hh = nn.Parameter(gru.bias_hh_l0.detach().clone())

    def forward(self, x_t, h_prev):
        # x_t: [B, in_dim], h_prev: [B, H]
        gi = torch.matmul(x_t, self.w_ih.t()) + self.b_ih
        gh = torch.matmul(h_prev, self.w_hh.t()) + self.b_hh
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h_prev


class StreamHeadStepExport(nn.Module):
    """Single-step streaming head: inputs (delta_feat [1,D], dt_hours [1,1], h_prev [1,64]) -> (logits [1,2], h_next [1,64])."""
    def __init__(self, head: StreamingLNGRU, T_cal: float = 1.0):
        super().__init__()
        self.ln = head.ln
        self.cell = UnrolledGRUCell(head.gru)
        self.fc = head.fc
        self.inv_t = float(1.0 / max(1e-4, T_cal))

    def forward(self, delta_feat, dt_hours, h_prev):
        x = torch.cat([self.ln(delta_feat), dt_hours], dim=-1)
        h_next = self.cell(x, h_prev)
        logits = self.fc(h_next) * self.inv_t
        return logits, h_next


class Window4HeadExport(nn.Module):
    """Fixed 4-frame unrolled head: inputs (delta_feats [1,4,D], meta [1,4,3]) -> logits [1,2]."""
    def __init__(self, head: WindowLNGRU):
        super().__init__()
        self.ln = head.ln
        self.cell = UnrolledGRUCell(head.gru)
        self.fc = head.fc
        self.H = head.hidden_dim

    def forward(self, delta_feats, meta):
        h = torch.zeros((delta_feats.shape[0], self.H), dtype=delta_feats.dtype, device=delta_feats.device)
        for t in range(4):
            x_t = torch.cat([self.ln(delta_feats[:, t, :]), meta[:, t, :]], dim=-1)
            h = self.cell(x_t, h)
        return self.fc(h)


def sha256_path(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def export_model_bundle(tag: str, head_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    stream_meta = torch.load(head_dir / "stream_ln_gru_best.pt", map_location="cpu", weights_only=False)
    win4_meta = torch.load(head_dir / "window4_ln_gru_best.pt", map_location="cpu", weights_only=False)
    bb_ckpt = torch.load(stream_meta["backbone_ckpt"], map_location="cpu", weights_only=False)

    arch = stream_meta["arch"]
    D = int(stream_meta["feat_dim"])
    T_cal = float(stream_meta["T_cal"])

    v2 = DecoupledEmbryoNetV2(arch=arch, input_mode="zscore").eval()
    v2.load_state_dict(bb_ckpt["state_dict"])

    cnn_exp = SingleFrameCNNExport(v2.encoder).eval()
    s_head = StreamingLNGRU(D, hidden_dim=64, use_ln=True).eval()
    s_head.load_state_dict(stream_meta["state_dict"])
    s_exp = StreamHeadStepExport(s_head, T_cal=T_cal).eval()

    w4_head = WindowLNGRU(D, hidden_dim=64, use_ln=True).eval()
    w4_head.load_state_dict(win4_meta["state_dict"])
    w4_exp = Window4HeadExport(w4_head).eval()

    # Verify exact PyTorch unrolled parity BEFORE ONNX export
    torch.manual_seed(42)
    dummy_img = torch.rand(1, 3, 224, 224)
    dummy_df = torch.randn(1, D)
    dummy_dt = torch.tensor([[0.083333]], dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 64)
    dummy_w4_df = torch.randn(1, 4, D)
    dummy_w4_meta = torch.randn(1, 4, 3)

    with torch.no_grad():
        # Streaming parity vs nn.GRU
        lg_ref = s_head(dummy_df.unsqueeze(1), dummy_dt.unsqueeze(1)).squeeze(1) / T_cal
        lg_unr, h1_unr = s_exp(dummy_df, dummy_dt, dummy_h0)
        stream_diff = float((lg_ref - lg_unr).abs().max().item())

        # Window4 parity vs nn.GRU
        w4_ref = w4_head(dummy_w4_df, dummy_w4_meta)
        w4_unr = w4_exp(dummy_w4_df, dummy_w4_meta)
        w4_diff = float((w4_ref - w4_unr).abs().max().item())

    cnn_path = out_dir / "cnn.onnx"
    stream_path = out_dir / "gru_head_stream.onnx"
    win4_path = out_dir / "gru_head_4f.onnx"

    torch.onnx.export(cnn_exp, (dummy_img,), str(cnn_path), opset_version=13,
                      input_names=["image_01"], output_names=["feature"], dynamo=False)
    torch.onnx.export(s_exp, (dummy_df, dummy_dt, dummy_h0), str(stream_path), opset_version=13,
                      input_names=["delta_feature", "dt_hours", "h_prev"], output_names=["logits", "h_next"], dynamo=False)
    torch.onnx.export(w4_exp, (dummy_w4_df, dummy_w4_meta), str(win4_path), opset_version=13,
                      input_names=["delta_features", "time_metadata"], output_names=["logits"], dynamo=False)

    ort_diffs = {}
    try:
        import onnxruntime as ort
        s_cnn = ort.InferenceSession(str(cnn_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            f_pt = cnn_exp(dummy_img).numpy()
        f_ort = s_cnn.run(None, {"image_01": dummy_img.numpy()})[0]
        ort_diffs["cnn_max_abs_diff"] = float(np.max(np.abs(f_pt - f_ort)))

        s_st = ort.InferenceSession(str(stream_path), providers=["CPUExecutionProvider"])
        lg_o, h_o = s_st.run(None, {"delta_feature": dummy_df.numpy(), "dt_hours": dummy_dt.numpy(), "h_prev": dummy_h0.numpy()})
        ort_diffs["stream_logits_max_abs_diff"] = float(np.max(np.abs(lg_unr.numpy() - lg_o)))
        ort_diffs["stream_h_max_abs_diff"] = float(np.max(np.abs(h1_unr.numpy() - h_o)))

        s_w4 = ort.InferenceSession(str(win4_path), providers=["CPUExecutionProvider"])
        w4_o = s_w4.run(None, {"delta_features": dummy_w4_df.numpy(), "time_metadata": dummy_w4_meta.numpy()})[0]
        ort_diffs["win4_logits_max_abs_diff"] = float(np.max(np.abs(w4_unr.numpy() - w4_o)))
    except Exception as exc:
        ort_diffs["ort_note"] = str(exc)

    card = {
        "model_id": tag,
        "arch": arch,
        "feature_dim": D,
        "preprocess": "per_crop_zscore_float01",
        "well_baseline": "subtract mean(f_well, LO10..LO40) strictly causal (5KB vector per well)",
        "T_cal": T_cal,
        "unrolled_parity": {"stream_max_abs_diff": stream_diff, "win4_max_abs_diff": w4_diff},
        "onnxruntime_parity": ort_diffs,
        "files": {
            "cnn.onnx": {"bytes": cnn_path.stat().st_size, "sha256": sha256_path(cnn_path)},
            "gru_head_stream.onnx": {"bytes": stream_path.stat().st_size, "sha256": sha256_path(stream_path)},
            "gru_head_4f.onnx": {"bytes": win4_path.stat().st_size, "sha256": sha256_path(win4_path)},
        },
    }
    (out_dir / "split_export_manifest.json").write_text(json.dumps(card, indent=2))
    print(f"Exported {tag} -> {out_dir}", json.dumps(card["unrolled_parity"]), json.dumps(ort_diffs), flush=True)


def main():
    base = Path(Path(__file__).resolve().parents[2] / "runs/phase_e")
    for tag in ("v2_mobilenet_distilled", "v2_mobilenet_8f", "v2_mobilenet_zscore", "v2_resnet18_zscore"):
        hd = base / f"head_{tag}"
        if (hd / "stream_ln_gru_best.pt").exists():
            export_model_bundle(tag, hd, base / f"onnx_{tag}")
    print("ALL_ONNX_EXPORTS_DONE", flush=True)


if __name__ == "__main__":
    main()

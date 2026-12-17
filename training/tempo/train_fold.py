#!/usr/bin/env python3
"""
Single-Fold LOTO Trainer for PRO 6000 (BF16 AMP + cudnn.benchmark) & M4 MPS/CPU.

Executes one Leave-One-Temperature-Out fold:
  Stage A: Visual Backbone fine-tuning (or ConvNeXt-Tiny -> MobileNetV2 KD)
           with Per-Crop Z-Score + GPU domain randomization + stage-uniform batching.
  Stage B: Feature extraction + strictly causal pre-LN early-baseline subtraction
           + training-fold self-calibrated rate check + fitting all 4 thermal branches
           STRICTLY on training temperatures.
  Stage C: Multi-seed temporal head training (Causal LN-GRU / EarlyConcatShortcut /
           SingleFrameMLP) with Anti-Step-Counting Tempo Warping + auxiliary frame loss
           `L_seq + 0.3 * L_frame` (and optional teacher-head KD).
           Fits heteroscedastic sigma_theta(T, s) on internal val & Track-2 prototypes on train.
           Locks continuous alarms on validation donors before extracting held-out features.
  Stage D: Full unseen-temperature normal evaluation + 10-scenario anomaly stress tests
           + real-time checkpoint and JSON artifact persistence for automatic resume.
"""
import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import continuous_calibration as continuous
import paired_study as paired
from stage_candidates import persistent_bias_loss, progression_loss

EVAL_PROTOCOL_VERSION = "v5_0_fov_audited_dual_20261216"
ALERT_RULE_SPEC = {
    "calibration_source": "internal_val_embryos_train_temps_only",
    "warmup_hpf": 2.0,
    "min_consec_frames": 3,
    "fixed_raw_tau_h": 2.0,
    "target_frame_fpr": 0.05,
    "full_trajectory_replay": True,
    "full_precision_threshold": True,
    "continuous": continuous.SPEC,
}


ARTIFACTS = ("backbone_best.pt", "head_best.pt", "thermal_calibration.json")


def sha256_path(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compute_cache_data_fingerprint(cache: "MedakaMultimodalCache") -> str:
    """Bind trajectory membership, time grid, row lookup, and sampled pixel bytes to this run."""
    items = []
    for tr in cache.tracks:
        h = hashlib.sha256()
        for key, dtype in (("hpf", "<f8"), ("t_elapsed_h", "<f8"), ("lo", "<i8"),
                           ("row_indices", "<i8")):
            h.update(np.asarray(getattr(tr, key, []), dtype=dtype).tobytes())
        items.append((tr.embryo_id, float(tr.temp_c), getattr(tr, "npy_key", ""), h.hexdigest()))
    pixel_digests = []
    arrays = getattr(cache, "arrays", None)
    if isinstance(arrays, dict):
        for npy_key in sorted(arrays.keys()):
            arr = arrays[npy_key]
            if isinstance(arr, np.ndarray) and arr.ndim >= 2 and len(arr) > 0:
                n = int(len(arr))
                step = max(1, n // 16)
                idxs = sorted({0, min(1, n - 1), n // 4, n // 2, (3 * n) // 4, n - 1, *range(0, n, step)})
                ph = hashlib.sha256()
                ph.update(f"{arr.shape}:{arr.dtype}".encode())
                for idx in idxs:
                    ph.update(np.ascontiguousarray(arr[idx]).tobytes())
                pixel_digests.append((npy_key, list(arr.shape), str(arr.dtype), ph.hexdigest()))
    payload = {"tracks": sorted(items), "pixels": pixel_digests}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def fold_membership(groups, test_temp):
    train, val, test = groups
    if (not all(groups) or any(t.temp_c == test_temp for t in train + val)
            or any(t.temp_c != test_temp for t in test)):
        raise ValueError("Invalid temperature split")
    ids = [tr.embryo_id for tr in train + val + test]
    if len(set(ids)) != len(ids):
        raise ValueError("An embryo occurs more than once across fold splits")
    if all(bool(getattr(tr, "well_xy", "")) for tr in train + val + test):
        def _fovs(ts):
            return {f"{getattr(tr, 'dataset_name', '')}/{tr.well_xy}" for tr in ts}
        tr_f, va_f, te_f = _fovs(train), _fovs(val), _fovs(test)
        if (tr_f & va_f) or (tr_f & te_f) or (va_f & te_f):
            raise ValueError("Shared microscope FOV well_xy across train/val/test splits")
    return {name: sorted(t.embryo_id for t in tracks)
            for name, tracks in zip(("train", "val", "test"), groups)}


def teacher_input(cfg, folder, test_temp, data_fp, members):
    """Validate the actual teacher bytes and fold before initializing any trainable network."""
    if folder is None:
        if cfg.exp_name == "student_mobilenet_distilled":
            raise RuntimeError("Distilled student requires --teacher-fold-dir for the same fold")
        return None, None
    path = folder / "backbone_best.pt"
    if not path.is_file():
        raise RuntimeError(f"Teacher checkpoint missing: {path}")
    # Load from the same bytes used for the digest. No second path lookup during training.
    import io
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    required = dict(test_temp=test_temp, data_fingerprint=data_fp, members=members,
                    arch="convnext_tiny", exp_name="teacher_convnext_tiny",
                    protocol_version=EVAL_PROTOCOL_VERSION)
    for key, value in required.items():
        if ckpt.get(key) != value:
            raise RuntimeError(f"Teacher mismatch ({key}): {path}")
    if not ckpt.get("state_dict"):
        raise RuntimeError(f"Empty teacher state: {path}")
    manifest = folder / "fold_result.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get(
            "artifact_sha256", {}).get(path.name) != digest:
        raise RuntimeError(f"Unverified teacher checkpoint: {path}")
    return ckpt, digest


def backbone_cnn_signature(cfg: "ExperimentConfig") -> dict:
    """Exact Stage-A CNN training signature used to verify safe same-fold backbone reuse."""
    return {
        "backbone": cfg.backbone,
        "teacher_source": cfg.teacher_source,
        "rate_source": cfg.rate_source,
        "use_zscore": bool(cfg.use_zscore),
        "use_aug": bool(cfg.use_aug),
        "stage_uniform_sampling": bool(cfg.stage_uniform_sampling),
        "num_stage_bins": int(cfg.num_stage_bins),
        "unfreeze_from": int(cfg.unfreeze_from),
        "cnn_epochs": int(cfg.cnn_epochs),
        "cnn_steps_per_epoch": int(cfg.cnn_steps_per_epoch),
        "cnn_batch_size": int(cfg.cnn_batch_size),
        "cnn_lr": float(cfg.cnn_lr),
        "cnn_head_lr": float(cfg.cnn_head_lr),
        "cnn_weight_decay": float(cfg.cnn_weight_decay),
        "use_bf16": bool(cfg.use_bf16),
        "seed": int(cfg.seed),
        "val_frac": float(cfg.val_frac),
    }


def backbone_input(cfg, folder, test_temp, data_fp, members):
    """Cryptographically verify a donor backbone checkpoint from the exact same fold & CNN config."""
    if folder is None:
        return None, None
    path = folder / "backbone_best.pt"
    if not path.is_file():
        raise RuntimeError(f"Donor backbone checkpoint missing: {path}")
    import io
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    expected_cnn = backbone_cnn_signature(cfg)
    required = dict(
        test_temp=test_temp,
        data_fingerprint=data_fp,
        members=members,
        arch=cfg.backbone,
        protocol_version=EVAL_PROTOCOL_VERSION,
        cnn_signature=expected_cnn,
        teacher_sha256=None,
    )
    for key, value in required.items():
        if ckpt.get(key) != value:
            raise RuntimeError(f"Donor backbone mismatch ({key}): {path}")
    if not ckpt.get("state_dict"):
        raise RuntimeError(f"Empty donor backbone state: {path}")
    manifest = folder / "fold_result.json"
    if not manifest.is_file() or json.loads(manifest.read_text()).get(
            "artifact_sha256", {}).get(path.name) != digest:
        raise RuntimeError(f"Unverified donor backbone checkpoint: {path}")
    return ckpt, digest


def validate_continuous_counts(metrics: dict, expected_normal_n: int, label: str = "continuous") -> List[str]:
    """Verify exact per-embryo & per-channel count reconciliation and finiteness."""
    errs = []
    if not isinstance(metrics, dict):
        return [f"{label}: missing metrics dict"]
    nonfin = check_finite_nested(metrics, label)
    if nonfin:
        errs.append(f"{label}: non-finite values {nonfin[:4]}")
    n_norm = metrics.get("normal_n")
    fp = metrics.get("normal_fp")
    if not isinstance(n_norm, int) or isinstance(n_norm, bool) or n_norm != expected_normal_n:
        errs.append(f"{label}: normal_n={n_norm!r} != expected {expected_normal_n}")
    if not isinstance(fp, int) or isinstance(fp, bool) or not (0 <= fp <= expected_normal_n):
        errs.append(f"{label}: invalid normal_fp={fp!r} for normal_n={expected_normal_n}")
    by_sc = metrics.get("by_scenario", {})
    if not isinstance(by_sc, dict) or set(by_sc.keys()) != set(continuous.SPEC["scenarios"]):
        errs.append(f"{label}: scenario keys mismatch")
        return errs
    valid_channels = set(continuous.CHANNELS)
    for kind, st in by_sc.items():
        if not isinstance(st, dict):
            errs.append(f"{label}/{kind}: non-dict scenario stats")
            continue
        n = st.get("n")
        inel = st.get("ineligible")
        early = st.get("early")
        clean = st.get("clean")
        missed = st.get("missed")
        paired_n = st.get("paired")
        tp = st.get("target_paired")
        w6 = st.get("target_within_6h")
        vals = (n, inel, early, clean, missed, paired_n, tp, w6)
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in vals):
            errs.append(f"{label}/{kind}: non-integer or negative counts")
            continue
        if n + inel != expected_normal_n:
            errs.append(f"{label}/{kind}: n({n}) + ineligible({inel}) != normal_n({expected_normal_n})")
        if early + clean + missed != n:
            errs.append(f"{label}/{kind}: early({early}) + clean({clean}) + missed({missed}) != n({n})")
        if not (0 <= w6 <= tp <= paired_n <= clean <= n):
            errs.append(f"{label}/{kind}: hierarchy violation 0<={w6}<={tp}<={paired_n}<={clean}<={n}")
        by_ch = st.get("by_channel", {})
        if not isinstance(by_ch, dict):
            errs.append(f"{label}/{kind}: by_channel is not a dict")
            continue
        ch_n_sum = 0
        ch_p_sum = 0
        for ch_name, ch_val in by_ch.items():
            if ch_name not in valid_channels:
                errs.append(f"{label}/{kind}: invalid channel {ch_name!r}")
                continue
            if not isinstance(ch_val, dict):
                errs.append(f"{label}/{kind}/{ch_name}: non-dict channel stats")
                continue
            cn = ch_val.get("n")
            cp = ch_val.get("paired")
            if (not isinstance(cn, int) or isinstance(cn, bool) or cn < 0
                    or not isinstance(cp, int) or isinstance(cp, bool) or not (0 <= cp <= cn)):
                errs.append(f"{label}/{kind}/{ch_name}: invalid channel counts n={cn!r} paired={cp!r}")
                continue
            ch_n_sum += cn
            ch_p_sum += cp
        if ch_n_sum != n:
            errs.append(f"{label}/{kind}: by_channel n sum({ch_n_sum}) != {n}")
        if ch_p_sum != tp:
            errs.append(f"{label}/{kind}: by_channel paired sum({ch_p_sum}) != {tp}")
    return errs


def build_protocol_signature(cfg: "ExperimentConfig", test_temp: float, data_fingerprint: str,
                             members=None, teacher_sha256=None, backbone_source_sha256=None) -> dict:
    sig_core = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "config": cfg.to_dict(),
        "members": members,
        "teacher_sha256": teacher_sha256,
        "backbone_source_sha256": backbone_source_sha256,
        "exp_name": cfg.exp_name,
        "test_temp_c": round(float(test_temp), 3),
        "backbone": cfg.backbone,
        "head_type": cfg.head_type,
        "thermal_branch": cfg.thermal_branch,
        "rate_source": cfg.rate_source,
        "data_fingerprint": data_fingerprint,
        "alert_rule_spec": ALERT_RULE_SPEC,
    }
    if cfg.paired_study:
        sig_core["paired_spec"] = paired.SPEC
    fp = hashlib.sha256(json.dumps(sig_core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {**sig_core, "protocol_fingerprint": fp}


def verify_existing_fold_result(result_path: Path, expected_sig: dict) -> dict:
    """
    Strictly validate an existing fold_result.json before allowing resume.
    Old-protocol or mismatched results are NEVER silently skipped and NEVER overwritten:
    raises RuntimeError instructing the caller to use a new independent output directory.
    """
    existing = json.loads(result_path.read_text(encoding="utf-8"))
    mismatches = []
    for key in ("protocol_version", "protocol_fingerprint", "data_fingerprint", "exp_name"):
        if existing.get(key) != expected_sig[key]:
            mismatches.append(f"{key}: existing={existing.get(key)!r} != expected={expected_sig[key]!r}")
    if abs(float(existing.get("test_temp_c", -999.0)) - expected_sig["test_temp_c"]) > 1e-4:
        mismatches.append(f"test_temp_c: existing={existing.get('test_temp_c')!r} != expected={expected_sig['test_temp_c']!r}")
    if existing.get("alert_rule_spec") != expected_sig["alert_rule_spec"]:
        mismatches.append("alert_rule_spec mismatch")
    bad_vals = check_finite_nested(existing, "fold_result")
    if bad_vals:
        mismatches.append(f"non-finite values: {bad_vals[:4]}")
    if not continuous.complete(existing):
        mismatches.append("missing continuous calibration or replay")
    for key in ("config", "members", "teacher_sha256", "backbone_source_sha256"):
        if key not in existing or existing[key] != expected_sig[key]:
            mismatches.append(key)
    expected_members = expected_sig.get("members") or {}
    expected_test_n = len(expected_members["test"]) if "test" in expected_members else existing.get("n_test_embryos", 0)
    alarm = existing.get("continuous_alarm")
    if not isinstance(alarm, dict):
        mismatches.append("missing continuous_alarm dict")
    else:
        fit_ids = alarm.get("fit_ids")
        audit_ids = alarm.get("audit_ids")
        if not isinstance(fit_ids, list) or not isinstance(audit_ids, list) or not audit_ids:
            mismatches.append("invalid continuous_alarm fit_ids/audit_ids")
        elif "selection" in expected_members and "audit" in expected_members:
            if sorted(fit_ids) != sorted(expected_members["selection"]):
                mismatches.append("continuous_alarm fit_ids != selection members")
            if sorted(audit_ids) != sorted(expected_members["audit"]):
                mismatches.append("continuous_alarm audit_ids != audit members")
        elif "val" in expected_members:
            if sorted(fit_ids + audit_ids) != sorted(expected_members["val"]) or (set(fit_ids) & set(audit_ids)):
                mismatches.append("continuous_alarm fit_ids/audit_ids != val partition")
        if isinstance(audit_ids, list):
            mismatches.extend(
                validate_continuous_counts(alarm.get("audit"), len(audit_ids), "continuous_alarm.audit")
            )
    for mode in ("locked", "reference"):
        mismatches.extend(
            validate_continuous_counts(existing.get("continuous_test", {}).get(mode), expected_test_n, f"continuous_test.{mode}")
        )
    if not existing.get("locked_alert_rules", {}).get("per_branch"):
        mismatches.append("missing locked thresholds")
    if not existing.get("normal_eval_full") or not existing.get("anomaly_stress_suite"):
        mismatches.append("missing evaluation metrics")
    study = expected_sig["config"].get("paired_study") and expected_sig["exp_name"] != "teacher_convnext_tiny"
    if study and set(existing.get("paired_summary", {})) != set(paired.ARMS):
        mismatches.append("incomplete paired evaluation")
    for name in ARTIFACTS + (paired.FILES if study else ()):
        path = result_path.parent / name
        if not path.is_file() or sha256_path(path) != existing.get("artifact_sha256", {}).get(name):
            mismatches.append(f"missing or changed {name}")
    if not mismatches and study:
        pr = json.loads((result_path.parent / "paired_results.json").read_text())
        for arm in paired.ARMS:
            for mode in ("locked", "reference"):
                mismatches.extend(
                    validate_continuous_counts(pr.get(arm, {}).get(mode), expected_test_n, f"paired.{arm}.{mode}")
                )
    if not mismatches:
        bundle = json.loads((result_path.parent / "thermal_calibration.json").read_text())
        if any(bundle.get(k) != existing[k] for k in ("continuous_alarm", "locked_alert_rules")):
            mismatches.append("calibration bundle disagrees with fold result")
    if mismatches:
        raise RuntimeError(
            f"Refusing to skip or overwrite historical/mismatched fold result at {result_path}.\n"
            f"Mismatches: {'; '.join(mismatches)}.\n"
            "Please specify a NEW independent --out-dir to preserve historical results untouched."
        )
    return existing

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from augment import GPUVisualPreprocessor
from config import (
    ExperimentConfig,
    REFERENCE_SCALE_NOTE,
    SPECIES_RATES_26C,
    get_ablation_presets,
    temp_to_tag,
)
from dataset import (
    EmbryoTrack,
    MedakaMultimodalCache,
    StageUniformFrameSampler,
    sample_sequence_batch,
)
from evaluation import (
    calibrate_locked_alert_rules,
    eval_normal_residuals,
    evaluate_anomaly_stress_suite,
    predict_ensemble_sequence,
)
from models import (
    StagePrototypeBank,
    VisualBackbone,
    build_temporal_head,
    compute_causal_delta_features,
    prenorm_feature_torch,
)
from thermal_models import (
    UncertaintyBandModel,
    estimate_self_calibrated_rates,
    fit_all_thermal_branches,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def amp_context(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def check_finite_nested(obj, path: str = "root") -> List[str]:
    """Recursively verify zero NaN / Inf values anywhere in result metrics."""
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_finite_nested(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_finite_nested(v, f"{path}[{i}]"))
    return bad


def _get_train_rate_map(
    train_temps: List[float],
    rate_source: str,
    cache: MedakaMultimodalCache,
    train_tracks: List[EmbryoTrack],
    device: torch.device,
    cfg: ExperimentConfig,
) -> Tuple[Dict[float, float], Optional[dict]]:
    """
    Obtain training-temperature developmental rates strictly for train_temps:
      - 'literature': verified Toulany et al. (2023) species rates normalized to 26 C
      - 'self_calibrated': estimate relative rates directly from frozen ImageNet visual
        trajectory alignment on train_temps ONLY (zero external rate labels!)
    """
    if rate_source == "literature":
        return {t: float(SPECIES_RATES_26C[t]) for t in train_temps}, None

    # Self-calibrated mode: extract initial frozen MobileNetV2 delta_f on train tracks only
    pre = GPUVisualPreprocessor(use_zscore=cfg.use_zscore, use_aug=False).to(device)
    init_bb = VisualBackbone(arch="mobilenet_v2", unfreeze_from=99, pretrained=True).to(device).eval()
    emb_init = extract_track_features(cache, train_tracks, init_bb, pre, device, cfg)
    del init_bb
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    anchor_t = 26.0 if 26.0 in train_temps else min(train_temps, key=lambda x: (abs(x - 26.0), -x))
    # Estimate self-calibrated rates in canonical 26 C units strictly from train_temps
    rates, info = estimate_self_calibrated_rates(emb_init, anchor_temp=anchor_t, anchor_rate=1.0)
    return rates, info


@torch.inference_mode()
def extract_track_features(
    cache: MedakaMultimodalCache,
    tracks: List[EmbryoTrack],
    backbone: VisualBackbone,
    pre: GPUVisualPreprocessor,
    device: torch.device,
    cfg: ExperimentConfig,
    batch_size: int = 128,
) -> List[dict]:
    """Extract raw CNN features & compute strictly causal pre-LN early-baseline delta_f per embryo."""
    backbone.eval()
    pre.eval()
    results = []
    for tr in tracks:
        imgs_u8 = cache.fetch_track_frames(tr)  # [L, 224, 224, 3]
        L = len(imgs_u8)
        raw_feats = np.empty((L, backbone.feat_dim), dtype=np.float32)
        cnn_preds = np.empty(L, dtype=np.float32)
        for s in range(0, L, batch_size):
            e = min(L, s + batch_size)
            x_u8 = torch.from_numpy(imgs_u8[s:e]).to(device, non_blocking=(device.type == "cuda"))
            x = pre(x_u8, training=False)
            with amp_context(device, cfg.use_bf16):
                f, p = backbone(x)
            raw_feats[s:e] = f.float().cpu().numpy()
            cnn_preds[s:e] = p.float().cpu().numpy()

        feat_in, f_ln, f_early = compute_causal_delta_features(
            raw_feats=raw_feats,
            hpf=tr.hpf,
            use_early_sub=cfg.use_early_sub,
            early_hpf_cutoff=cfg.early_hpf_cutoff,
            early_min_frames=cfg.early_min_frames,
        )
        results.append({
            "embryo_id": tr.embryo_id,
            "temp_c": float(tr.temp_c),
            "date": tr.date,
            "dataset_name": tr.dataset_name,
            "well_xy": tr.well_xy,
            "hpf_init": float(tr.hpf_init),
            "L": L,
            "t_hpf": tr.hpf.copy(),
            "t_elapsed": tr.t_elapsed_h.copy(),
            "feat_in": feat_in,
            "f_ln": f_ln,
            "f_early": f_early,
            "cnn_pred": cnn_preds,
        })
    device_sync(device)
    return results


def train_backbone_stage(
    cache: MedakaMultimodalCache,
    train_tracks: List[EmbryoTrack],
    val_tracks: List[EmbryoTrack],
    train_rate_map: Dict[float, float],
    cfg: ExperimentConfig,
    device: torch.device,
    teacher_checkpoint: Optional[dict] = None,
) -> Tuple[VisualBackbone, GPUVisualPreprocessor, dict]:
    """
    Stage A: Train visual backbone with Per-Crop Z-Score + GPU domain randomization +
    stage-uniform temperature-balanced batching (+ optional ConvNeXt-Tiny KD).
    """
    set_seed(cfg.seed)
    pre = GPUVisualPreprocessor(use_zscore=cfg.use_zscore, use_aug=cfg.use_aug).to(device)
    backbone = VisualBackbone(
        arch=cfg.backbone,
        unfreeze_from=cfg.unfreeze_from,
        teacher_source=cfg.teacher_source,
        pretrained=True,
    ).to(device)

    teacher: Optional[VisualBackbone] = None
    feat_proj: Optional[nn.Linear] = None
    if teacher_checkpoint is not None:
        t_ckpt = teacher_checkpoint
        teacher = VisualBackbone(
            arch=t_ckpt["arch"],
            unfreeze_from=99,
            teacher_source=t_ckpt.get("teacher_source", cfg.teacher_source),
            pretrained=False,
        ).to(device)
        teacher.load_state_dict(t_ckpt["state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        feat_proj = nn.Linear(backbone.feat_dim, teacher.feat_dim).to(device)

    sampler = StageUniformFrameSampler(
        tracks=train_tracks,
        rate_map=train_rate_map,
        num_stage_bins=cfg.num_stage_bins,
        stage_uniform=cfg.stage_uniform_sampling,
        seed=cfg.seed,
    )

    # Prepare flat internal validation pool (strictly from training temperatures)
    va_gidxs, va_targets = [], []
    for tr in val_tracks:
        r = train_rate_map[tr.temp_c]
        va_gidxs.append(tr.global_indices)
        va_targets.append(tr.hpf_init + r * tr.t_elapsed_h)
    va_gidxs = np.concatenate(va_gidxs)
    va_targets = np.concatenate(va_targets).astype(np.float32)

    enc_params = [p for n, p in backbone.named_parameters() if p.requires_grad and not n.startswith("aux_head.")]
    head_params = list(backbone.aux_head.parameters()) + (list(feat_proj.parameters()) if feat_proj is not None else [])
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": cfg.cnn_lr})
    param_groups.append({"params": head_params, "lr": cfg.cnn_head_lr})
    trainable = enc_params + head_params

    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.cnn_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.cnn_epochs), eta_min=1e-5)

    best_val_mae = float("inf")
    best_state = None
    history = []
    ep_times = []

    for ep in range(1, cfg.cnn_epochs + 1):
        device_sync(device)
        t0 = time.perf_counter()
        backbone.train()
        if feat_proj is not None:
            feat_proj.train()

        loss_sum, gt_sum, kd_s_sum, kd_f_sum = 0.0, 0.0, 0.0, 0.0
        for _ in range(cfg.cnn_steps_per_epoch):
            g_idx, s_tgt, _, _ = sampler.sample_batch(cfg.cnn_batch_size)
            imgs_u8 = cache.fetch_frames_by_global_indices(g_idx)
            x_u8 = torch.from_numpy(imgs_u8).to(device, non_blocking=(device.type == "cuda"))
            y = torch.from_numpy(s_tgt).to(device, non_blocking=(device.type == "cuda"))

            opt.zero_grad(set_to_none=True)
            with amp_context(device, cfg.use_bf16):
                x = pre(x_u8, training=True)
                s_feat, s_pred = backbone(x)
                loss_gt = F.smooth_l1_loss(s_pred, y, beta=0.5)
                loss = loss_gt

                if teacher is not None and feat_proj is not None:
                    with torch.no_grad():
                        t_feat, t_pred = teacher(x)
                    loss_kd_s = F.smooth_l1_loss(s_pred, t_pred, beta=0.5)
                    s_p = F.normalize(feat_proj(prenorm_feature_torch(s_feat)), dim=-1)
                    t_n = F.normalize(prenorm_feature_torch(t_feat), dim=-1)
                    loss_kd_f = (1.0 - (s_p * t_n).sum(dim=-1)).mean()
                    loss = (
                        (1.0 - cfg.kd_stage_alpha) * loss_gt
                        + cfg.kd_stage_alpha * loss_kd_s
                        + cfg.kd_feat_beta * loss_kd_f
                    )
                    kd_s_sum += float(loss_kd_s.item())
                    kd_f_sum += float(loss_kd_f.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            loss_sum += float(loss.item())
            gt_sum += float(loss_gt.item())

        sched.step()
        device_sync(device)
        ep_s = time.perf_counter() - t0
        ep_times.append(ep_s)

        # Internal validation MAE
        backbone.eval()
        vp = []
        with torch.inference_mode():
            for s in range(0, len(va_gidxs), 128):
                batch_u8 = cache.fetch_frames_by_global_indices(va_gidxs[s:s + 128])
                x_u8 = torch.from_numpy(batch_u8).to(device, non_blocking=(device.type == "cuda"))
                with amp_context(device, cfg.use_bf16):
                    _, pred = backbone(pre(x_u8, training=False))
                vp.append(pred.float().cpu().numpy())
        vp = np.concatenate(vp)
        val_mae = float(np.abs(vp - va_targets).mean())
        rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(1, cfg.cnn_steps_per_epoch), 5),
            "gt_loss": round(gt_sum / max(1, cfg.cnn_steps_per_epoch), 5),
            "val_mae_h": round(val_mae, 4),
            "epoch_s": round(ep_s, 2),
        }
        if teacher is not None:
            rec["kd_stage_loss"] = round(kd_s_sum / max(1, cfg.cnn_steps_per_epoch), 5)
            rec["kd_feat_loss"] = round(kd_f_sum / max(1, cfg.cnn_steps_per_epoch), 5)
        history.append(rec)
        print(
            f"  [CNN {cfg.backbone} ep {ep:2d}/{cfg.cnn_epochs}] "
            f"loss={rec['train_loss']:.4f} val_mae={val_mae:.3f}h ({ep_s:.1f}s)",
            flush=True,
        )
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}

    if best_state is not None:
        backbone.load_state_dict(best_state)
    backbone.eval()
    stats = {
        "backbone": cfg.backbone,
        "distilled_from_teacher": teacher is not None,
        "epochs": cfg.cnn_epochs,
        "steps_per_epoch": cfg.cnn_steps_per_epoch,
        "batch_size": cfg.cnn_batch_size,
        "avg_epoch_s": round(float(np.mean(ep_times)), 2),
        "total_s": round(float(np.sum(ep_times)), 2),
        "best_internal_val_mae_h": round(best_val_mae, 4),
        "history": history,
    }
    return backbone, pre, stats


def train_temporal_heads_stage(
    tr_embs: List[dict],
    va_embs: List[dict],
    train_rate_map: Dict[float, float],
    cfg: ExperimentConfig,
    device: torch.device,
    teacher_val_preds: Optional[Dict[str, np.ndarray]] = None,
    temporal_objective: bool = False,
) -> Tuple[List[nn.Module], List[dict]]:
    """
    Stage C: Train multi-seed causal temporal head (or early_concat_shortcut / single_frame_mlp).
    Uses Anti-Step-Counting Tempo Warping + Auxiliary Per-Frame Loss (L_seq + 0.3 * L_frame).
    Note: Small RNN heads run faster on CPU on Apple MPS (avoids per-timestep Metal overhead),
    and run directly on CUDA GPU on PRO 6000.
    """
    head_dev = device if device.type == "cuda" else torch.device("cpu")
    D = int(tr_embs[0]["feat_in"].shape[1])

    models: List[nn.Module] = []
    stats_list: List[dict] = []

    for seed in cfg.head_seeds:
        set_seed(seed)
        rng = random.Random(seed)
        model = build_temporal_head(
            head_type=cfg.head_type,
            feat_dim=D,
            proj_dim=cfg.head_proj_dim,
            hidden_dim=cfg.head_hidden_dim,
            dropout=cfg.head_dropout,
        ).to(head_dev)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.head_lr, weight_decay=cfg.head_weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.head_epochs), eta_min=5e-5)

        best_val = float("inf")
        best_state = None
        ep_ms = []

        for _ in range(cfg.head_epochs):
            t0 = time.perf_counter()
            model.train()
            for _ in range(cfg.head_steps_per_epoch):
                Xn, Yn, Tn, ten = sample_sequence_batch(
                    emb_feats_list=tr_embs,
                    rate_map=train_rate_map,
                    batch_size=cfg.head_batch_size,
                    seq_len=cfg.head_seq_len,
                    rng=rng,
                    anti_step_warp=cfg.anti_step_warp,
                    warp_alpha_min=cfg.warp_alpha_min,
                    warp_alpha_max=cfg.warp_alpha_max,
                    stage_uniform=cfg.stage_uniform_sampling,
                    feat_noise_std=0.0,
                )
                x = torch.from_numpy(Xn).to(head_dev)
                x = x + torch.randn_like(x) * 0.03
                y = torch.from_numpy(Yn).to(head_dev)
                t_c = torch.from_numpy(Tn).to(head_dev)
                t_el = torch.from_numpy(ten).to(head_dev)

                opt.zero_grad(set_to_none=True)
                out = model(x, temp_c=t_c, t_elapsed=t_el)
                loss_seq = F.smooth_l1_loss(out["stage_seq"], y, beta=0.5)
                if cfg.aux_frame_loss_weight > 0.0 and cfg.head_type != "single_frame_mlp":
                    loss_frame = F.smooth_l1_loss(out["stage_frame_aux"], y, beta=0.5)
                    loss = loss_seq + cfg.aux_frame_loss_weight * loss_frame
                else:
                    loss = loss_seq
                if temporal_objective:
                    loss = (loss + paired.SPEC["progression_weight"] * progression_loss(out["stage_seq"], y)
                            + paired.SPEC["bias_weight"] * persistent_bias_loss(out["stage_seq"], y))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            sched.step()
            ep_ms.append((time.perf_counter() - t0) * 1000.0)

            model.eval()
            errs = []
            with torch.inference_mode():
                for e in va_embs:
                    x_v = torch.from_numpy(e["feat_in"][None, :, :]).to(head_dev)
                    t_v = torch.full((1, e["L"]), float(e["temp_c"]), dtype=torch.float32, device=head_dev)
                    te_v = torch.from_numpy(np.asarray(e["t_elapsed"], dtype=np.float32)[None, :]).to(head_dev)
                    p = model(x_v, temp_c=t_v, t_elapsed=te_v)["stage_seq"].squeeze(0).cpu().numpy()
                    s_t = e["hpf_init"] + train_rate_map[e["temp_c"]] * e["t_elapsed"]
                    m = e["t_hpf"] >= 2.0
                    errs.append(np.abs(p[m] - s_t[m]))
            vmae = float(np.concatenate(errs).mean())
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        models.append(model)
        stats_list.append({
            "seed": seed,
            "head_device": str(head_dev),
            "best_internal_val_mae_h": round(best_val, 4),
            "avg_epoch_ms": round(float(np.mean(ep_ms)), 2),
        })

    return models, stats_list


def run_single_fold(
    cache: MedakaMultimodalCache,
    test_temp: float,
    cfg: ExperimentConfig,
    out_dir: Path,
    device: torch.device,
    teacher_fold_dir: Optional[Path] = None,
    backbone_fold_dir: Optional[Path] = None,
    force: bool = False,
) -> dict:
    """Execute one complete LOTO fold and persist checkpoints + fold_result.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "fold_result.json"
    if teacher_fold_dir is not None and backbone_fold_dir is not None:
        raise ValueError("Cannot specify both --teacher-fold-dir and --backbone-fold-dir.")
    data_fp = compute_cache_data_fingerprint(cache)
    groups = cache.split_loto(test_temp=test_temp, val_frac=cfg.val_frac, seed=cfg.seed)
    members = fold_membership(groups, test_temp)
    if cfg.paired_study and (cfg.head_type != "causal_ln_gru" or cfg.rate_source != "literature"
                             or cfg.thermal_branch != "sharpe_schoolfield"):
        raise ValueError("Paired study requires the decoupled temporal head and literature-rate SS branch")
    selection = paired.selection_tracks(groups, test_temp, members) if (cfg.paired_study or cfg.reserve_audit) else groups[1]
    teacher, teacher_sha = teacher_input(cfg, teacher_fold_dir, test_temp, data_fp, members)
    donor_bb, backbone_source_sha = backbone_input(cfg, backbone_fold_dir, test_temp, data_fp, members)
    expected_sig = build_protocol_signature(
        cfg, test_temp, data_fp, members, teacher_sha, backbone_source_sha
    )
    if result_path.exists():
        verified = verify_existing_fold_result(result_path, expected_sig)
        if not force:
            print(
                f"[RESUME VERIFIED] Skipping completed fold {out_dir} "
                f"(protocol={EVAL_PROTOCOL_VERSION}, fp={expected_sig['protocol_fingerprint'][:12]})",
                flush=True,
            )
            return verified

    t_fold0 = time.perf_counter()
    train_tracks, val_tracks, test_tracks = groups
    train_temps = sorted({tr.temp_c for tr in train_tracks})

    print(
        f"\n=== [{cfg.exp_name}] Holdout {test_temp:.1f}C | "
        f"Train temps={train_temps} ({len(train_tracks)} tr / {len(val_tracks)} va) | "
        f"Test={len(test_tracks)} embryos | Device={device} ===",
        flush=True,
    )

    # 1. Obtain training-temperature rates (strictly train_temps ONLY!)
    train_rate_map, self_cal_init_info = _get_train_rate_map(
        train_temps=train_temps,
        rate_source=cfg.rate_source,
        cache=cache,
        train_tracks=train_tracks,
        device=device,
        cfg=cfg,
    )

    # 2. Stage A: Train backbone (or distill from teacher, or reuse verified identical-CNN fold backbone)
    if donor_bb is not None:
        pre = GPUVisualPreprocessor(use_zscore=cfg.use_zscore, use_aug=cfg.use_aug).to(device)
        backbone = VisualBackbone(
            arch=cfg.backbone,
            unfreeze_from=cfg.unfreeze_from,
            teacher_source=cfg.teacher_source,
            pretrained=False,
        ).to(device)
        backbone.load_state_dict(donor_bb["state_dict"])
        backbone.eval()
        cnn_stats = {
            "backbone": cfg.backbone,
            "distilled_from_teacher": False,
            "reused_backbone": True,
            "reused_from_fold": str(backbone_fold_dir),
            "reused_backbone_sha256": backbone_source_sha,
            "epochs": 0,
            "steps_per_epoch": 0,
            "batch_size": cfg.cnn_batch_size,
            "total_s": 0.0,
        }
        print(
            f"  [CNN REUSED] Verified same-fold backbone {backbone_source_sha[:12]} from {backbone_fold_dir}",
            flush=True,
        )
    else:
        backbone, pre, cnn_stats = train_backbone_stage(
            cache=cache,
            train_tracks=train_tracks,
            val_tracks=selection,
            train_rate_map=train_rate_map,
            cfg=cfg,
            device=device,
            teacher_checkpoint=teacher,
        )
    torch.save(
        {
            "arch": cfg.backbone,
            "protocol_version": EVAL_PROTOCOL_VERSION,
            "exp_name": cfg.exp_name,
            "data_fingerprint": data_fp,
            "members": members,
            "teacher_source": cfg.teacher_source,
            "teacher_sha256": teacher_sha,
            "backbone_source_sha256": backbone_source_sha,
            "cnn_signature": backbone_cnn_signature(cfg),
            "feat_dim": backbone.feat_dim,
            "use_zscore": cfg.use_zscore,
            "use_early_sub": cfg.use_early_sub,
            "early_hpf_cutoff": cfg.early_hpf_cutoff,
            "early_min_frames": cfg.early_min_frames,
            "test_temp": test_temp,
            "state_dict": {k: v.cpu() for k, v in backbone.state_dict().items()},
        },
        out_dir / "backbone_best.pt",
    )

    # 3. Stage B: Extract features & strictly causal pre-LN early-baseline delta_f
    tr_embs = extract_track_features(cache, train_tracks, backbone, pre, device, cfg)
    va_embs = extract_track_features(cache, val_tracks, backbone, pre, device, cfg)
    selection_ids = {t.embryo_id for t in selection}
    selection_embs = [e for e in va_embs if e["embryo_id"] in selection_ids]

    # Also compute training-fold self-calibrated rate comparison on trained features (audit vs literature!)
    anchor_t = 26.0 if 26.0 in train_temps else min(train_temps, key=lambda x: abs(x - 26.0))
    anchor_ref_rate = float(train_rate_map[anchor_t])
    self_cal_rates, self_cal_audit = estimate_self_calibrated_rates(
        tr_embs, anchor_temp=anchor_t, anchor_rate=anchor_ref_rate
    )
    self_cal_audit["literature_train_rates"] = {str(int(t)): round(SPECIES_RATES_26C[t], 4) for t in train_temps}

    # Fit all 4 environmental-thermal branches STRICTLY on train_temps
    thermal_branches = fit_all_thermal_branches(train_temps, train_rate_map)
    primary_branch = thermal_branches[cfg.thermal_branch]

    branch_params = {name: br.to_dict() for name, br in thermal_branches.items()}

    # 4. Stage C: Train temporal head ensemble
    head_models, head_stats = train_temporal_heads_stage(
        tr_embs=tr_embs,
        va_embs=selection_embs,
        train_rate_map=train_rate_map,
        cfg=cfg,
        device=device,
    )
    head_dev = next(head_models[0].parameters()).device

    # Save first-seed head & ensemble checkpoint for K230 ONNX export
    torch.save(
        {
            "head_type": cfg.head_type,
            "feat_dim": backbone.feat_dim,
            "proj_dim": cfg.head_proj_dim,
            "hidden_dim": cfg.head_hidden_dim,
            "dropout": cfg.head_dropout,
            "seeds": cfg.head_seeds,
            "state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in head_models],
            "best_seed_idx": int(np.argmin([s["best_internal_val_mae_h"] for s in head_stats])),
        },
        out_dir / "head_best.pt",
    )

    # 5. Fit heteroscedastic uncertainty sigma(T, s) on internal validation residuals (zero test leakage!)
    va_res_all, va_s_all, va_t_all = [], [], []
    for e in selection_embs:
        p_va, _, _ = predict_ensemble_sequence(head_models, e["feat_in"], e["temp_c"], e["t_elapsed"], head_dev)
        s_env_va = primary_branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
        m = e["t_hpf"] >= 2.0
        va_res_all.append(p_va[m] - s_env_va[m])
        va_s_all.append(s_env_va[m])
        va_t_all.append(np.full(int(m.sum()), float(e["temp_c"]), dtype=np.float32))

    uncertainty_model = UncertaintyBandModel(sigma_min=0.35).fit(
        residuals=np.concatenate(va_res_all),
        stages=np.concatenate(va_s_all),
        temps=np.concatenate(va_t_all),
    )

    # 6. Fit Track-2 StagePrototypeBank strictly on training-fold normal embryos
    tr_states_list, tr_stages_list = [], []
    for e in tr_embs:
        _, _, z_tr = predict_ensemble_sequence(head_models, e["feat_in"], e["temp_c"], e["t_elapsed"], head_dev)
        s_tr = e["hpf_init"] + train_rate_map[e["temp_c"]] * e["t_elapsed"]
        tr_states_list.append(z_tr)
        tr_stages_list.append(s_tr)
    proto_bank = StagePrototypeBank(
        bin_width_h=cfg.proto_bin_width_h, max_stage_h=cfg.proto_max_stage_h
    ).fit(tr_states_list, tr_stages_list)

    # 6b. Calibrate & LOCK alert thresholds, consecutive-frame count, and warmup time strictly on internal val_embs
    locked_alert_rules = calibrate_locked_alert_rules(
        models=head_models,
        val_embs=selection_embs,
        thermal_branches=thermal_branches,
        uncertainty_model=uncertainty_model,
        proto_bank=proto_bank,
        device=head_dev,
        warmup_hpf=2.0,
        min_consec_frames=3,
        fixed_raw_tau_h=2.0,
        target_frame_fpr=0.05,
    )

    # Select on internal donors only. The audit is read once, after the choice is frozen.
    alarm = continuous.calibrate(va_embs, train_temps, test_temp, head_models,
                                 primary_branch, proto_bank, head_dev)
    print(f"  [CONTINUOUS] {alarm['status']} {alarm['profile']} {alarm['audit_warnings']}", flush=True)

    prepared = None
    if cfg.paired_study or cfg.reserve_audit:
        if (sorted(alarm["fit_ids"]) != members["selection"]
                or sorted(alarm["audit_ids"]) != members["audit"]):
            raise RuntimeError("Validation membership changed during alarm calibration")
    if paired.enabled(cfg):
        alt_heads, alt_stats = train_temporal_heads_stage(
            tr_embs, selection_embs, train_rate_map, cfg, device, temporal_objective=True)
        prepared = paired.prepare(
            out_dir, cfg, tr_embs, va_embs, train_rate_map, test_temp, primary_branch, head_dev,
            head_models, proto_bank, tr_states_list, tr_stages_list, alarm,
            alt_heads, alt_stats, expected_sig["protocol_fingerprint"])

    # Save calibration bundle (used by export_k230_onnx.py for model_card.json!)
    train_rate_map_json = {
        (str(int(t)) if abs(t - round(t)) < 1e-6 else f"{t:g}"): float(v)
        for t, v in sorted(train_rate_map.items())
    }
    calibration_bundle = {
        "test_temp_c": test_temp,
        "primary_branch": cfg.thermal_branch,
        "rate_source": cfg.rate_source,
        "reference_scale_note": REFERENCE_SCALE_NOTE,
        "train_rate_map_used": train_rate_map_json,
        "self_calibrated_train_init": self_cal_init_info,
        "self_calibrated_post_audit": self_cal_audit,
        "thermal_branches": branch_params,
        "continuous_alarm": alarm,
        "uncertainty_band": uncertainty_model.to_dict(),
        "track2_prototypes": proto_bank.to_dict(),
        "locked_alert_rules": locked_alert_rules,
    }
    (out_dir / "thermal_calibration.json").write_text(json.dumps(calibration_bundle, indent=2))

    # 7. Stage D: Evaluate on held-out unseen test temperature
    # Log unseen test_temp rate extrapolation vs literature ground-truth
    rate_audit = {
        "test_temp_c": test_temp,
        "rate_source": cfg.rate_source,
        "reference_scale_note": REFERENCE_SCALE_NOTE,
        "train_rate_map_used": train_rate_map_json,
        "true_literature_rate": float(SPECIES_RATES_26C[test_temp]),
        "predicted_rates": {
            bname: float(br.predict_rate(test_temp)) for bname, br in thermal_branches.items()
        },
        "branch_params": branch_params,
        "self_calibrated_train_init": self_cal_init_info,
        "self_calibrated_post_audit": self_cal_audit,
        "self_calibrated_audit": self_cal_audit,
    }
    print(
        f"  [THERMAL EXTRAP {test_temp:.1f}C] true={rate_audit['true_literature_rate']:.4f} | "
        f"Sharpe-Schoolfield={rate_audit['predicted_rates']['sharpe_schoolfield']:.4f} | "
        f"EAT-Linear={rate_audit['predicted_rates']['eat_linear']:.4f} | "
        f"MLP-Spline={rate_audit['predicted_rates']['mlp_spline']:.4f}",
        flush=True,
    )

    te_embs = extract_track_features(cache, test_tracks, backbone, pre, device, cfg)
    continuous_test = continuous.replay(te_embs, test_temp, alarm, head_models,
                                        primary_branch, proto_bank, head_dev)
    paired_summary = None
    if prepared is not None:
        paired_summary = paired.evaluate(out_dir, prepared, te_embs, test_temp, primary_branch,
                                         head_dev, continuous_test, SPECIES_RATES_26C[test_temp])
        print(f"  [PAIRED] {out_dir / 'PAIRED_REPORT.md'}", flush=True)
    te_preds, te_aux_preds, te_states = [], [], []
    for e in te_embs:
        p, pa, z = predict_ensemble_sequence(head_models, e["feat_in"], e["temp_c"], e["t_elapsed"], head_dev)
        te_preds.append(p)
        te_aux_preds.append(pa)
        te_states.append(z)
    te_cnn_direct = [e["cnn_pred"] for e in te_embs]

    # Compute in-range stage cap = max developmental stage observed in training temperatures
    max_train_stage = max(
        float(tr.hpf_init + train_rate_map[tr.temp_c] * tr.t_elapsed_h[-1]) for tr in train_tracks
    )
    inrange_cap = round(max_train_stage, 2)

    normal_eval_full = {}
    normal_eval_inrange = {}
    for bname, br in thermal_branches.items():
        s_refs = [br.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"]) for e in te_embs]
        normal_eval_full[bname] = eval_normal_residuals(
            te_preds, te_embs, s_refs, uncertainty_model, proto_bank, te_states, max_s_env=999.0
        )
        normal_eval_inrange[bname] = eval_normal_residuals(
            te_preds, te_embs, s_refs, uncertainty_model, proto_bank, te_states, max_s_env=inrange_cap
        )

    # Species-curve oracle reference (upper bound separating visual error from thermal extrap error)
    s_oracle = [e["hpf_init"] + SPECIES_RATES_26C[e["temp_c"]] * e["t_elapsed"] for e in te_embs]
    normal_eval_full["species_oracle_ref"] = eval_normal_residuals(
        te_preds, te_embs, s_oracle, uncertainty_model, proto_bank, te_states, max_s_env=999.0
    )
    normal_eval_inrange["species_oracle_ref"] = eval_normal_residuals(
        te_preds, te_embs, s_oracle, uncertainty_model, proto_bank, te_states, max_s_env=inrange_cap
    )
    normal_eval_full["cnn_direct_vs_primary"] = eval_normal_residuals(
        te_cnn_direct,
        te_embs,
        [primary_branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"]) for e in te_embs],
        uncertainty_model,
        max_s_env=999.0,
    )
    normal_eval_full["aux_frame_head_vs_primary"] = eval_normal_residuals(
        te_aux_preds,
        te_embs,
        [primary_branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"]) for e in te_embs],
        uncertainty_model,
        max_s_env=999.0,
    )

    p_m = normal_eval_full[cfg.thermal_branch]
    nt_m = normal_eval_full["no_temp"]
    eat_m = normal_eval_full["eat_linear"]
    print(
        f"  [NORMAL {test_temp:.1f}C] "
        f"{cfg.thermal_branch}: MAE={p_m['mae_h']:.2f}h (bias={p_m['signed_bias_h']:+.2f}h, FAR>2h={p_m['frame_far_gt_2_0h_pct']:.1f}%) | "
        f"EAT: MAE={eat_m['mae_h']:.2f}h | NoTemp: MAE={nt_m['mae_h']:.2f}h",
        flush=True,
    )

    # 8. Full 10-scenario anomaly stress-test suite (replaying locked_alert_rules symmetrically on normal & abnormal)
    stress_results = evaluate_anomaly_stress_suite(
        models=head_models,
        test_embs=te_embs,
        thermal_branches=thermal_branches,
        primary_branch_name=cfg.thermal_branch,
        uncertainty_model=uncertainty_model,
        proto_bank=proto_bank,
        locked_alert_rules=locked_alert_rules,
        device=head_dev,
        max_s_env=inrange_cap if test_temp >= 31.0 else 999.0,
        seed=cfg.seed,
    )
    for atype in ("arrest_6h", "delay_0.5x", "temp_mismatch_plus4", "morph_perturb_track2"):
        r_p = stress_results[atype][cfg.thermal_branch]
        print(
            f"  [STRESS {test_temp:.1f}C | {atype}] "
            f"rawAUC={r_p.get('frame_auc_raw')} embAUC={r_p.get('embryo_auc_raw')} "
            f"zAUC={r_p.get('frame_auc_z_tempo')} protoAUC={r_p.get('frame_auc_proto_track2')} "
            f"dualAUC={r_p.get('frame_auc_dual_track')} "
            f"valLocked(FAR={r_p.get('normal_embryo_far_val_locked_raw_pct')}% "
            f"preFA={r_p.get('pre_onset_false_alarm_val_locked_raw_pct')}% "
            f"cleanRec={r_p.get('post_onset_clean_recall_val_locked_raw_pct')}% delay={r_p.get('mean_delay_val_locked_raw_h')}h)",
            flush=True,
        )

    fold_result = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "protocol_fingerprint": expected_sig["protocol_fingerprint"],
        "data_fingerprint": data_fp,
        "members": members,
        "teacher_sha256": teacher_sha,
        "backbone_source_sha256": backbone_source_sha,
        "artifact_sha256": {name: sha256_path(out_dir / name) for name in ARTIFACTS},
        "alert_rule_spec": ALERT_RULE_SPEC,
        "distill_scope": cfg.distill_scope,
        "split_unit": "dataset_name/well_xy",
        "t_seq_clock_mode": "physical_monotonic",
        "reference_scale_note": REFERENCE_SCALE_NOTE,
        "exp_name": cfg.exp_name,
        "test_temp_c": test_temp,
        "train_temps_c": train_temps,
        "n_train_embryos": len(train_tracks),
        "n_val_embryos": len(val_tracks),
        "n_test_embryos": len(test_tracks),
        "inrange_stage_cap_hpf": inrange_cap,
        "config": cfg.to_dict(),
        "thermal_audit": rate_audit,
        "uncertainty_band": uncertainty_model.to_dict(),
        "locked_alert_rules": locked_alert_rules,
        "track2_prototype_summary": {
            "num_bins": proto_bank.num_bins,
            "num_heads": proto_bank.num_heads,
            "aggregation": "per_head_independent_mean_v1" if proto_bank.head_banks is not None else "single_head_v1",
            "valid_bins": int(proto_bank.valid_bins.sum()),
            "global_p95_cos_dist": float(proto_bank.global_p95),
        },
        "cnn_stats": cnn_stats,
        "head_stats": head_stats,
        "normal_eval_full": normal_eval_full,
        "normal_eval_inrange": normal_eval_inrange,
        "anomaly_stress_suite": stress_results,
        "continuous_alarm": alarm,
        "continuous_test": continuous_test,
        "fold_wall_s": round(time.perf_counter() - t_fold0, 2),
    }

    if paired_summary is not None:
        fold_result["paired_summary"] = paired_summary
        fold_result["artifact_sha256"].update({name: sha256_path(out_dir / name) for name in paired.FILES})
    bad_vals = check_finite_nested(fold_result)
    if bad_vals:
        raise RuntimeError(f"Non-finite values detected in fold result: {bad_vals[:10]}")

    partial = result_path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(fold_result, indent=2, ensure_ascii=False, allow_nan=False))
    partial.replace(result_path)
    print(f"  [SAVED] {result_path} ({fold_result['fold_wall_s']}s)", flush=True)

    # Free GPU/MPS memory cleanly
    del backbone, pre, head_models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    return fold_result


def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate one LOTO fold.")
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--preset", default="ours_nonlinear_temp", choices=sorted(get_ablation_presets().keys()))
    p.add_argument("--test-temp", required=True, type=float)
    p.add_argument("--device", default="auto")
    p.add_argument("--teacher-fold-dir", type=Path, default=None)
    p.add_argument("--backbone-fold-dir", type=Path, default=None,
                   help="Cryptographically verified same-fold donor directory for identical-CNN ablations")
    p.add_argument("--preload-ram", action="store_true")
    p.add_argument("--force", action="store_true")
    # Optional quick overrides (useful for smoke tests or tuning)
    p.add_argument("--cnn-epochs", type=int, default=None)
    p.add_argument("--cnn-steps", type=int, default=None)
    p.add_argument("--cnn-bs", type=int, default=None)
    p.add_argument("--head-epochs", type=int, default=None)
    p.add_argument("--head-steps", type=int, default=None)
    p.add_argument("--head-seeds", type=int, nargs="+", default=None)
    p.add_argument("--unfreeze-from", type=int, default=None)
    p.add_argument("--teacher-source", type=str, default=None)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--reserve-audit", action="store_true")
    p.add_argument("--paired-study", action="store_true",
                   help="Reserve audit embryos and compare two temporal losses and two prototype banks")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_ablation_presets()[args.preset]
    cfg.reserve_audit = args.reserve_audit
    cfg.paired_study = args.paired_study
    if args.cnn_epochs is not None:
        cfg.cnn_epochs = args.cnn_epochs
    if args.cnn_steps is not None:
        cfg.cnn_steps_per_epoch = args.cnn_steps
    if args.cnn_bs is not None:
        cfg.cnn_batch_size = args.cnn_bs
    if args.head_epochs is not None:
        cfg.head_epochs = args.head_epochs
    if args.head_steps is not None:
        cfg.head_steps_per_epoch = args.head_steps
    if args.head_seeds is not None:
        cfg.head_seeds = args.head_seeds
    if args.unfreeze_from is not None:
        cfg.unfreeze_from = args.unfreeze_from
    if args.teacher_source is not None:
        cfg.teacher_source = args.teacher_source
    if args.no_bf16:
        cfg.use_bf16 = False

    device = select_device(args.device)
    cache = MedakaMultimodalCache(args.cache_dir, preload_ram=args.preload_ram)
    run_single_fold(
        cache=cache,
        test_temp=args.test_temp,
        cfg=cfg,
        out_dir=args.out_dir,
        device=device,
        teacher_fold_dir=args.teacher_fold_dir,
        backbone_fold_dir=args.backbone_fold_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()

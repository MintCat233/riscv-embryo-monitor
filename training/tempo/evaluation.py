#!/usr/bin/env python3
"""
Comprehensive Evaluation & Anomaly Stress-Test Suite for Multimodal Medaka Staging.

Evaluates:
  1. Normal unseen-temperature residuals (MAE, RMSE, signed bias, P90, Pearson/Spearman,
     frame FAR & embryo FAR) across all environmental branches:
       - no_temp
       - eat_linear
       - sharpe_schoolfield (primary nonlinear_temp)
       - mlp_spline
       - species_oracle_ref (upper-bound biophysical reference)
  2. Dual-track anomaly detection:
       - Track 1 (Tempo): |s_vis - s_env|, standardized |z_tempo| = |s_vis - s_env| / sigma(T, s_env),
         and sliding-window visual rate deviation |slope_vis - r_env|
       - Track 2 (Morphology): stage-binned prototype cosine distance `proto_cos_dist`
  3. Anomaly stress tests on all held-out test embryos:
       - arrest_4h, arrest_6h, arrest_8h
       - delay_0.5x, delay_0.7x
       - temp_mismatch_plus4, temp_mismatch_minus4, temp_mismatch_plus5, temp_mismatch_minus5
       - morph_perturb_track2 (Track-2 morphological anomaly sensitivity)
     Works identically for decoupled heads AND early_concat_shortcut counter-proof!
"""
import hashlib
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from models import StagePrototypeBank
from thermal_models import BaseThermalBranch, UncertaintyBandModel


def roc_auc_checked(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """
    Exact Mann-Whitney U ROC-AUC with tie averaging and strict finite/class checks.
    Never silently drops NaN/Inf scores or returns a fabricated 0.5 on single-class inputs.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_raw = int(len(y_score))
    valid = np.isfinite(y_score)
    n_finite = int(valid.sum())
    n_nonfinite = n_raw - n_finite
    if n_raw == 0 or n_nonfinite > 0:
        return {
            "auc": None,
            "n_raw": n_raw,
            "n_finite": n_finite,
            "n_nonfinite": n_nonfinite,
            "n_pos": int((y_true == 1).sum()),
            "n_neg": int((y_true == 0).sum()),
            "evaluable": False,
            "reason": "nonfinite_scores" if n_nonfinite > 0 else "empty_input",
        }
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "auc": None,
            "n_raw": n_raw,
            "n_finite": n_finite,
            "n_nonfinite": 0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "evaluable": False,
            "reason": "single_class",
        }
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    auc = float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return {
        "auc": auc,
        "n_raw": n_raw,
        "n_finite": n_finite,
        "n_nonfinite": 0,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "evaluable": True,
        "reason": None,
    }


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact Mann-Whitney U ROC-AUC; returns None if any score is non-finite or only one class exists."""
    return roc_auc_checked(y_true, y_score)["auc"]


def pearson_numpy(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm ** 2) * np.sum(ym ** 2)))
    return float(np.sum(xm * ym) / max(denom, 1e-12))


def spearman_numpy(x: np.ndarray, y: np.ndarray) -> float:
    def rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        r = np.empty(len(a), dtype=np.float64)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and s[j] == s[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        return r
    return pearson_numpy(rankdata(np.asarray(x, dtype=np.float64)), rankdata(np.asarray(y, dtype=np.float64)))


def compute_sliding_slope(stage_pred: np.ndarray, t_elapsed: np.ndarray, win_h: float = 1.5) -> np.ndarray:
    """Strictly causal sliding-window developmental rate slope ds_vis / dt."""
    L = len(stage_pred)
    slopes = np.zeros(L, dtype=np.float32)
    for i in range(L):
        t_cur = float(t_elapsed[i])
        j = int(np.searchsorted(t_elapsed[:i + 1], t_cur - win_h, side="left"))
        if i - j >= 2:
            dt = float(t_elapsed[i] - t_elapsed[j])
            if dt > 1e-4:
                xs = t_elapsed[j:i + 1].astype(np.float64)
                ys = stage_pred[j:i + 1].astype(np.float64)
                xm = xs - xs.mean()
                denom = float(np.sum(xm ** 2))
                if denom > 1e-8:
                    slopes[i] = float(np.sum(xm * (ys - ys.mean())) / denom)
    return slopes


@torch.inference_mode()
def predict_ensemble_sequence(
    models: List[torch.nn.Module],
    feat_in: np.ndarray,
    temp_c: Union[float, np.ndarray],
    t_elapsed: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run ensemble of temporal heads on a single embryo sequence.
    Returns:
      stage_pred: [L] float32 (ensemble mean s_vis)
      stage_aux:  [L] float32 (ensemble mean auxiliary per-frame s_vis)
      state_norm: [L, H] float32 for single-head models, or [L, K, H] float32 for K>1 ensembles
                  (preserving each head's own hidden coordinate basis so downstream prototype
                  scoring is invariant to independent hidden-unit permutations!).
    """
    L = len(feat_in)
    x = torch.from_numpy(feat_in[None, :, :]).to(device)
    temperatures = np.broadcast_to(np.asarray(temp_c, dtype=np.float32), (L,)).copy()
    t_tensor = torch.from_numpy(temperatures[None, :]).to(device)
    te_tensor = torch.from_numpy(np.asarray(t_elapsed, dtype=np.float32)[None, :]).to(device)

    preds, auxs, states = [], [], []
    for m in models:
        out = m(x, temp_c=t_tensor, t_elapsed=te_tensor)
        preds.append(out["stage_seq"].squeeze(0).detach().cpu().numpy())
        auxs.append(out["stage_frame_aux"].squeeze(0).detach().cpu().numpy())
        st = out["state_norm"].squeeze(0).detach().cpu().numpy().astype(np.float32)
        st_n = np.maximum(np.linalg.norm(st, axis=-1, keepdims=True), 1e-6)
        states.append((st / st_n).astype(np.float32))

    stage_pred = np.mean(preds, axis=0).astype(np.float32)
    stage_aux = np.mean(auxs, axis=0).astype(np.float32)
    if len(states) == 1:
        state_norm = states[0]
    else:
        state_norm = np.stack(states, axis=1).astype(np.float32)  # [L, K, H]
    return stage_pred, stage_aux, state_norm


def _first_consec_trigger_idx(mask_bool: np.ndarray, min_run: int = 3) -> Optional[int]:
    """
    Return the frame index where the alarm ACTUALLY FIRES (the min_run-th consecutive True),
    or None if the trajectory never triggers. Used identically for normal AND abnormal trajectories.
    """
    run = 0
    for idx, v in enumerate(mask_bool):
        if v:
            run += 1
            if run >= min_run:
                return idx
        else:
            run = 0
    return None


def _has_consec_run(mask_bool: np.ndarray, min_run: int = 3) -> bool:
    return _first_consec_trigger_idx(mask_bool, min_run=min_run) is not None


def calibrate_locked_alert_rules(
    models: List[torch.nn.Module],
    val_embs: List[dict],
    thermal_branches: Dict[str, BaseThermalBranch],
    uncertainty_model: UncertaintyBandModel,
    proto_bank: StagePrototypeBank,
    device: torch.device,
    warmup_hpf: float = 2.0,
    min_consec_frames: int = 3,
    fixed_raw_tau_h: float = 2.0,
    target_frame_fpr: float = 0.05,
) -> dict:
    """
    Calibrate and LOCK all alert thresholds, consecutive-frame count, and warmup time
    STRICTLY on internal validation embryos (`val_embs` from training temperatures ONLY).
    Zero test-temperature trajectories are touched here.
    """
    if not val_embs:
        raise ValueError("val_embs must be non-empty to calibrate locked alert rules without test leakage.")

    val_outputs = []
    for e in val_embs:
        p_v, _, z_v = predict_ensemble_sequence(models, e["feat_in"], e["temp_c"], e["t_elapsed"], device)
        val_outputs.append((p_v, z_v))

    q_pct = (1.0 - float(target_frame_fpr)) * 100.0
    pr_scale = max(proto_bank.global_p95, 1e-3)
    per_branch: Dict[str, dict] = {}

    for bname, branch in thermal_branches.items():
        raw_all, z_all, dual_all = [], [], []
        per_emb_scores = []
        for e, (pv, zv) in zip(val_embs, val_outputs):
            s_env = branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
            valid = e["t_hpf"] >= warmup_hpf
            if int(valid.sum()) == 0:
                continue
            sc_raw = np.abs(pv[valid] - s_env[valid])
            sig = uncertainty_model.predict_sigma(e["temp_c"], s_env[valid])
            sc_z = sc_raw / np.maximum(sig, 1e-4)
            pr = proto_bank.score(zv[valid], s_env[valid])
            dual = np.maximum(sc_z / 2.5, pr / pr_scale)
            raw_all.append(sc_raw)
            z_all.append(sc_z)
            dual_all.append(dual)
            per_emb_scores.append((sc_raw, sc_z, dual))

        if not raw_all:
            raise ValueError(f"No valid post-warmup frames in val_embs for branch={bname}")

        tau_raw = float(np.percentile(np.concatenate(raw_all), q_pct))
        tau_z = float(np.percentile(np.concatenate(z_all), q_pct))
        tau_dual = float(np.percentile(np.concatenate(dual_all), q_pct))

        n_v_embs = len(per_emb_scores)
        far_fixed = sum(_has_consec_run(sr > fixed_raw_tau_h, min_run=min_consec_frames) for sr, _, _ in per_emb_scores)
        far_raw = sum(_has_consec_run(sr > tau_raw, min_run=min_consec_frames) for sr, _, _ in per_emb_scores)
        far_dual = sum(_has_consec_run(sd > tau_dual, min_run=min_consec_frames) for _, _, sd in per_emb_scores)

        # Store FULL IEEE-754 float precision (zero rounding!) so validation FAR and test replay
        # execute against the EXACT SAME floating-point threshold bit-for-bit.
        per_branch[bname] = {
            "tau_raw_val_p95_h": tau_raw,
            "tau_z_val_p95": tau_z,
            "tau_dual_val_p95": tau_dual,
            "val_normal_embryo_far_fixed_2h_pct": round(100.0 * far_fixed / max(n_v_embs, 1), 2),
            "val_normal_embryo_far_val_p95_raw_pct": round(100.0 * far_raw / max(n_v_embs, 1), 2),
            "val_normal_embryo_far_val_p95_dual_pct": round(100.0 * far_dual / max(n_v_embs, 1), 2),
        }

    return {
        "calibration_source": "internal_val_embryos_train_temps_only",
        "n_val_embryos": len(val_embs),
        "warmup_hpf": float(warmup_hpf),
        "min_consec_frames": int(min_consec_frames),
        "fixed_raw_tau_h": float(fixed_raw_tau_h),
        "target_frame_fpr": float(target_frame_fpr),
        "per_branch": per_branch,
    }


def eval_normal_residuals(
    preds_list: List[np.ndarray],
    embryos: List[dict],
    s_ref_list: List[np.ndarray],
    uncertainty_model: Optional[UncertaintyBandModel] = None,
    proto_bank: Optional[StagePrototypeBank] = None,
    states_list: Optional[List[np.ndarray]] = None,
    max_s_env: float = 999.0,
    min_hpf: float = 2.0,
) -> dict:
    """Evaluate normal unseen-temperature residual statistics & false-alarm rates."""
    all_abs, all_signed, all_pred, all_ref, all_z, all_proto = [], [], [], [], [], []
    emb_c3_2h, emb_max_2h, emb_c3_z25 = 0, 0, 0
    n_eval_embs = 0

    for idx, (pred, e, s_ref) in enumerate(zip(preds_list, embryos, s_ref_list)):
        m = (e["t_hpf"] >= min_hpf) & (s_ref <= max_s_env)
        if int(m.sum()) == 0:
            continue
        n_eval_embs += 1
        p_m = pred[m]
        r_m = s_ref[m]
        diff = p_m - r_m
        ad = np.abs(diff)
        all_abs.append(ad)
        all_signed.append(diff)
        all_pred.append(p_m)
        all_ref.append(r_m)

        if np.any(ad > 2.0):
            emb_max_2h += 1
        if _has_consec_run(ad > 2.0, min_run=3):
            emb_c3_2h += 1

        if uncertainty_model is not None:
            sig = uncertainty_model.predict_sigma(e["temp_c"], r_m)
            z_abs = np.abs(diff) / np.maximum(sig, 1e-4)
            all_z.append(z_abs)
            if _has_consec_run(z_abs > 2.5, min_run=3):
                emb_c3_z25 += 1

        if proto_bank is not None and states_list is not None:
            pdist = proto_bank.score(states_list[idx][m], r_m)
            all_proto.append(pdist)

    if not all_abs:
        return {"n_embryos": 0, "n_frames_eval": 0, "mae_h": 0.0}

    cat_a = np.concatenate(all_abs)
    cat_s = np.concatenate(all_signed)
    cat_p = np.concatenate(all_pred)
    cat_r = np.concatenate(all_ref)

    res = {
        "n_embryos": n_eval_embs,
        "n_frames_eval": int(len(cat_a)),
        "mae_h": round(float(cat_a.mean()), 4),
        "rmse_h": round(float(np.sqrt((cat_s ** 2).mean())), 4),
        "signed_bias_h": round(float(cat_s.mean()), 4),
        "p90_abs_err_h": round(float(np.percentile(cat_a, 90)), 4),
        "pearson_r": round(pearson_numpy(cat_p, cat_r), 4),
        "spearman_rho": round(spearman_numpy(cat_p, cat_r), 4),
        "frame_far_gt_1_5h_pct": round(float((cat_a > 1.5).mean() * 100.0), 2),
        "frame_far_gt_2_0h_pct": round(float((cat_a > 2.0).mean() * 100.0), 2),
        "frame_far_gt_3_0h_pct": round(float((cat_a > 3.0).mean() * 100.0), 2),
        "embryo_far_consec3_gt_2_0h_pct": round(100.0 * emb_c3_2h / max(n_eval_embs, 1), 2),
        "embryo_far_max_gt_2_0h_pct": round(100.0 * emb_max_2h / max(n_eval_embs, 1), 2),
    }
    if all_z:
        cat_z = np.concatenate(all_z)
        res["mean_abs_z_tempo"] = round(float(cat_z.mean()), 4)
        res["frame_far_z_gt_2_5_pct"] = round(float((cat_z > 2.5).mean() * 100.0), 2)
        res["embryo_far_consec3_z_gt_2_5_pct"] = round(100.0 * emb_c3_z25 / max(n_eval_embs, 1), 2)
    if all_proto:
        cat_pr = np.concatenate(all_proto)
        res["mean_proto_cos_dist"] = round(float(cat_pr.mean()), 5)
        res["p95_proto_cos_dist"] = round(float(np.percentile(cat_pr, 95)), 5)
    return res


def _build_anomaly_scenario(
    e: dict,
    anomaly_type: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, int, float]:
    """
    Construct realistic synthetic anomaly stream from a normal held-out test embryo:
      Returns:
        feat_abn:      [L, D] float32 perturbed visual feature sequence
        reported_temp: float reported sensor temperature (equals true temp except temp_mismatch)
        onset_idx:     int frame index where anomaly starts
        onset_hpf:     float hpf where anomaly starts

    CRITICAL for early_concat_shortcut verification:
      The physical clock `e["t_elapsed"]` is NEVER frozen or slowed!
      In arrest/delay, images freeze/slow while time keeps advancing.
      In temp_mismatch, images develop at true temp while sensor reports temp + delta_T.
    """
    L = int(e["L"])
    t_hpf = e["t_hpf"]
    feat = e["feat_in"]
    true_temp = float(e["temp_c"])

    if anomaly_type in ("arrest_4h", "arrest_6h", "arrest_8h"):
        h_cut = float(anomaly_type.split("_")[1].replace("h", ""))
        oidx = min(int(np.searchsorted(t_hpf, h_cut)), L - 1)
        idxs = np.arange(L)
        idxs[oidx:] = oidx
        return feat[idxs].copy(), true_temp, oidx, float(t_hpf[oidx])

    if anomaly_type in ("delay_0.5x", "delay_0.7x"):
        factor = 0.5 if anomaly_type == "delay_0.5x" else 0.7
        oidx = min(int(np.searchsorted(t_hpf, 4.0)), L - 1)
        idxs = np.arange(L)
        post = np.arange(L - oidx, dtype=np.float64)
        idxs[oidx:] = np.clip(oidx + np.floor(post * factor).astype(np.int64), 0, L - 1)
        return feat[idxs].copy(), true_temp, oidx, float(t_hpf[oidx])

    if anomaly_type.startswith("temp_mismatch_"):
        # Sensor misreports water temp by +4/-4/+5/-5 C from hpf >= 2.0h
        tag = anomaly_type.replace("temp_mismatch_", "")
        sign = 1.0 if tag.startswith("plus") else -1.0
        mag = float(tag.replace("plus", "").replace("minus", ""))
        oidx = min(int(np.searchsorted(t_hpf, 2.0)), L - 1)
        return feat.copy(), true_temp + sign * mag, oidx, float(t_hpf[oidx])

    if anomaly_type == "morph_perturb_track2":
        # Morphological anomaly (e.g., localized tissue malformation / necrosis) starting at 8h:
        # Perturbs feature direction off the normal developmental manifold while keeping rough norm!
        oidx = min(int(np.searchsorted(t_hpf, 8.0)), L - 1)
        f_abn = feat.copy()
        D = feat.shape[1]
        perm = rng.permutation(D)
        # Mix 60% scrambled morphological channels + 40% original after onset (ramp over 5 frames)
        for k in range(oidx, L):
            w = min(1.0, (k - oidx + 1) / 5.0)
            f_abn[k] = (1.0 - 0.65 * w) * feat[k] + (0.65 * w) * feat[k, perm]
        return f_abn, true_temp, oidx, float(t_hpf[oidx])

    raise ValueError(f"Unknown anomaly_type: {anomaly_type}")


STRESS_TEST_TYPES: List[str] = [
    "arrest_4h",
    "arrest_6h",
    "arrest_8h",
    "delay_0.5x",
    "delay_0.7x",
    "temp_mismatch_plus4",
    "temp_mismatch_minus4",
    "temp_mismatch_plus5",
    "temp_mismatch_minus5",
    "morph_perturb_track2",
]


def scenario_inputs(e, kind, seed):
    """Use one reproducible perturbation per donor, independent of batch order."""
    key = f"{seed}/{e.get('embryo_id', 'anonymous')}/{kind}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    # Never move a late event earlier to manufacture enough post-event frames.
    onset = (float(kind.split("_")[1][:-1]) if kind.startswith("arrest_") else
             4.0 if kind.startswith("delay_") else 8.0 if kind == "morph_perturb_track2" else 2.0)
    if e["t_hpf"][-1] < onset:
        return e["feat_in"], np.full(e["L"], e["temp_c"], np.float32), e["L"]
    feat, reported, start, _ = _build_anomaly_scenario(e, kind, rng)
    # The frozen or slowed image at the pivot is still the original frame.
    if kind.startswith(("arrest_", "delay_")):
        start += 1
    sensor = np.full(e["L"], e["temp_c"], dtype=np.float32)
    sensor[start:] = reported
    return feat, sensor, start


def scenario_clock(e, branch, reported, start):
    """Integrate a changed sensor reading forward from its timestamp only."""
    hours = np.asarray(e["t_elapsed"], dtype=np.float32)
    normal = branch.predict_stage(e["temp_c"], hours, e["hpf_init"])
    if reported == e["temp_c"] or start >= len(hours):
        return normal
    result = normal.copy()
    result[start:] = branch.predict_stage(reported, hours[start:] - hours[start], normal[start])
    return result


def evaluate_anomaly_stress_suite(
    models: List[torch.nn.Module],
    test_embs: List[dict],
    thermal_branches: Dict[str, BaseThermalBranch],
    primary_branch_name: str,
    uncertainty_model: UncertaintyBandModel,
    proto_bank: StagePrototypeBank,
    locked_alert_rules: dict,
    device: torch.device,
    max_s_env: float = 999.0,
    seed: int = 20261203,
) -> Dict[str, dict]:
    """
    Run the complete anomaly stress-test suite on all held-out test embryos by replaying
    the FROZEN `locked_alert_rules` (calibrated strictly on internal validation embryos).
    Both normal and abnormal trajectories are evaluated under the EXACT SAME alarm rule:
      (score > locked_threshold) for `min_consec_frames` consecutive frames after `warmup_hpf`.
    Zero test-set percentile fitting is performed.
    """
    if not locked_alert_rules or "per_branch" not in locked_alert_rules:
        raise ValueError("locked_alert_rules (calibrated strictly on internal val_embs) is required.")

    warmup_hpf = float(locked_alert_rules["warmup_hpf"])
    min_consec = int(locked_alert_rules["min_consec_frames"])
    fixed_tau_h = float(locked_alert_rules["fixed_raw_tau_h"])
    # Pre-compute normal predictions once
    norm_outputs = []
    for e in test_embs:
        p_n, _, z_n = predict_ensemble_sequence(models, e["feat_in"], e["temp_c"], e["t_elapsed"], device)
        norm_outputs.append((p_n, z_n))

    compare_branches = []
    for bname in (primary_branch_name, "eat_linear", "no_temp"):
        if bname in thermal_branches and bname not in compare_branches:
            compare_branches.append(bname)

    suite_results: Dict[str, dict] = {}

    def _safe_auc(y_arr, s_arr, nonfinite_counter):
        st = roc_auc_checked(y_arr, s_arr)
        nonfinite_counter[0] += st["n_nonfinite"]
        return round(st["auc"], 4) if st["evaluable"] and st["auc"] is not None else None

    def _eval_branch_on_masks(bname, branch, b_rule, abn_outputs, meta_list, masks_override=None):
        tau_raw_val = float(b_rule["tau_raw_val_p95_h"])
        tau_dual_val = float(b_rule["tau_dual_val_p95"])

        fy_raw, fs_raw, ey_raw, es_raw = [], [], [], []
        fy_z, fs_z, ey_z, es_z = [], [], [], []
        fy_slope, fs_slope = [], []
        fy_proto, fs_proto, ey_proto, es_proto = [], [], [], []
        fy_dual, fs_dual, ey_dual, es_dual = [], [], [], []

        per_emb_records = []
        n_total_post_frames = 0
        n_valid_post_frames = 0
        n_excluded_post_frames = 0

        for idx_e, (e, (pn, zn), (pa, za), (rep_temp, oidx, ohpf)) in enumerate(
            zip(test_embs, norm_outputs, abn_outputs, meta_list)
        ):
            s_env_norm = branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
            s_env_abn = scenario_clock(e, branch, rep_temp, oidx)
            r_env_norm = branch.predict_rate(e["temp_c"])
            r_env_abn = branch.predict_rate(rep_temp)

            post_base = (e["t_hpf"] >= warmup_hpf) & (np.arange(e["L"]) >= oidx)
            n_total_post_frames += int(post_base.sum())
            if masks_override is not None:
                full_valid = masks_override[idx_e]
            else:
                full_valid = (e["t_hpf"] >= warmup_hpf) & (s_env_norm <= max_s_env)
            post_valid = full_valid & (np.arange(e["L"]) >= oidx)
            n_valid_post_frames += int(post_valid.sum())
            n_excluded_post_frames += int(post_base.sum()) - int(post_valid.sum())
            if int(post_valid.sum()) < max(4, min_consec):
                continue

            # Compute full post-warmup trajectory scores (NEVER slice away pre-onset alarms!)
            sc_raw_n_full = np.abs(pn[full_valid] - s_env_norm[full_valid])
            sc_raw_a_full = np.abs(pa[full_valid] - s_env_abn[full_valid])
            sig_n_full = uncertainty_model.predict_sigma(e["temp_c"], s_env_norm[full_valid])
            sig_a_full = uncertainty_model.predict_sigma(rep_temp, s_env_abn[full_valid])
            before = np.flatnonzero(full_valid) < oidx
            sig_a_full[before] = sig_n_full[before]
            sc_z_n_full = sc_raw_n_full / np.maximum(sig_n_full, 1e-4)
            sc_z_a_full = sc_raw_a_full / np.maximum(sig_a_full, 1e-4)
            pr_n_full = proto_bank.score(zn[full_valid], s_env_norm[full_valid])
            pr_a_full = proto_bank.score(za[full_valid], s_env_abn[full_valid])
            pr_scale = max(proto_bank.global_p95, 1e-3)
            dual_n_full = np.maximum(sc_z_n_full / 2.5, pr_n_full / pr_scale)
            dual_a_full = np.maximum(sc_z_a_full / 2.5, pr_a_full / pr_scale)

            # Post-onset slice strictly for post-onset ROC-AUC
            post_in_full = post_valid[full_valid]
            sc_raw_n = sc_raw_n_full[post_in_full]
            sc_raw_a = sc_raw_a_full[post_in_full]
            sc_z_n = sc_z_n_full[post_in_full]
            sc_z_a = sc_z_a_full[post_in_full]
            sl_n = np.abs(compute_sliding_slope(pn, e["t_elapsed"])[post_valid] - r_env_norm)
            sl_a = np.abs(compute_sliding_slope(pa, e["t_elapsed"])[post_valid] - r_env_abn)
            pr_n = pr_n_full[post_in_full]
            pr_a = pr_a_full[post_in_full]
            dual_n = dual_n_full[post_in_full]
            dual_a = dual_a_full[post_in_full]

            n_v = len(sc_raw_n)
            zeros = np.zeros(n_v, dtype=np.int64)
            ones = np.ones(n_v, dtype=np.int64)

            fy_raw.extend([zeros, ones]); fs_raw.extend([sc_raw_n, sc_raw_a])
            fy_z.extend([zeros, ones]); fs_z.extend([sc_z_n, sc_z_a])
            fy_slope.extend([zeros, ones]); fs_slope.extend([sl_n, sl_a])
            fy_proto.extend([zeros, ones]); fs_proto.extend([pr_n, pr_a])
            fy_dual.extend([zeros, ones]); fs_dual.extend([dual_n, dual_a])

            ey_raw.extend([0, 1]); es_raw.extend([float(sc_raw_n.max()), float(sc_raw_a.max())])
            ey_z.extend([0, 1]); es_z.extend([float(sc_z_n.max()), float(sc_z_a.max())])
            ey_proto.extend([0, 1]); es_proto.extend([float(pr_n.max()), float(pr_a.max())])
            ey_dual.extend([0, 1]); es_dual.extend([float(dual_n.max()), float(dual_a.max())])

            # Pass FULL post-warmup trajectory to alarm replay so pre-onset early alarms are NEVER dropped!
            per_emb_records.append((e["t_hpf"][full_valid], ohpf, sc_raw_n_full, sc_raw_a_full, dual_n_full, dual_a_full))

        if not per_emb_records:
            return {
                "n_embryos": 0,
                "n_total_post_frames": n_total_post_frames,
                "n_valid_post_frames": n_valid_post_frames,
                "n_excluded_post_frames": n_excluded_post_frames,
            }

        def _classify_pair(sc_n, sc_a, t_full, ohpf, tau):
            n_idx = _first_consec_trigger_idx(sc_n > tau, min_run=min_consec)
            a_idx = _first_consec_trigger_idx(sc_a > tau, min_run=min_consec)
            n_far = n_idx is not None
            if a_idx is None:
                return n_far, False, False, None
            alarm_hpf = float(t_full[a_idx])
            if alarm_hpf < ohpf:
                return n_far, True, False, None
            return n_far, False, True, alarm_hpf - ohpf

        far_2h_embs, pre_2h_embs, det_2h, dly_2h = 0, 0, 0, []
        far_val_raw_embs, pre_val_raw_embs, det_val_raw, dly_val_raw = 0, 0, 0, []
        far_val_dual_embs, pre_val_dual_embs, det_val_dual, dly_val_dual = 0, 0, 0, []

        for t_full, ohpf, sc_raw_n, sc_raw_a, dual_n, dual_a in per_emb_records:
            nf, pf, cd, dl = _classify_pair(sc_raw_n, sc_raw_a, t_full, ohpf, fixed_tau_h)
            if nf: far_2h_embs += 1
            if pf: pre_2h_embs += 1
            if cd: det_2h += 1; dly_2h.append(dl)

            nf, pf, cd, dl = _classify_pair(sc_raw_n, sc_raw_a, t_full, ohpf, tau_raw_val)
            if nf: far_val_raw_embs += 1
            if pf: pre_val_raw_embs += 1
            if cd: det_val_raw += 1; dly_val_raw.append(dl)

            nf, pf, cd, dl = _classify_pair(dual_n, dual_a, t_full, ohpf, tau_dual_val)
            if nf: far_val_dual_embs += 1
            if pf: pre_val_dual_embs += 1
            if cd: det_val_dual += 1; dly_val_dual.append(dl)

        n_e = len(per_emb_records)
        nonfinite_cnt = [0]
        return {
            "n_embryos": n_e,
            "n_total_post_frames": n_total_post_frames,
            "n_valid_post_frames": n_valid_post_frames,
            "n_excluded_post_frames": n_excluded_post_frames,
            "locked_rule_warmup_hpf": warmup_hpf,
            "locked_rule_min_consec_frames": min_consec,
            "frame_auc_raw": _safe_auc(np.concatenate(fy_raw), np.concatenate(fs_raw), nonfinite_cnt),
            "embryo_auc_raw": _safe_auc(np.array(ey_raw), np.array(es_raw), nonfinite_cnt),
            "frame_auc_z_tempo": _safe_auc(np.concatenate(fy_z), np.concatenate(fs_z), nonfinite_cnt),
            "embryo_auc_z_tempo": _safe_auc(np.array(ey_z), np.array(es_z), nonfinite_cnt),
            "frame_auc_slope": _safe_auc(np.concatenate(fy_slope), np.concatenate(fs_slope), nonfinite_cnt),
            "frame_auc_proto_track2": _safe_auc(np.concatenate(fy_proto), np.concatenate(fs_proto), nonfinite_cnt),
            "embryo_auc_proto_track2": _safe_auc(np.array(ey_proto), np.array(es_proto), nonfinite_cnt),
            "frame_auc_dual_track": _safe_auc(np.concatenate(fy_dual), np.concatenate(fs_dual), nonfinite_cnt),
            "embryo_auc_dual_track": _safe_auc(np.array(ey_dual), np.array(es_dual), nonfinite_cnt),
            "n_nonfinite_scores": nonfinite_cnt[0],
            "normal_embryo_far_consec_fixed_2h_pct": round(100.0 * far_2h_embs / max(n_e, 1), 2),
            "pre_onset_false_alarm_fixed_2h_pct": round(100.0 * pre_2h_embs / max(n_e, 1), 2),
            "post_onset_clean_recall_fixed_2h_pct": round(100.0 * det_2h / max(n_e, 1), 2),
            "any_alarm_fixed_2h_pct": round(100.0 * (pre_2h_embs + det_2h) / max(n_e, 1), 2),
            "mean_delay_consec_fixed_2h_h": round(float(np.mean(dly_2h)), 3) if dly_2h else None,
            "val_locked_tau_raw_p95_h": tau_raw_val,
            "normal_embryo_far_val_locked_raw_pct": round(100.0 * far_val_raw_embs / max(n_e, 1), 2),
            "pre_onset_false_alarm_val_locked_raw_pct": round(100.0 * pre_val_raw_embs / max(n_e, 1), 2),
            "post_onset_clean_recall_val_locked_raw_pct": round(100.0 * det_val_raw / max(n_e, 1), 2),
            "any_alarm_val_locked_raw_pct": round(100.0 * (pre_val_raw_embs + det_val_raw) / max(n_e, 1), 2),
            "mean_delay_val_locked_raw_h": round(float(np.mean(dly_val_raw)), 3) if dly_val_raw else None,
            "val_locked_tau_dual_p95": tau_dual_val,
            "normal_embryo_far_val_locked_dual_pct": round(100.0 * far_val_dual_embs / max(n_e, 1), 2),
            "pre_onset_false_alarm_val_locked_dual_pct": round(100.0 * pre_val_dual_embs / max(n_e, 1), 2),
            "post_onset_clean_recall_val_locked_dual_pct": round(100.0 * det_val_dual / max(n_e, 1), 2),
            "any_alarm_val_locked_dual_pct": round(100.0 * (pre_val_dual_embs + det_val_dual) / max(n_e, 1), 2),
            "dual_mean_delay_val_locked_h": round(float(np.mean(dly_val_dual)), 3) if dly_val_dual else None,
        }

    # Precompute intersection mask across all compare_branches per test embryo (common observation interval)
    shared_full_masks = []
    for e in test_embs:
        m_shared = e["t_hpf"] >= warmup_hpf
        for bname in compare_branches:
            s_env_b = thermal_branches[bname].predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
            m_shared = m_shared & (s_env_b <= max_s_env)
        shared_full_masks.append(m_shared)

    for atype in STRESS_TEST_TYPES:
        abn_outputs = []
        meta_list = []
        for e in test_embs:
            f_abn, sensor, oidx = scenario_inputs(e, atype, seed)
            rep_temp = float(sensor[-1])
            ohpf = float(e["t_hpf"][min(oidx, e["L"] - 1)])
            p_a, _, z_a = predict_ensemble_sequence(models, f_abn, sensor, e["t_elapsed"], device)
            abn_outputs.append((p_a, z_a))
            meta_list.append((rep_temp, oidx, ohpf))

        scenario_res: Dict[str, dict] = {}
        for bname in compare_branches:
            branch = thermal_branches[bname]
            b_rule = locked_alert_rules["per_branch"][bname]
            res_b = _eval_branch_on_masks(bname, branch, b_rule, abn_outputs, meta_list, masks_override=None)
            res_b["common_interval"] = _eval_branch_on_masks(
                bname, branch, b_rule, abn_outputs, meta_list, masks_override=shared_full_masks
            )
            scenario_res[bname] = res_b

        suite_results[atype] = scenario_res
    return suite_results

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
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from models import StagePrototypeBank
from thermal_models import BaseThermalBranch, UncertaintyBandModel


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with tie averaging (pure NumPy)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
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
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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
    temp_c: float,
    t_elapsed: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run ensemble of temporal heads on a single embryo sequence.
    Returns:
      stage_pred: [L] float32 (ensemble mean s_vis)
      stage_aux:  [L] float32 (ensemble mean auxiliary per-frame s_vis)
      state_norm: [L, H] float32 (L2-normalized ensemble mean state z_t)
    """
    L = len(feat_in)
    x = torch.from_numpy(feat_in[None, :, :]).to(device)
    t_tensor = torch.full((1, L), float(temp_c), dtype=torch.float32, device=device)
    te_tensor = torch.from_numpy(np.asarray(t_elapsed, dtype=np.float32)[None, :]).to(device)

    preds, auxs, states = [], [], []
    for m in models:
        out = m(x, temp_c=t_tensor, t_elapsed=te_tensor)
        preds.append(out["stage_seq"].squeeze(0).detach().cpu().numpy())
        auxs.append(out["stage_frame_aux"].squeeze(0).detach().cpu().numpy())
        states.append(out["state_norm"].squeeze(0).detach().cpu().numpy())

    stage_pred = np.mean(preds, axis=0).astype(np.float32)
    stage_aux = np.mean(auxs, axis=0).astype(np.float32)
    state_mean = np.mean(states, axis=0).astype(np.float32)
    norms = np.maximum(np.linalg.norm(state_mean, axis=-1, keepdims=True), 1e-6)
    state_norm = (state_mean / norms).astype(np.float32)
    return stage_pred, stage_aux, state_norm


def _has_consec_run(mask_bool: np.ndarray, min_run: int = 3) -> bool:
    run = 0
    for v in mask_bool:
        if v:
            run += 1
            if run >= min_run:
                return True
        else:
            run = 0
    return False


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
        oidx = min(int(np.searchsorted(t_hpf, h_cut)), max(1, L - 10))
        idxs = np.arange(L)
        idxs[oidx:] = oidx
        return feat[idxs].copy(), true_temp, oidx, float(t_hpf[oidx])

    if anomaly_type in ("delay_0.5x", "delay_0.7x"):
        factor = 0.5 if anomaly_type == "delay_0.5x" else 0.7
        oidx = min(int(np.searchsorted(t_hpf, 4.0)), max(1, L - 10))
        idxs = np.arange(L)
        post = np.arange(L - oidx, dtype=np.float64)
        idxs[oidx:] = np.clip(oidx + np.floor(post * factor).astype(np.int64), 0, L - 1)
        return feat[idxs].copy(), true_temp, oidx, float(t_hpf[oidx])

    if anomaly_type.startswith("temp_mismatch_"):
        # Sensor misreports water temp by +4/-4/+5/-5 C from hpf >= 2.0h
        tag = anomaly_type.replace("temp_mismatch_", "")
        sign = 1.0 if tag.startswith("plus") else -1.0
        mag = float(tag.replace("plus", "").replace("minus", ""))
        oidx = min(int(np.searchsorted(t_hpf, 2.0)), max(1, L - 10))
        return feat.copy(), true_temp + sign * mag, oidx, float(t_hpf[oidx])

    if anomaly_type == "morph_perturb_track2":
        # Morphological anomaly (e.g., localized tissue malformation / necrosis) starting at 8h:
        # Perturbs feature direction off the normal developmental manifold while keeping rough norm!
        oidx = min(int(np.searchsorted(t_hpf, 8.0)), max(1, L - 10))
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


def evaluate_anomaly_stress_suite(
    models: List[torch.nn.Module],
    test_embs: List[dict],
    thermal_branches: Dict[str, BaseThermalBranch],
    primary_branch_name: str,
    uncertainty_model: UncertaintyBandModel,
    proto_bank: StagePrototypeBank,
    device: torch.device,
    max_s_env: float = 999.0,
    seed: int = 20261203,
) -> Dict[str, dict]:
    """
    Run the complete anomaly stress-test suite on all held-out test embryos.
    Reports metrics for the primary thermal branch, plus `no_temp` and `eat_linear`
    comparisons for every scenario.
    """
    rng = np.random.default_rng(seed)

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
    for atype in STRESS_TEST_TYPES:
        abn_outputs = []
        meta_list = []
        for e in test_embs:
            f_abn, rep_temp, oidx, ohpf = _build_anomaly_scenario(e, atype, rng)
            p_a, _, z_a = predict_ensemble_sequence(models, f_abn, rep_temp, e["t_elapsed"], device)
            abn_outputs.append((p_a, z_a))
            meta_list.append((rep_temp, oidx, ohpf))

        scenario_res: Dict[str, dict] = {}
        for bname in compare_branches:
            branch = thermal_branches[bname]

            fy_raw, fs_raw, ey_raw, es_raw = [], [], [], []
            fy_z, fs_z, ey_z, es_z = [], [], [], []
            fy_slope, fs_slope = [], []
            fy_proto, fs_proto, ey_proto, es_proto = [], [], [], []
            fy_dual, fs_dual, ey_dual, es_dual = [], [], [], []

            norm_raw_all, norm_z_all, norm_dual_all = [], [], []
            per_emb_records = []

            for e, (pn, zn), (pa, za), (rep_temp, oidx, ohpf) in zip(test_embs, norm_outputs, abn_outputs, meta_list):
                s_env_norm = branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
                s_env_abn = branch.predict_stage(rep_temp, e["t_elapsed"], e["hpf_init"])
                r_env_norm = branch.predict_rate(e["temp_c"])
                r_env_abn = branch.predict_rate(rep_temp)

                valid = (np.arange(e["L"]) > oidx) & (s_env_norm <= max_s_env)
                if int(valid.sum()) < 4:
                    continue

                # Track 1A: Raw cross-modal residual |s_vis - s_env|
                sc_raw_n = np.abs(pn[valid] - s_env_norm[valid])
                sc_raw_a = np.abs(pa[valid] - s_env_abn[valid])

                # Track 1B: Standardized residual |z_tempo| = |s_vis - s_env| / sigma(T, s_env)
                sig_n = uncertainty_model.predict_sigma(e["temp_c"], s_env_norm[valid])
                sig_a = uncertainty_model.predict_sigma(rep_temp, s_env_abn[valid])
                sc_z_n = sc_raw_n / np.maximum(sig_n, 1e-4)
                sc_z_a = sc_raw_a / np.maximum(sig_a, 1e-4)

                # Track 1C: Sliding-window rate deviation
                sl_n = np.abs(compute_sliding_slope(pn, e["t_elapsed"])[valid] - r_env_norm)
                sl_a = np.abs(compute_sliding_slope(pa, e["t_elapsed"])[valid] - r_env_abn)

                # Track 2: Stage-binned morphological prototype cosine distance
                pr_n = proto_bank.score(zn[valid], s_env_norm[valid])
                pr_a = proto_bank.score(za[valid], s_env_abn[valid])
                pr_scale = max(proto_bank.global_p95, 1e-3)

                # Dual-track fused anomaly score: max(z_tempo / 2.5, proto_cos_dist / p95)
                dual_n = np.maximum(sc_z_n / 2.5, pr_n / pr_scale)
                dual_a = np.maximum(sc_z_a / 2.5, pr_a / pr_scale)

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

                norm_raw_all.append(sc_raw_n)
                norm_z_all.append(sc_z_n)
                norm_dual_all.append(dual_n)
                per_emb_records.append((e["t_hpf"][valid], ohpf, sc_raw_n, sc_raw_a, sc_z_a, dual_a))

            if not norm_raw_all:
                scenario_res[bname] = {"n_embryos": 0}
                continue

            tau_raw_5pct = float(np.percentile(np.concatenate(norm_raw_all), 95))
            tau_dual_5pct = float(np.percentile(np.concatenate(norm_dual_all), 95))

            det_2h, dly_2h = 0, []
            det_5fpr, dly_5fpr = 0, []
            det_dual_5fpr, dly_dual_5fpr = 0, []
            far_2h_embs = 0

            for t_post, ohpf, sc_raw_n, sc_raw_a, sc_z_a, dual_a in per_emb_records:
                if _has_consec_run(sc_raw_n > 2.0, min_run=3):
                    far_2h_embs += 1
                h2 = np.where(sc_raw_a > 2.0)[0]
                if len(h2) > 0:
                    det_2h += 1
                    dly_2h.append(float(t_post[h2[0]] - ohpf))
                h5 = np.where(sc_raw_a > tau_raw_5pct)[0]
                if len(h5) > 0:
                    det_5fpr += 1
                    dly_5fpr.append(float(t_post[h5[0]] - ohpf))
                hd = np.where(dual_a > tau_dual_5pct)[0]
                if len(hd) > 0:
                    det_dual_5fpr += 1
                    dly_dual_5fpr.append(float(t_post[hd[0]] - ohpf))

            n_e = len(per_emb_records)
            scenario_res[bname] = {
                "n_embryos": n_e,
                "frame_auc_raw": round(roc_auc_numpy(np.concatenate(fy_raw), np.concatenate(fs_raw)), 4),
                "embryo_auc_raw": round(roc_auc_numpy(np.array(ey_raw), np.array(es_raw)), 4),
                "frame_auc_z_tempo": round(roc_auc_numpy(np.concatenate(fy_z), np.concatenate(fs_z)), 4),
                "embryo_auc_z_tempo": round(roc_auc_numpy(np.array(ey_z), np.array(es_z)), 4),
                "frame_auc_slope": round(roc_auc_numpy(np.concatenate(fy_slope), np.concatenate(fs_slope)), 4),
                "frame_auc_proto_track2": round(roc_auc_numpy(np.concatenate(fy_proto), np.concatenate(fs_proto)), 4),
                "embryo_auc_proto_track2": round(roc_auc_numpy(np.array(ey_proto), np.array(es_proto)), 4),
                "frame_auc_dual_track": round(roc_auc_numpy(np.concatenate(fy_dual), np.concatenate(fs_dual)), 4),
                "embryo_auc_dual_track": round(roc_auc_numpy(np.array(ey_dual), np.array(es_dual)), 4),
                "recall_at_2_0h_pct": round(100.0 * det_2h / max(n_e, 1), 2),
                "mean_delay_at_2_0h_h": round(float(np.mean(dly_2h)), 3) if dly_2h else None,
                "normal_embryo_far_consec3_2h_pct": round(100.0 * far_2h_embs / max(n_e, 1), 2),
                "tau_raw_5pct_fpr_h": round(tau_raw_5pct, 3),
                "recall_at_5pct_fpr_pct": round(100.0 * det_5fpr / max(n_e, 1), 2),
                "mean_delay_at_5pct_fpr_h": round(float(np.mean(dly_5fpr)), 3) if dly_5fpr else None,
                "dual_recall_at_5pct_fpr_pct": round(100.0 * det_dual_5fpr / max(n_e, 1), 2),
                "dual_mean_delay_at_5pct_fpr_h": round(float(np.mean(dly_dual_5fpr)), 3) if dly_dual_5fpr else None,
            }

        suite_results[atype] = scenario_res
    return suite_results

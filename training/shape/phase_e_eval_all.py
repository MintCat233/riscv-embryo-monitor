import csv
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from embryo.metrics import grouped_metrics
from embryo.sampling import build_windows
from train_v2 import DecoupledEmbryoNetV2, set_seed

DEVICE = torch.device("cuda")


class FlatPixels(Dataset):
    def __init__(self, path, n):
        self.path = str(path); self.n = n; self.arr = None
    def __len__(self): return self.n
    def __getitem__(self, i):
        if self.arr is None: self.arr = np.load(self.path, mmap_mode="r")
        return np.array(self.arr[i], copy=True), i


@torch.inference_mode()
def extract_backbone_features(model, pixels_path, n, batch_size=512):
    model.eval()
    ds = FlatPixels(pixels_path, n)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    D = model.encoder.feat_dim
    feats = np.zeros((n, D), dtype=np.float32)
    for imgs, idxs in dl:
        imgs = imgs.to(DEVICE, non_blocking=True).unsqueeze(1)  # [B, 1, H, W, 3]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f = model.encode_frames(imgs, training=False).squeeze(1)
        feats[idxs.numpy()] = f.float().cpu().numpy()
    return feats


def apply_well_early_sub(feats, rows, lo_min=10, lo_max=40, allowed_wells=None):
    """
    Strictly causal well-level early optical baseline subtraction: Delta_f_t = f_t - mean(f_well, LO10..LO40).
    When `allowed_wells` is provided, only rows belonging to `allowed_wells` are used to compute `well_ref`
    so inner_train / inner_val / test_dates NEVER share or mix well baseline statistics.
    """
    by_well = defaultdict(list)
    by_well_all = defaultdict(list)
    for idx, r in enumerate(rows):
        wk = f"{r['experiment']}/{r['well']}"
        if allowed_wells is not None and wk not in allowed_wells:
            continue
        fi = int(r["frame_index"])
        by_well_all[wk].append((fi, idx))
        if lo_min <= fi <= lo_max:
            by_well[wk].append(idx)
    well_ref = {}
    for wk, all_items in by_well_all.items():
        idxs = by_well.get(wk)
        if not idxs:
            all_items.sort()
            idxs = [x[1] for x in all_items[:20]]
        well_ref[wk] = feats[idxs].mean(axis=0, dtype=np.float64).astype(np.float32)
    out = np.zeros_like(feats)
    for idx, r in enumerate(rows):
        wk = f"{r['experiment']}/{r['well']}"
        if wk in well_ref:
            out[idx] = feats[idx] - well_ref[wk]
    return out, well_ref


class StreamingLNGRU(nn.Module):
    def __init__(self, feat_dim, hidden_dim=64, use_ln=True, dropout=0.3):
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.use_ln = use_ln
        self.ln = nn.LayerNorm(feat_dim) if use_ln else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(feat_dim + 1, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x, dt):
        # x: [B, L, D], dt: [B, L, 1]
        h_in = torch.cat([self.drop(self.ln(x)), dt], dim=-1)
        out, _ = self.gru(h_in)
        return self.fc(self.drop(out))


class WindowLNGRU(nn.Module):
    def __init__(self, feat_dim, hidden_dim=64, use_ln=True, dropout=0.3):
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.ln = nn.LayerNorm(feat_dim) if use_ln else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(feat_dim + 3, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x, meta):
        # x: [B, T, D], meta: [B, T, 3]
        h_in = torch.cat([self.drop(self.ln(x)), meta], dim=-1)
        out, _ = self.gru(h_in)
        return self.fc(self.drop(out[:, -1, :]))


def make_track_seqs(rows, dates_set=None, dt_mode="fixed"):
    """
    Build per-track feature index & interval sequences.
    dt_mode:
      - 'fixed': constant nominal 5-min step (300/3600 h) for t >= 1 (eliminates sub-second cadence shortcut!)
      - 'round5s': raw delta-t rounded to nearest 5 seconds (destroys sub-second cadence signature)
      - 'raw': unquantized raw delta-t in hours (kept strictly for timing-ablation diagnostics)
    """
    if dt_mode not in ("fixed", "round5s", "raw"):
        raise ValueError(f"Unsupported dt_mode: {dt_mode}")
    by_track = defaultdict(list)
    for idx, r in enumerate(rows):
        by_track[r["track_id"]].append((int(r["frame_index"]), float(r["relative_time_s"]), int(r["label"]), r["experiment"], idx))
    seqs = []
    for tid, items in sorted(by_track.items()):
        items.sort()
        exp = items[0][3]
        if dates_set is not None and exp.split("_", 1)[0] not in dates_set:
            continue
        idxs = [x[4] for x in items]
        ts = np.array([x[1] for x in items], dtype=np.float64)
        dt = np.zeros(len(ts), dtype=np.float32)
        if len(ts) > 1:
            if dt_mode == "fixed":
                dt[1:] = np.float32(300.0 / 3600.0)
            elif dt_mode == "round5s":
                dt[1:] = (np.round((ts[1:] - ts[:-1]) / 5.0) * 5.0 / 3600.0).astype(np.float32)
            else:
                dt[1:] = ((ts[1:] - ts[:-1]) / 3600.0).astype(np.float32)
        labels = np.array([x[2] for x in items], dtype=np.int64)
        fis = np.array([x[0] for x in items], dtype=np.int64)
        seqs.append((tid, exp, idxs, dt, labels, fis))
    return seqs


def fit_temperature(logits, labels):
    """Fit scalar temperature T minimizing NLL on validation logits."""
    lg = torch.tensor(logits, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(labels, dtype=torch.long, device=DEVICE)
    log_t = torch.zeros(1, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / torch.exp(log_t), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(log_t).item())


def eval_streaming_seqs(model, feats_t, seqs, filter_keys, temperature=1.0, zero_visual=False):
    model.eval()
    ys, ps, lgs, trks, exps, fis_out = [], [], [], [], [], []
    with torch.inference_mode():
        for tid, exp, idxs, dt, labels, fis in seqs:
            x = feats_t[idxs].unsqueeze(0).to(DEVICE)
            if zero_visual:
                x = torch.zeros_like(x)
            d = torch.from_numpy(dt).view(1, -1, 1).to(DEVICE)
            lg = model(x, d).squeeze(0).cpu().numpy()
            scaled = lg / temperature
            m = scaled.max(axis=1, keepdims=True)
            ex = np.exp(scaled - m)
            probs = ex[:, 1] / ex.sum(axis=1)
            for fi, lb, pr, l_row in zip(fis, labels, probs, lg):
                if (tid, int(fi)) in filter_keys:
                    ys.append(int(lb)); ps.append(float(pr)); lgs.append(l_row)
                    trks.append(tid); exps.append(exp); fis_out.append(int(fi))
    return grouped_metrics(ys, ps, trks), np.array(ys), np.array(ps), np.array(lgs), trks, exps, fis_out


def train_streaming_head(feats_tr_t, train_rows, train_dates, eval_dates, eval_keys, probe_keys,
                         use_ln=True, anti_lambda=0.5, epochs=25, seed=20261202,
                         selection_mode="val_dates", train_keys=None,
                         inner_train_track_ids=None, inner_val_track_ids=None, select_only=False,
                         dt_mode="fixed", restrict_train_to_window_keys=True, zero_visual=False):
    """
    Train Causal LayerNorm-StreamingGRU head.
      - dt_mode='fixed' (default): eliminates acquisition-cadence timing shortcut (Audit R3 §1).
      - restrict_train_to_window_keys=True (default): aligns streaming head CE targets 1:1 with
        backbone build_windows targets (Audit R5 §1).
    """
    set_seed(seed)
    D = feats_tr_t.shape[1]
    all_tr_seqs = make_track_seqs(train_rows, set(train_dates), dt_mode=dt_mode)
    outer_va_seqs = make_track_seqs(train_rows, set(eval_dates), dt_mode=dt_mode)
    pr_seqs = make_track_seqs(train_rows, {"210423"}, dt_mode=dt_mode)

    outer_va_tids = {s[0] for s in outer_va_seqs}
    fit_keys = None
    if selection_mode == "shared_internal_val":
        if train_keys is None or inner_train_track_ids is None or inner_val_track_ids is None:
            raise ValueError(
                "shared_internal_val requires train_keys, inner_train_track_ids, and inner_val_track_ids "
                "loaded directly from the backbone checkpoint to guarantee identical train/val splits."
            )
        inner_tr_set = set(inner_train_track_ids)
        inner_va_set = set(inner_val_track_ids)
        if not inner_tr_set.isdisjoint(inner_va_set):
            raise ValueError("Data leakage: inner_train_track_ids overlaps inner_val_track_ids!")
        if not inner_tr_set.isdisjoint(outer_va_tids) or not inner_va_set.isdisjoint(outer_va_tids):
            raise ValueError("Data leakage: internal split overlaps held-out eval_dates!")
        tr_seqs = [s for s in all_tr_seqs if s[0] in inner_tr_set]
        select_seqs = [s for s in all_tr_seqs if s[0] in inner_va_set]
        if not tr_seqs or not select_seqs:
            raise ValueError(f"Empty shared split: tr_seqs={len(tr_seqs)}, select_seqs={len(select_seqs)}")
        select_keys = {k for k in train_keys if k[0] in inner_va_set}
        if restrict_train_to_window_keys:
            fit_keys = {k for k in train_keys if k[0] in inner_tr_set}
            if not fit_keys:
                raise ValueError("Empty fit_keys when restricting streaming supervision to window targets")
    elif selection_mode == "last":
        tr_seqs = all_tr_seqs
        select_seqs, select_keys = None, None
        if restrict_train_to_window_keys and train_keys is not None:
            fit_keys = set(train_keys)
    elif selection_mode == "val_dates":
        tr_seqs = all_tr_seqs
        select_seqs, select_keys = outer_va_seqs, eval_keys
        if restrict_train_to_window_keys and train_keys is not None:
            fit_keys = set(train_keys)
    else:
        raise ValueError(f"Unknown selection_mode: {selection_mode}")

    model = StreamingLNGRU(D, hidden_dim=64, use_ln=use_ln, dropout=0.3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_f1, best_state = -1.0, None
    rng = random.Random(seed)
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_seqs)
        for s in range(0, len(tr_seqs), 16):
            batch = tr_seqs[s:s + 16]
            max_l = max(len(b[2]) for b in batch)
            B = len(batch)
            X = torch.zeros((B, max_l, D), dtype=torch.float32, device=DEVICE)
            DT = torch.zeros((B, max_l, 1), dtype=torch.float32, device=DEVICE)
            Y = torch.full((B, max_l), -100, dtype=torch.long, device=DEVICE)
            EM = torch.zeros((B, max_l), dtype=torch.bool, device=DEVICE)
            for bi, (tid, _, idxs, dt, labels, fis) in enumerate(batch):
                L = len(idxs)
                if not zero_visual:
                    X[bi, :L] = feats_tr_t[idxs].to(DEVICE)
                DT[bi, :L, 0] = torch.from_numpy(dt).to(DEVICE)
                valid = (labels == 0) | (labels == 1)
                if fit_keys is not None:
                    in_keys = np.array([(tid, int(fi)) in fit_keys for fi in fis], dtype=bool)
                    valid = valid & in_keys
                Y[bi, :L] = torch.from_numpy(np.where(valid, labels, -100)).to(DEVICE)
                EM[bi, :L] = torch.from_numpy((fis >= 15) & (fis <= 80)).to(DEVICE)
            if not (Y != -100).any():
                continue
            opt.zero_grad(set_to_none=True)
            lg = model(X, DT)
            loss_ce = F.cross_entropy(lg.reshape(-1, 2), Y.reshape(-1), ignore_index=-100, label_smoothing=0.05)
            if anti_lambda > 0 and EM.any() and not zero_visual:
                elg = lg[EM]
                elp = F.log_softmax(elg, dim=-1)
                loss_anti = -0.5 * (elp[:, 0] + elp[:, 1]).mean() - math.log(2.0)
                loss = loss_ce + anti_lambda * loss_anti
            else:
                loss = loss_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        # Model selection strictly on select_seqs (NEVER touches held-out fold in shared_internal_val/last modes!)
        if select_seqs is not None:
            m_sel, _, _, _, _, _, _ = eval_streaming_seqs(
                model, feats_tr_t, select_seqs, select_keys, zero_visual=zero_visual
            )
            f1 = m_sel["track_balanced"]["macro_f1"]
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # Fit temperature strictly on select_seqs (never on held-out test fold!)
    if select_seqs is not None:
        _, sy, _, sl, _, _, _ = eval_streaming_seqs(
            model, feats_tr_t, select_seqs, select_keys, zero_visual=zero_visual
        )
        T_cal = fit_temperature(sl, sy)
    else:
        T_cal = 1.0

    if select_only:
        if selection_mode != "shared_internal_val" or not math.isfinite(T_cal) or T_cal <= 0:
            raise ValueError("Internal validation and finite calibration are required")
        return best_state, T_cal, best_f1

    # One-shot evaluation on outer_va_seqs (held-out fold in LODO, or dev-val in non-LODO)
    mv, _, _, _, _, _, _ = eval_streaming_seqs(model, feats_tr_t, outer_va_seqs, eval_keys, zero_visual=zero_visual)
    mv_cal, _, _, _, _, _, _ = eval_streaming_seqs(model, feats_tr_t, outer_va_seqs, eval_keys, temperature=T_cal, zero_visual=zero_visual)
    mp, _, pp, _, _, _, _ = eval_streaming_seqs(model, feats_tr_t, pr_seqs, probe_keys, temperature=T_cal, zero_visual=zero_visual)
    return model, best_state, T_cal, mv, mv_cal, float((pp >= 0.5).mean()) * 100.0


def train_window4_head(feats_tr_t, tr_samples, va_samples, pr_samples, te_feats_t, te_samples,
                       use_ln=True, anti_lambda=0.5, epochs=18, batch_size=512, seed=20261202):
    set_seed(seed)
    D = feats_tr_t.shape[1]

    def pack(samples):
        idx_m = np.array([s["indices"] for s in samples], dtype=np.int64)
        ts_m = np.array([s["selected_times_s"] for s in samples], dtype=np.float32)
        now = np.array([s["time_s"] for s in samples], dtype=np.float32)
        dt = np.zeros_like(ts_m); dt[:, 1:] = (ts_m[:, 1:] - ts_m[:, :-1]) / 3600.0
        age = (now[:, None] - ts_m) / 3600.0
        meta = np.stack([dt, age, np.ones_like(ts_m)], axis=-1)
        y = np.array([s["label"] for s in samples], dtype=np.int64)
        trks = [s["track_id"] for s in samples]
        return idx_m, meta, y, trks

    tr_p, va_p, pr_p, te_p = pack(tr_samples), pack(va_samples), pack(pr_samples), pack(te_samples)
    tc = Counter(tr_p[3])
    w = np.array([1.0 / tc[t] for t in tr_p[3]], dtype=np.float64); w /= w.sum()

    model = WindowLNGRU(D, hidden_dim=64, use_ln=use_ln, dropout=0.3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def eval_p(f_t, p_tuple, samples_ref):
        model.eval()
        idx_m, meta_m, y_m, trk_m = p_tuple
        lgs = np.zeros((len(y_m), 2), dtype=np.float64)
        with torch.inference_mode():
            for s in range(0, len(y_m), 1024):
                e = min(len(y_m), s + 1024)
                xb = f_t[idx_m[s:e]].to(DEVICE)
                mb = torch.from_numpy(meta_m[s:e]).to(DEVICE)
                lgs[s:e] = model(xb, mb).cpu().numpy()
        # raw + causal EMA 0.25
        def to_p(mat):
            m = mat.max(axis=1, keepdims=True); ex = np.exp(mat - m)
            return ex[:, 1] / ex.sum(axis=1)
        p_raw = to_p(lgs)
        by_t = defaultdict(list)
        for i, s in enumerate(samples_ref):
            by_t[s["track_id"]].append((s["frame_index"], i))
        lgs_ema = np.zeros_like(lgs)
        for tid, items in by_t.items():
            items.sort(); prev = None
            for _, idx in items:
                prev = lgs[idx] if prev is None else (0.25 * lgs[idx] + 0.75 * prev)
                lgs_ema[idx] = prev
        p_ema = to_p(lgs_ema)
        return grouped_metrics(y_m, p_raw, trk_m), grouped_metrics(y_m, p_ema, trk_m), p_raw, p_ema

    best_f1, best_state = -1.0, None
    rng = np.random.default_rng(seed)
    steps = max(1, len(tr_p[2]) // batch_size)
    for ep in range(1, epochs + 1):
        model.train()
        chosen = rng.choice(len(tr_p[2]), size=steps * batch_size, replace=True, p=w)
        for st in range(steps):
            sel = chosen[st * batch_size:(st + 1) * batch_size]
            xb = feats_tr_t[tr_p[0][sel]].to(DEVICE)
            mb = torch.from_numpy(tr_p[1][sel]).to(DEVICE)
            yb = torch.from_numpy(tr_p[2][sel]).to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, mb), yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        mv, _, _, _ = eval_p(feats_tr_t, va_p, va_samples)
        if mv["track_balanced"]["macro_f1"] > best_f1:
            best_f1 = mv["track_balanced"]["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    mv_r, mv_e, _, _ = eval_p(feats_tr_t, va_p, va_samples)
    _, _, pp_r, pp_e = eval_p(feats_tr_t, pr_p, pr_samples)
    mt_r, mt_e, pt_r, pt_e = eval_p(te_feats_t, te_p, te_samples)
    ix_210423 = [i for i, s in enumerate(te_samples) if s["experiment"].startswith("210423")]
    return {
        "best_state": best_state,
        "val_f1_raw": round(mv_r["track_balanced"]["macro_f1"] * 100, 4),
        "val_f1_ema025": round(mv_e["track_balanced"]["macro_f1"] * 100, 4),
        "probe_raw": round(float((pp_r >= 0.5).mean()) * 100, 2),
        "probe_ema025": round(float((pp_e >= 0.5).mean()) * 100, 2),
        "test_f1_raw": round(mt_r["track_balanced"]["macro_f1"] * 100, 4),
        "test_f1_ema025": round(mt_e["track_balanced"]["macro_f1"] * 100, 4),
        "test_norm_ema025": round(mt_e["track_balanced"]["normal_specificity"] * 100, 4),
        "test_nod_ema025": round(mt_e["track_balanced"]["nodal_recall"] * 100, 4),
        "test_auc_ema025": round((mt_e["track_balanced"]["roc_auc"] or 0) * 100, 4),
        "test_210423_raw": round(float((pt_r[ix_210423] >= 0.5).mean()) * 100, 2),
        "test_210423_ema025": round(float((pt_e[ix_210423] >= 0.5).mean()) * 100, 2),
    }


def summarize_test(mt, ty, tp, exps, fis):
    ix_210423 = [i for i, e in enumerate(exps) if e.startswith("210423")]
    by_exp = defaultdict(list)
    for y, p, e in zip(ty, tp, exps):
        by_exp[e].append((y, p))
    by_stage_210423 = defaultdict(list)
    for i in ix_210423:
        fi = fis[i]
        st = "LO251-300" if fi <= 300 else ("LO301-350" if fi <= 350 else ("LO351-400" if fi <= 400 else "LO401-450"))
        by_stage_210423[st].append(tp[i] >= 0.5)
    return {
        "n": int(len(ty)),
        "macro_f1": round(mt["track_balanced"]["macro_f1"] * 100.0, 4),
        "normal_spec": round(mt["track_balanced"]["normal_specificity"] * 100.0, 4),
        "nodal_rec": round(mt["track_balanced"]["nodal_recall"] * 100.0, 4),
        "roc_auc": round((mt["track_balanced"]["roc_auc"] or 0.0) * 100.0, 4),
        "ap": round((mt["track_balanced"]["average_precision_step_pr_auc"] or 0.0) * 100.0, 4),
        "ece_10_bins": round(mt["track_balanced"]["ece_10_bins"] * 100.0, 4),
        "brier": round(mt["track_balanced"]["brier"], 5),
        "test_210423_A001_rec": round(float((tp[ix_210423] >= 0.5).mean()) * 100.0, 2),
        "test_210423_A001_hits": int((tp[ix_210423] >= 0.5).sum()),
        "test_210423_by_stage": {st: round(float(np.mean(v)) * 100.0, 2) for st, v in sorted(by_stage_210423.items())},
        "by_experiment_acc": {e: round(float(((np.array([x[1] for x in v]) >= 0.5) == np.array([x[0] for x in v])).mean()) * 100.0, 2) for e, v in sorted(by_exp.items())},
    }


def main():
    t0 = time.perf_counter()
    out_root = Path(Path(__file__).resolve().parents[2] / "runs/phase_e")
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((Path(__file__).resolve().parents[1] / "sampling.json").read_text())["config"]
    train_rows = json.loads(Path(Path(__file__).resolve().parents[2] / "data/shape/train_pixels/rows.json").read_text())
    test_rows = json.loads(Path(Path(__file__).resolve().parents[2] / "data/shape/test_pixels/rows.json").read_text())

    dev_samples, _ = build_windows(train_rows, cfg)
    tr_samples = [s for s in dev_samples if s["split"] == "train"]
    va_samples = [s for s in dev_samples if s["split"] == "validation"]
    pr_samples = [s for s in build_windows(train_rows, dict(cfg, validation_dates=["210423"]))[0] if s["split"] == "validation"]
    te_samples, _ = build_windows(test_rows, cfg, external_split="test")

    val_keys = {(s["track_id"], s["frame_index"]) for s in va_samples}
    probe_keys = {(s["track_id"], s["frame_index"]) for s in pr_samples}
    test_keys = {(s["track_id"], s["frame_index"]) for s in te_samples}
    te_seqs = make_track_seqs(test_rows, None)

    candidates = [
        ("v2_mobilenet_zscore", Path(__file__).resolve().parents[2] / "runs/phase_d/v2_mobilenet_zscore/best.pt"),
        ("v2_mobilenet_8f", Path(__file__).resolve().parents[2] / "runs/phase_d/v2_mobilenet_8f/best.pt"),
        ("v2_resnet18_zscore", Path(__file__).resolve().parents[2] / "runs/phase_d/v2_resnet18_zscore/best.pt"),
        ("v2_convnext_tiny_zscore", Path(__file__).resolve().parents[2] / "runs/phase_d/v2_convnext_tiny_zscore/best.pt"),
        ("v2_mobilenet_distilled", Path(__file__).resolve().parents[2] / "runs/phase_e/v2_mobilenet_distilled/best.pt"),
    ]

    final_report = {"backbones": {}, "end_to_end_lodo": {}}

    for name, ckpt_path in candidates:
        cp = Path(ckpt_path)
        if not cp.exists():
            print(f"SKIP missing {name}: {cp}", flush=True)
            continue
        print(f"\n==================== EVALUATING {name} ====================", flush=True)
        ckpt = torch.load(cp, map_location=DEVICE, weights_only=False)
        a = ckpt["args"]
        model = DecoupledEmbryoNetV2(arch=a["arch"], input_mode=a.get("input_mode", "zscore")).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # 1) Extract decoupled single-frame features
        tr_feats = extract_backbone_features(model, Path(__file__).resolve().parents[2] / "data/shape/train_pixels/pixels.npy", len(train_rows))
        te_feats = extract_backbone_features(model, Path(__file__).resolve().parents[2] / "data/shape/test_pixels/pixels.npy", len(test_rows))
        tr_delta, _ = apply_well_early_sub(tr_feats, train_rows)
        te_delta, _ = apply_well_early_sub(te_feats, test_rows)
        tr_delta_t = torch.from_numpy(tr_delta)
        te_delta_t = torch.from_numpy(te_delta)

        # Save distilled & convnext features for future M4/local audit if needed
        if name in ("v2_mobilenet_distilled", "v2_convnext_tiny_zscore"):
            fdir = out_root / f"feats_{name}"
            fdir.mkdir(parents=True, exist_ok=True)
            np.save(fdir / "test_feats_fp16.npy", te_feats.astype(np.float16))

        # 2) Train 3 seeds of well_early_sub + LayerNorm-StreamingGRU (anti=0.5)
        seed_runs = []
        all_test_logits = []
        best_head_val_f1 = -1.0
        best_head_bundle = None
        for sd in (20261202, 20261203, 20261204):
            h_model, h_state, T_cal, mv, mv_cal, pr_rec = train_streaming_head(
                tr_delta_t, train_rows, ["210519", "210529"], ["210531"], val_keys, probe_keys,
                use_ln=True, anti_lambda=0.5, epochs=25, seed=sd,
            )
            mt, ty, tp, tl, trks, exps, fis = eval_streaming_seqs(h_model, te_delta_t, te_seqs, test_keys, temperature=T_cal)
            t_sum = summarize_test(mt, ty, tp, exps, fis)
            all_test_logits.append(tl / T_cal)
            vf1 = mv["track_balanced"]["macro_f1"] * 100.0
            seed_runs.append({
                "seed": sd, "T_cal": round(T_cal, 4),
                "val_f1": round(vf1, 4),
                "val_norm": round(mv["track_balanced"]["normal_specificity"] * 100.0, 4),
                "val_nod": round(mv["track_balanced"]["nodal_recall"] * 100.0, 4),
                "val_auc": round((mv["track_balanced"]["roc_auc"] or 0.0) * 100.0, 4),
                "val_ece_raw": round(mv["track_balanced"]["ece_10_bins"] * 100.0, 4),
                "val_ece_cal": round(mv_cal["track_balanced"]["ece_10_bins"] * 100.0, 4),
                "probe_210423_dev": round(pr_rec, 2),
                "official_test": t_sum,
            })
            if vf1 > best_head_val_f1:
                best_head_val_f1 = vf1
                best_head_bundle = (h_state, T_cal, sd, ty, tp, trks, exps, fis)
            print(
                f"  [StreamLN seed={sd}] val_F1={vf1:.2f}% probe={pr_rec:.2f}% | "
                f"TEST F1={t_sum['macro_f1']:.2f}% (NORM={t_sum['normal_spec']:.2f}% NOD={t_sum['nodal_rec']:.2f}% AUC={t_sum['roc_auc']:.2f}%) "
                f"TEST_210423={t_sum['test_210423_A001_rec']:.1f}% ({t_sum['test_210423_A001_hits']}/1000) ECE={t_sum['ece_10_bins']:.2f}%",
                flush=True,
            )

        # 3-seed logit ensemble on official test
        ens_lg = np.mean(all_test_logits, axis=0)
        m = ens_lg.max(axis=1, keepdims=True); ex = np.exp(ens_lg - m)
        ens_p = ex[:, 1] / ex.sum(axis=1)
        mt_ens = grouped_metrics(ty, ens_p, trks)
        ens_sum = summarize_test(mt_ens, ty, ens_p, exps, fis)
        print(
            f"  [StreamLN 3-SEED ENS] TEST F1={ens_sum['macro_f1']:.2f}% (NORM={ens_sum['normal_spec']:.2f}% NOD={ens_sum['nodal_rec']:.2f}% "
            f"AUC={ens_sum['roc_auc']:.2f}%) TEST_210423={ens_sum['test_210423_A001_rec']:.1f}% ECE={ens_sum['ece_10_bins']:.2f}%",
            flush=True,
        )

        # Save best streaming head & official test predictions CSV
        h_dir = out_root / f"head_{name}"
        h_dir.mkdir(parents=True, exist_ok=True)
        h_state, T_cal, best_sd, ty, tp, trks, exps, fis = best_head_bundle
        torch.save({"arch": a["arch"], "feat_dim": model.encoder.feat_dim, "hidden_dim": 64, "use_ln": True,
                    "T_cal": T_cal, "seed": best_sd, "backbone_ckpt": str(cp), "state_dict": h_state}, h_dir / "stream_ln_gru_best.pt")
        with (h_dir / "official_test_predictions.csv").open("w", newline="") as f:
            w_csv = csv.writer(f)
            w_csv.writerow(["track_id", "experiment", "frame_index", "label", "prob_nodal", "pred"])
            for trk, exp, fi, y_i, p_i in zip(trks, exps, fis, ty, tp):
                w_csv.writerow([trk, exp, fi, int(y_i), f"{p_i:.6f}", int(p_i >= 0.5)])

        # 3) Also train fixed 4-frame well_early_sub + LN-GRU head (1 seed) for windowed K230 compatibility
        w4_res = train_window4_head(tr_delta_t, tr_samples, va_samples, pr_samples, te_delta_t, te_samples, use_ln=True, seed=20261202)
        torch.save({"arch": a["arch"], "feat_dim": model.encoder.feat_dim, "hidden_dim": 64, "use_ln": True,
                    "frames": 4, "backbone_ckpt": str(cp), "state_dict": w4_res.pop("best_state")}, h_dir / "window4_ln_gru_best.pt")
        print(f"  [Window4+EMA0.25] val={w4_res['val_f1_ema025']:.2f}% probe={w4_res['probe_ema025']:.2f}% | TEST F1={w4_res['test_f1_ema025']:.2f}% TEST_210423={w4_res['test_210423_ema025']:.1f}%", flush=True)

        final_report["backbones"][name] = {
            "arch": a["arch"],
            "stream_ln_gru_3seeds": seed_runs,
            "stream_ln_gru_mean": {
                "val_f1": round(float(np.mean([r["val_f1"] for r in seed_runs])), 4),
                "val_f1_std": round(float(np.std([r["val_f1"] for r in seed_runs])), 4),
                "probe_210423_dev": round(float(np.mean([r["probe_210423_dev"] for r in seed_runs])), 2),
                "test_macro_f1": round(float(np.mean([r["official_test"]["macro_f1"] for r in seed_runs])), 4),
                "test_macro_f1_std": round(float(np.std([r["official_test"]["macro_f1"] for r in seed_runs])), 4),
                "test_normal_spec": round(float(np.mean([r["official_test"]["normal_spec"] for r in seed_runs])), 4),
                "test_nodal_rec": round(float(np.mean([r["official_test"]["nodal_rec"] for r in seed_runs])), 4),
                "test_roc_auc": round(float(np.mean([r["official_test"]["roc_auc"] for r in seed_runs])), 4),
                "test_210423_A001_rec": round(float(np.mean([r["official_test"]["test_210423_A001_rec"] for r in seed_runs])), 2),
            },
            "stream_ln_gru_3seed_ensemble_test": ens_sum,
            "window4_ln_gru": w4_res,
        }

    # --- STRICTLY LEAK-FREE END-TO-END 3-FOLD LODO EVALUATION (MobileNetV2 V2) ---
    # Each fold loads the EXACT SAME inner_train_track_ids / inner_val_track_ids saved inside its
    # backbone checkpoint (zero backbone-to-head validation leakage!) and evaluates the held-out
    # test date ONCE at the end.
    for fold_name, tr_ds, ho_ds, ckpt_p in [
        ("fold_holdout_210519", ["210529", "210531"], ["210519"], Path(__file__).resolve().parents[2] / "runs/phase_e/lodo_holdout_210519/best.pt"),
        ("fold_holdout_210529", ["210519", "210531"], ["210529"], Path(__file__).resolve().parents[2] / "runs/phase_e/lodo_holdout_210529/best.pt"),
        ("fold_holdout_210531", ["210519", "210529"], ["210531"], Path(__file__).resolve().parents[2] / "runs/phase_e/lodo_holdout_210531/best.pt"),
    ]:
        cp = Path(ckpt_p)
        if not cp.exists():
            print(f"SKIP missing leak-free LODO backbone {fold_name}: {cp}", flush=True)
            continue
        print(f"\n=== STRICT LEAK-FREE END-TO-END LODO: {fold_name} (train={tr_ds} -> test={ho_ds}) ===", flush=True)
        ckpt = torch.load(cp, map_location=DEVICE, weights_only=False)
        split_meta = ckpt.get("split_tracks")
        if split_meta is None or split_meta.get("split_unit") != "well":
            raise RuntimeError(
                f"Checkpoint {cp} is missing well-level 'split_tracks' metadata (split_unit='well'). "
                "Retrain backbone with updated train_v2.py so backbone and streaming head share the exact "
                "same well-level split and zero wells are mixed across inner_train / inner_val / test_dates."
            )
        head_sel_mode = "last" if split_meta.get("selection_mode") == "last" else "shared_internal_val"
        inner_tr_wells = set(split_meta.get("inner_train_wells", []))
        inner_va_wells = set(split_meta.get("inner_val_wells", []))
        ho_wells = {f"{r['experiment']}/{r['well']}" for r in train_rows if r["experiment"].split("_", 1)[0] in set(ho_ds)}
        probe_wells = {f"{r['experiment']}/{r['well']}" for r in train_rows if r["experiment"].split("_", 1)[0] == "210423"}
        if not inner_tr_wells.isdisjoint(inner_va_wells):
            raise ValueError("Data leakage: inner_train_wells overlaps inner_val_wells!")
        if not inner_tr_wells.isdisjoint(ho_wells) or not inner_va_wells.isdisjoint(ho_wells):
            raise ValueError("Data leakage: internal wells overlap held-out test_dates wells!")

        model = DecoupledEmbryoNetV2(arch="mobilenet_v2", input_mode="zscore").to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        tr_feats = extract_backbone_features(model, Path(__file__).resolve().parents[2] / "data/shape/train_pixels/pixels.npy", len(train_rows))

        # Compute well early baselines STRICTLY separately per disjoint well split (zero cross-split mixing!)
        tr_delta = np.zeros_like(tr_feats)
        for split_well_set in (inner_tr_wells, inner_va_wells, ho_wells, probe_wells):
            if not split_well_set:
                continue
            part_delta, _ = apply_well_early_sub(tr_feats, train_rows, allowed_wells=split_well_set)
            mask = np.array([f"{r['experiment']}/{r['well']}" in split_well_set for r in train_rows], dtype=bool)
            tr_delta[mask] = part_delta[mask]
        tr_delta_t = torch.from_numpy(tr_delta)
        c_f = dict(cfg, train_dates=tr_ds, validation_dates=ho_ds)
        f_samples, _ = build_windows(train_rows, c_f)
        f_train_keys = {(s["track_id"], s["frame_index"]) for s in f_samples if s["split"] == "train"}
        f_holdout_keys = {(s["track_id"], s["frame_index"]) for s in f_samples if s["split"] == "validation"}
        _, _, T_cal, m_ho, m_ho_cal, pr_rec = train_streaming_head(
            tr_delta_t, train_rows, tr_ds, ho_ds, f_holdout_keys, probe_keys,
            use_ln=True, anti_lambda=0.5, epochs=25, seed=20261202,
            selection_mode=head_sel_mode, train_keys=f_train_keys,
            inner_train_track_ids=split_meta.get("inner_train_track_ids"),
            inner_val_track_ids=split_meta.get("inner_val_track_ids"),
        )
        final_report["end_to_end_lodo"][fold_name] = {
            "train_dates": tr_ds, "test_dates": ho_ds,
            "selection_mode": head_sel_mode,
            "n_shared_inner_train_tracks": len(split_meta.get("inner_train_track_ids", [])),
            "n_shared_inner_val_tracks": len(split_meta.get("inner_val_track_ids", [])),
            "T_cal_from_shared_inner_val": round(T_cal, 4),
            "test_macro_f1": round(m_ho_cal["track_balanced"]["macro_f1"] * 100.0, 4),
            "test_normal_spec": round(m_ho_cal["track_balanced"]["normal_specificity"] * 100.0, 4),
            "test_nodal_rec": round(m_ho_cal["track_balanced"]["nodal_recall"] * 100.0, 4),
            "test_roc_auc": round((m_ho_cal["track_balanced"]["roc_auc"] or 0.0) * 100.0, 4),
            "test_ece_cal": round(m_ho_cal["track_balanced"]["ece_10_bins"] * 100.0, 4),
            "probe_210423_dev": round(pr_rec, 2),
        }
        print("  ", final_report["end_to_end_lodo"][fold_name], flush=True)

    final_report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_root / "phase_e_master_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\nPHASE_E_EVAL_COMPLETE in {final_report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

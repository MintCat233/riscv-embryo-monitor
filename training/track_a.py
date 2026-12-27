"""Whole-well morphology splits and locked three-seed evaluations."""
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from embryo.sampling import build_windows
from embryo.metrics import grouped_metrics
import train_v2 as tv
import phase_e_eval_all as ph

DATES = ("210519", "210529", "210531")
SEEDS = (20261202, 20261203, 20261204)
CONFIG = json.loads(Path(__file__).with_name("sampling.json").read_text())["config"]


EXPECTED = json.loads(Path(__file__).with_name("expected.json").read_text())


def dates(fold):
    if fold == "official":
        # 210423 is excluded from fitting. Official evaluation reads a distinct cache.
        return list(DATES), ["210423"]
    if fold not in DATES:
        raise ValueError(f"Unknown holdout: {fold}")
    return [d for d in DATES if d != fold], [fold]


def well(r):
    return f"{r['experiment']}/{r['well']}"


def partition(pool, fold, rows):
    train, outer = dates(fold)
    samples = [s for s in pool if s["experiment"][:6] in train]
    truth = {r["track_id"]: well(r) for r in rows}
    tr, va, tw, vw = tv.split_wells_stratified(samples)
    held = {well(r) for r in rows if r["experiment"][:6] in outer}
    if (not tr or not va or tr & va or tw & vw or (tw | vw) & held
            or any(truth[t] not in tw for t in tr) or any(truth[t] not in vw for t in va)):
        raise ValueError(f"Invalid morphology split: {fold}")
    for ids in (tr, va):
        if {s["label"] for s in samples if s["track_id"] in ids} != {0, 1}:
            raise ValueError(f"Missing class in {fold}")
    return dict(train_dates=train, test_dates=outer, split_unit="well", selection_mode="internal_val",
                internal_val_frac=.2, inner_train_wells=sorted(tw), inner_val_wells=sorted(vw),
                inner_train_track_ids=sorted(tr), inner_val_track_ids=sorted(va))


def _check_nonzero_images(images: np.ndarray, folder: Path):
    """Exhaustively reject any all-zero frame across 0..N-1 with low peak RAM."""
    n = int(len(images))
    if n == 0:
        raise ValueError(f"Empty pixel array in {folder}")
    chunk = 256
    use_stride = images.ndim >= 3 and images.shape[1] >= 16 and images.shape[2] >= 16
    axes = tuple(range(1, images.ndim))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        block = images[s:e]
        if use_stride:
            fast_nz = np.any(block[:, ::16, ::16], axis=axes)
            for rel in np.flatnonzero(~fast_nz):
                if not bool(np.any(block[int(rel)])):
                    raise ValueError(f"All-zero pixel frame detected in {folder} at index {s + int(rel)}")
        else:
            nz = np.any(block, axis=axes)
            if not bool(np.all(nz)):
                bad = int(np.flatnonzero(~nz)[0])
                raise ValueError(f"All-zero pixel frame detected in {folder} at index {s + bad}")


def outer_targets_digest(samples) -> str:
    """Cryptographic digest of sorted (track_id, experiment, frame_index, label) outer evaluation targets."""
    ordered = sorted(
        (str(s["track_id"]), str(s["experiment"]), int(s["frame_index"]), int(s["label"]))
        for s in samples
    )
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_cache(root, split):
    folder = root / (split + "_pixels")
    rows = json.loads((folder / "rows.json").read_text())
    images = np.load(folder / "pixels.npy", mmap_mode="r", allow_pickle=False)
    if not rows or images.dtype != np.uint8 or images.shape != (len(rows), 224, 224, 3):
        raise ValueError(f"Unexpected image cache: {folder}")
    _check_nonzero_images(images, folder)
    seen, mapping = set(), {}
    for r in rows:
        tid = r["track_id"]
        key = (tid, int(r["frame_index"]))
        if key in seen or mapping.setdefault(tid, well(r)) != well(r):
            raise ValueError(f"Duplicate frame or mixed well: {key}")
        seen.add(key)
    return rows


def preflight(root, full):
    dev, test = read_cache(root, "train"), read_cache(root, "test")
    for key in (well, lambda r: r["track_id"]):
        if set(map(key, dev)) & set(map(key, test)):
            raise ValueError("Official test overlaps the development cache")
    common = build_windows(dev, CONFIG)[0]
    official = build_windows(test, CONFIG, external_split="test")[0]
    outer = {d:sum(s["experiment"].startswith(d) for s in common) for d in DATES}
    if dict(outer, official=len(official)) != EXPECTED["outer"]:
        raise ValueError(f"Unexpected date or test counts: {outer}, official={len(official)}")
    if len(common) != EXPECTED["morphology"]["4"]:
        raise ValueError(f"Expected 86027/17029 windows, got {len(common)}/{len(official)}")
    splits = {f: partition(common, f, dev) for f in (*DATES, "official")}
    outer_targets_sha256 = {
        d: outer_targets_digest([s for s in common if s["experiment"].startswith(d)])
        for d in DATES
    }
    outer_targets_sha256["official"] = outer_targets_digest(official)
    if full:
        extra = build_windows(dev, dict(CONFIG, frames=8, horizon_minutes=360))[0]
        if len(extra) != EXPECTED["morphology"]["8"]:
            raise ValueError(f"Unexpected eight-frame window count: {len(extra)}")
        splits["official_8f"] = partition(extra, "official", dev)
    return dict(splits=splits, n_dev=len(common), n_official=len(official),
                outer=outer, outer_targets_sha256=outer_targets_sha256)


def causal_delta(features, rows):
    """Use only well observations available by this frame. Freeze after LO40."""
    by_well = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        by_well[well(r)][int(r["frame_index"])].append(i)
    out = np.empty_like(features)
    for frames in by_well.values():
        total = np.zeros(features.shape[1], np.float64)
        n = 0
        for fi, ids in sorted(frames.items()):
            if 10 <= fi <= 40 or (fi > 40 and not n):
                total += features[ids].sum(0, dtype=np.float64)
                n += len(ids)
            out[ids] = features[ids] - total / n if n else 0.
    return torch.from_numpy(out)


@torch.inference_mode()
def encode(model, root, subset, rows, indices, device):
    pixels = np.load(root / (subset + "_pixels") / "pixels.npy", mmap_mode="r")
    out = np.empty((len(indices), model.encoder.feat_dim), dtype=np.float32)
    for i in range(0, len(indices), 128):
        batch = torch.from_numpy(pixels[indices[i:i+128]]).to(device)[:, None]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y = model.encode_frames(batch, training=False).squeeze(1)
        out[i:i+len(y)] = y.float().cpu().numpy()
    return causal_delta(out, rows)


@torch.inference_mode()
def four_frame(model, features, samples, temperature, device, dt_quant_s: float = 5.0):
    scores = []
    for start in range(0, len(samples), 256):
        chunk = samples[start:start+256]
        idx = np.asarray([s["indices"] for s in chunk])
        ts = np.asarray([s["selected_times_s"] for s in chunk], dtype=np.float64)
        diff = np.diff(ts, axis=1, prepend=ts[:, :1])
        if dt_quant_s > 0:
            diff = np.round(diff / dt_quant_s) * dt_quant_s
        dt = diff / 3600.
        logits = model(features[idx].to(device), torch.from_numpy(dt).float().to(device)[..., None])
        scores.extend(torch.softmax(logits[:, -1] / temperature, dim=1)[:, 1].cpu().tolist())
    return grouped_metrics([s["label"] for s in samples], scores, [s["track_id"] for s in samples]), scores


def _keys_digest(keys) -> str:
    ordered = sorted((str(t), int(fi)) for t, fi in keys)
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode("utf-8")).hexdigest()


def _run_head_mode(features_fit, fit_rows, train_dates, train_keys, meta, x_held, held_rows, held_keys,
                   device, dt_mode="fixed", zero_visual=False, seeds=SEEDS):
    heads = []
    for seed in seeds:
        state, temp, score = ph.train_streaming_head(
            features_fit, fit_rows, train_dates, [], set(), set(), seed=seed, select_only=True,
            selection_mode="shared_internal_val", train_keys=train_keys,
            inner_train_track_ids=meta["inner_train_track_ids"],
            inner_val_track_ids=meta["inner_val_track_ids"],
            dt_mode=dt_mode, restrict_train_to_window_keys=True, zero_visual=zero_visual)
        heads.append(dict(state=state, temperature=temp, score=float(score), seed=seed))
    winner = max(range(len(heads)), key=lambda i: heads[i]["score"])
    seqs = ph.make_track_seqs(held_rows, dt_mode=dt_mode)
    scaled, metrics, per_seed_probs = [], [], {}
    ref_tids = ref_exps = ref_frames = ref_y = selected = None
    for i, bundle in enumerate(heads):
        head = ph.StreamingLNGRU(x_held.shape[1], hidden_dim=64, use_ln=True).to(device)
        head.load_state_dict(bundle["state"])
        head.eval()
        m, y, prob, logits, tids, exps, frames = ph.eval_streaming_seqs(
            head, x_held, seqs, held_keys, temperature=bundle["temperature"], zero_visual=zero_visual)
        if len(y) != len(held_keys):
            raise ValueError(f"Missing streaming predictions for dt_mode={dt_mode}, zero_visual={zero_visual}")
        if ref_tids is None:
            ref_tids, ref_exps, ref_frames, ref_y = tids, exps, frames, y
        metrics.append(dict(seed=bundle["seed"], validation_f1=bundle["score"], test=m))
        per_seed_probs[bundle["seed"]] = prob
        scaled.append(logits / bundle["temperature"])
        if i == winner:
            selected = prob
    ensemble = torch.softmax(torch.from_numpy(np.mean(scaled, axis=0)), dim=1)[:, 1].numpy()
    return dict(
        heads=heads, winner=winner, metrics=metrics, per_seed_probs=per_seed_probs,
        selected=selected, ensemble=ensemble, ensemble_metrics=grouped_metrics(ref_y, ensemble, ref_tids),
        tids=ref_tids, exps=ref_exps, frames=ref_frames, y=ref_y,
    )


def evaluate(root, backbone, folder, fold, meta, device, run_timing_controls=True):
    ph.DEVICE = device
    ck = torch.load(backbone, map_location="cpu", weights_only=True)
    if ck.get("split_tracks") != meta:
        raise ValueError(f"Checkpoint split mismatch: {backbone}")
    cfg = ck["args"]
    model = tv.DecoupledEmbryoNetV2(cfg["arch"], cfg["input_mode"], pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    rows = read_cache(root, "train")
    train, outer = dates(fold)
    if (meta["train_dates"], meta["test_dates"]) != (train, outer):
        raise ValueError("Wrong morphology fold")
    wells = set(meta["inner_train_wells"] + meta["inner_val_wells"])
    index = [i for i, r in enumerate(rows) if well(r) in wells]
    fit = [rows[i] for i in index]
    features = encode(model, root, "train", fit, index, device)
    windows = build_windows(fit, dict(CONFIG, train_dates=train, validation_dates=outer,
                                      frames=cfg["frames"], horizon_minutes=cfg["horizon"]))[0]
    keys = {(s["track_id"], int(s["frame_index"])) for s in windows}
    inner_tr_set = set(meta["inner_train_track_ids"])
    inner_va_set = set(meta["inner_val_track_ids"])
    train_sup_keys = {k for k in keys if k[0] in inner_tr_set}
    val_sup_keys = {k for k in keys if k[0] in inner_va_set}

    subset = "test" if fold == "official" else "train"
    held_rows_all = read_cache(root, "test") if subset == "test" else rows
    held_idx = [i for i, r in enumerate(held_rows_all) if subset == "test" or r["experiment"].startswith(fold)]
    held = [held_rows_all[i] for i in held_idx]
    if not held or wells & set(map(well, held)):
        raise ValueError("Outer evaluation well overlap or empty fold")
    x = encode(model, root, subset, held, held_idx, device)
    samples = build_windows(held, CONFIG, external_split="test")[0]
    held_keys = {(s["track_id"], int(s["frame_index"])) for s in samples}

    # Primary leak-free streaming head: fixed nominal dt (zero acquisition-cadence shortcut) + window-matched targets
    primary = _run_head_mode(
        features, fit, train, keys, meta, x, held, held_keys,
        device, dt_mode="fixed", zero_visual=False, seeds=SEEDS,
    )
    winner = primary["winner"]
    heads = primary["heads"]
    torch.save(dict(
        heads=heads, selected=winner, split_tracks=meta, feat_dim=features.shape[1],
        baseline="causal_well_lo10_40_v1", dt_mode="fixed", restrict_train_to_window_keys=True,
        train_supervised_key_count=len(train_sup_keys),
        train_supervised_keys_sha256=_keys_digest(train_sup_keys),
        val_supervised_key_count=len(val_sup_keys),
        val_supervised_keys_sha256=_keys_digest(val_sup_keys),
    ), folder / "heads.pt")

    # Four-frame evaluation using winner head
    win_head = ph.StreamingLNGRU(x.shape[1], hidden_dim=64, use_ln=True).to(device)
    win_head.load_state_dict(heads[winner]["state"])
    win_head.eval()
    four, four_scores = four_frame(win_head, x, samples, heads[winner]["temperature"], device, dt_quant_s=5.0)

    # Audit R3 §1 timing controls under exact same splits & seeds (image+raw_dt and dt_only_raw)
    timing_controls = {}
    if run_timing_controls:
        for ctrl_name, ctrl_dt, ctrl_zero in (
            ("image_raw_dt", "raw", False),
            ("dt_only_raw", "raw", True),
        ):
            ctrl = _run_head_mode(
                features, fit, train, keys, meta, x, held, held_keys,
                device, dt_mode=ctrl_dt, zero_visual=ctrl_zero, seeds=SEEDS,
            )
            timing_controls[ctrl_name] = dict(
                dt_mode=ctrl_dt,
                zero_visual=ctrl_zero,
                selected_seed=ctrl["heads"][ctrl["winner"]]["seed"],
                streaming=ctrl["metrics"][ctrl["winner"]]["test"],
                ensemble=ctrl["ensemble_metrics"],
            )

    del features, windows

    # Map four_frame scores by (track_id, frame_index) so every primary prediction is independently recomputable from CSV!
    four_by_key = {(s["track_id"], int(s["frame_index"])): float(sc) for s, sc in zip(samples, four_scores)}
    seed_cols = [f"seed_{sd}_p" for sd in SEEDS]
    with (folder / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "experiment", "frame_index", "label", *seed_cols, "selected_p", "ensemble_p", "four_frame_p"])
        for i in range(len(primary["y"])):
            tid = primary["tids"][i]
            fi = int(primary["frames"][i])
            row = [
                tid, primary["exps"][i], fi, int(primary["y"][i]),
                *[float(primary["per_seed_probs"][sd][i]) for sd in SEEDS],
                float(primary["selected"][i]),
                float(primary["ensemble"][i]),
                four_by_key[(tid, fi)],
            ]
            writer.writerow(row)

    result = dict(
        fold=fold,
        windows=len(primary["y"]),
        dt_mode="fixed",
        restrict_train_to_window_keys=True,
        train_supervised_key_count=len(train_sup_keys),
        train_supervised_keys_sha256=_keys_digest(train_sup_keys),
        val_supervised_key_count=len(val_sup_keys),
        val_supervised_keys_sha256=_keys_digest(val_sup_keys),
        selected_seed=heads[winner]["seed"],
        runs=primary["metrics"],
        streaming=primary["metrics"][winner]["test"],
        ensemble=primary["ensemble_metrics"],
        four_frame=four,
        timing_controls=timing_controls,
    )
    (folder / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))

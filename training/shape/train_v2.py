import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import (
    mobilenet_v2, MobileNet_V2_Weights,
    resnet18, ResNet18_Weights,
    convnext_tiny, ConvNeXt_Tiny_Weights,
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
from embryo.metrics import grouped_metrics
from embryo.sampling import build_windows


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sample_well_key(s: dict) -> str:
    """Canonical well key `experiment/well` shared with apply_well_early_sub."""
    parts = [p for p in str(s["track_id"]).strip("/").split("/") if p]
    if len(parts) >= 2:
        well = parts[-2]
    else:
        well = str(s.get("well", s["track_id"]))
    return f"{s['experiment']}/{well}"


def split_wells_stratified(samples, val_frac: float = 0.2, seed: int = 20261202):
    """
    Stratified WELL-level split strictly within training dates (zero holdout leakage AND zero
    well-level early-baseline mixing between inner_train and inner_val!).
    Every well `experiment/well` (and all tracks inside it) belongs exclusively to inner_train OR inner_val.
    """
    wells_by_exp = defaultdict(set)
    tracks_by_well = defaultdict(set)
    for s in samples:
        wk = _sample_well_key(s)
        wells_by_exp[s["experiment"]].add(wk)
        tracks_by_well[wk].add(s["track_id"])

    rng = random.Random(seed)
    tr_wells, va_wells = set(), set()
    for exp in sorted(wells_by_exp.keys()):
        wks = sorted(wells_by_exp[exp])
        rng.shuffle(wks)
        if len(wks) <= 1 or val_frac <= 0.0:
            tr_wells.update(wks)
            continue
        n_val = max(1, int(round(val_frac * len(wks))))
        n_val = min(n_val, len(wks) - 1)
        va_wells.update(wks[:n_val])
        tr_wells.update(wks[n_val:])

    assert tr_wells.isdisjoint(va_wells), "Well-level train/val overlap!"
    tr_tids = {tid for wk in tr_wells for tid in tracks_by_well[wk]}
    va_tids = {tid for wk in va_wells for tid in tracks_by_well[wk]}
    assert tr_tids.isdisjoint(va_tids), "Track-level train/val overlap!"
    return tr_tids, va_tids, tr_wells, va_wells


def build_early_lo_samples(rows, dates, frames=4, allowed_track_ids=None):
    """Build early UNKNOWN windows (LO15..LO80) for anti-shortcut max-entropy regularization and leakage auditing."""
    by_track = defaultdict(list)
    for idx, r in enumerate(rows):
        by_track[r["track_id"]].append((int(r["frame_index"]), idx))
    samples = []
    for tid, items in sorted(by_track.items()):
        if allowed_track_ids is not None and tid not in allowed_track_ids:
            continue
        items.sort()
        r0 = rows[items[0][1]]
        exp = r0["experiment"]
        date = exp.split("_", 1)[0]
        if date not in dates:
            continue
        is_nodal = 1 if "Nodal" in exp else (0 if "Normal" in exp else -1)
        if is_nodal < 0:
            continue
        for pos in range(frames - 1, len(items)):
            fi, ridx = items[pos]
            if 15 <= fi <= 80 and fi % 5 == 0:
                # pick frames spaced backward up to pos
                step = max(1, min(3, pos // max(1, frames - 1)))
                sel_pos = [max(0, pos - step * (frames - 1 - k)) for k in range(frames)]
                sel = [items[p][1] for p in sel_pos]
                ts = [float(rows[j]["relative_time_s"]) for j in sel]
                samples.append({
                    "target_index": ridx,
                    "track_id": tid,
                    "experiment": exp,
                    "frame_index": fi,
                    "time_s": ts[-1],
                    "label": is_nodal,
                    "split": "early",
                    "indices": sel,
                    "selected_times_s": ts,
                })
    return samples


def _safe_loader_kwargs(frames: int, batch_size: int, max_workers: int = 8) -> dict:
    """Bound DataLoader workers and prefetching so 8-frame batches never exhaust /dev/shm."""
    shm_bytes = None
    try:
        st = os.statvfs("/dev/shm")
        shm_bytes = st.f_bavail * st.f_frsize
    except Exception:
        pass
    workers = max_workers
    if frames >= 8:
        workers = min(workers, 4)
    if shm_bytes is not None:
        # Rough upper bound per queued batch: batch_size * frames * 224 * 224 * 3 bytes
        est_batch_bytes = max(1, batch_size * frames * 224 * 224 * 3)
        budget = max(est_batch_bytes, int(shm_bytes * 0.45))
        max_by_shm = max(1, int(budget // (est_batch_bytes * 2)))
        workers = min(workers, max_by_shm)
    kwargs = {"num_workers": workers, "pin_memory": True}
    if workers > 0 and (frames >= 8 or (shm_bytes is not None and shm_bytes <= 4 * 1024**3)):
        kwargs["prefetch_factor"] = 1
    return kwargs


class WindowDataset(Dataset):
    def __init__(self, pixels_path, samples, dt_quant_s: float = 5.0):
        self.pixels_path = str(pixels_path)
        self.pixels = None
        self.samples = samples
        self.dt_quant_s = float(dt_quant_s)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        if self.pixels is None:
            self.pixels = np.load(self.pixels_path, mmap_mode="r")
        s = self.samples[i]
        imgs = np.array(self.pixels[s["indices"]], copy=True)  # [T, H, W, 3]
        ts = s["selected_times_s"]
        now = s["time_s"]
        T = len(ts)
        meta = np.zeros((T, 3), dtype=np.float32)
        q = self.dt_quant_s
        for ti in range(T):
            raw_dt = 0.0 if ti == 0 else (ts[ti] - ts[ti - 1])
            raw_age = now - ts[ti]
            if q > 0:
                raw_dt = round(raw_dt / q) * q
                raw_age = round(raw_age / q) * q
            meta[ti, 0] = raw_dt / 3600.0
            meta[ti, 1] = raw_age / 3600.0
            meta[ti, 2] = 1.0
        return imgs, meta, np.int64(s["label"]), np.int64(s["frame_index"]), i


class RobustPreprocessor(nn.Module):
    def __init__(self, input_mode: str = "zscore"):
        super().__init__()
        self.input_mode = input_mode
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", kx)
        self.register_buffer("sobel_y", ky)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W] in [0, 1]
        B, T, C, H, W = x.shape
        device = x.device
        out = x.clone()

        # 1) Sequence-consistent D4 dihedral
        k_rot = torch.randint(0, 4, (B,), device=device)
        do_flip = torch.rand(B, device=device) < 0.5
        for k in (1, 2, 3):
            m = k_rot == k
            if m.any():
                out[m] = torch.rot90(out[m], k=k, dims=(-2, -1))
        if do_flip.any():
            out[do_flip] = torch.flip(out[do_flip], dims=(-1,))

        # 2) Sequence-consistent random scale/crop jitter (0.88..1.0) to break bbox-size/vignetting shortcuts
        do_crop = torch.rand(B, device=device) < 0.5
        if do_crop.any():
            idx_c = torch.nonzero(do_crop, as_tuple=False).squeeze(1)
            scale = float(random.uniform(0.88, 0.98))
            ch = int(round(H * scale))
            cw = int(round(W * scale))
            top = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
            sub = out[idx_c, :, :, top:top + ch, left:left + cw].reshape(-1, C, ch, cw)
            sub = F.interpolate(sub, size=(H, W), mode="bilinear", align_corners=False)
            out[idx_c] = sub.view(-1, T, C, H, W)

        # 3) Strong nonlinear gamma + contrast + brightness + synthetic linear shading gradient
        gamma = torch.exp(torch.empty(B, 1, 1, 1, 1, device=device).uniform_(-0.7, 0.7))
        contrast = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.55, 1.55)
        bright = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(-0.22, 0.22)
        out = out.clamp(1e-4, 1.0).pow(gamma)
        mean_sp = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean_sp) * contrast + mean_sp + bright

        # Synthetic directional illumination gradient (breaks oblique-lighting well-row shortcuts!)
        do_shade = torch.rand(B, device=device) < 0.5
        if do_shade.any():
            n_s = int(do_shade.sum())
            yy = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, 1, H, 1)
            xx = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, 1, W)
            gx = torch.empty(n_s, 1, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
            gy = torch.empty(n_s, 1, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
            out[do_shade] = out[do_shade] + gx * xx + gy * yy
        out = out.clamp(0.0, 1.0)

        # 4) Random mild blur (focus shift simulation) & Gaussian noise
        do_blur = torch.rand(B, device=device) < 0.35
        if do_blur.any():
            bx = out[do_blur].reshape(-1, C, H, W)
            bx_blur = F.avg_pool2d(bx, kernel_size=3, stride=1, padding=1)
            alpha = torch.rand(bx.shape[0], 1, 1, 1, device=device) * 0.8
            out[do_blur] = (bx * (1.0 - alpha) + bx_blur * alpha).view(-1, T, C, H, W)

        do_noise = torch.rand(B, device=device) < 0.5
        if do_noise.any():
            sigma = torch.empty(int(do_noise.sum()), 1, 1, 1, 1, device=device).uniform_(0.005, 0.04)
            out[do_noise] = (out[do_noise] + torch.randn_like(out[do_noise]) * sigma).clamp(0.0, 1.0)

        return out

    def forward(self, imgs_uint8: torch.Tensor, training: bool) -> torch.Tensor:
        B, T, H, W, C = imgs_uint8.shape
        x = imgs_uint8.permute(0, 1, 4, 2, 3).float() / 255.0
        if training:
            x = self._augment(x)
        x = x.reshape(B * T, C, H, W)
        if self.input_mode == "zscore":
            mu = x.mean(dim=(2, 3), keepdim=True)
            sd = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            return (x - mu) / sd
        elif self.input_mode == "edge":
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            mu = gray.mean(dim=(2, 3), keepdim=True)
            sd = gray.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            g = (gray - mu) / sd
            gx = F.conv2d(g, self.sobel_x, padding=1)
            gy = F.conv2d(g, self.sobel_y, padding=1)
            gx = gx / gx.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            gy = gy / gy.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            return torch.cat([g, gx, gy], dim=1)
        elif self.input_mode == "zscore_highpass":
            # ch0: per-crop z-score gray, ch1: local high-pass (subtracts 15x15 local background!), ch2: grad magnitude
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            g = (gray - gray.mean(dim=(2, 3), keepdim=True)) / gray.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            bg = F.avg_pool2d(gray, kernel_size=15, stride=1, padding=7)
            hp = gray - bg
            hp = hp / hp.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            gx = F.conv2d(g, self.sobel_x, padding=1)
            gy = F.conv2d(g, self.sobel_y, padding=1)
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
            gmag = (gmag - gmag.mean(dim=(2, 3), keepdim=True)) / gmag.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            return torch.cat([g, hp, gmag], dim=1)
        else:
            raise ValueError(f"Unknown input_mode: {self.input_mode}")


class BackboneEncoder(nn.Module):
    """Single-frame decoupled encoder (100% compatible with 5KB/frame split caching on K230!)."""
    def __init__(self, arch: str, pretrained=True):
        super().__init__()
        self.arch = arch
        if arch == "mobilenet_v2":
            m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
            self.net = m.features
            self.feat_dim = 1280
        elif arch == "resnet18":
            m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            self.net = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
            self.feat_dim = 512
        elif arch == "convnext_tiny":
            m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            self.net = m.features
            self.norm = nn.LayerNorm(768)
            self.feat_dim = 768
        else:
            raise ValueError(f"Unknown arch: {arch}")

    def forward(self, x):
        f = self.net(x).mean(dim=(2, 3))
        if self.arch == "convnext_tiny":
            f = self.norm(f)
        return f


class DecoupledEmbryoNetV2(nn.Module):
    def __init__(self, arch="mobilenet_v2", input_mode="zscore", hidden_dim=64, dropout=0.3, pretrained=True):
        super().__init__()
        self.arch = arch
        self.input_mode = input_mode
        self.pre = RobustPreprocessor(input_mode)
        self.encoder = BackboneEncoder(arch, pretrained=pretrained)
        self.feat_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(self.encoder.feat_dim + 3, hidden_dim, batch_first=True, bidirectional=False)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 2)

    def encode_frames(self, imgs_uint8, training=False):
        B, T, H, W, C = imgs_uint8.shape
        x = self.pre(imgs_uint8, training=training)
        return self.encoder(x).view(B, T, -1)

    def forward_head(self, feats, meta):
        f_in = self.feat_drop(feats)
        out, _ = self.gru(torch.cat([f_in, meta], dim=-1))
        return self.head(self.head_drop(out[:, -1, :]))

    def forward(self, imgs_uint8, meta):
        feats = self.encode_frames(imgs_uint8, training=self.training)
        return self.forward_head(feats, meta)


@torch.inference_mode()
def evaluate(model, pixels_path, samples, device="cuda", batch_size=128):
    model.eval()
    frames = len(samples[0]["indices"]) if samples else 4
    eff_bs = min(batch_size, 64) if frames >= 8 else batch_size
    ds = WindowDataset(pixels_path, samples)
    dl_kw = _safe_loader_kwargs(frames, eff_bs, max_workers=8)
    dl = DataLoader(ds, batch_size=eff_bs, shuffle=False, **dl_kw)
    probs = np.zeros(len(samples), dtype=np.float64)
    for imgs, meta, _, _, idxs in dl:
        imgs = imgs.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type=="cuda"):
            logits = model(imgs, meta)
        probs[idxs.numpy()] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    labels = [s["label"] for s in samples]
    tracks = [s["track_id"] for s in samples]
    return grouped_metrics(labels, probs, tracks), probs


CACHE = Path(os.environ.get("MEDAKA_A_CACHE", Path(__file__).resolve().parents[2] / "data/shape"))
MANIFEST = Path(os.environ.get("MEDAKA_A_CONFIG", Path(__file__).resolve().parents[1] / "sampling.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mobilenet_v2")
    p.add_argument("--input-mode", default="zscore")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--horizon", type=int, default=120)
    p.add_argument("--anti-shortcut-lambda", type=float, default=0.3)
    p.add_argument("--early-downweight", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-cnn", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--train-dates", nargs="+", default=["210519", "210529"])
    p.add_argument(
        "--test-dates",
        nargs="+",
        default=["210531"],
        help="Strictly held-out test fold date(s). NEVER evaluated during training epochs; evaluated ONCE after training & model selection are frozen.",
    )
    p.add_argument(
        "--selection-mode",
        choices=["internal_val", "last"],
        default="internal_val",
        help="Checkpoint selection policy strictly within --train-dates: 'internal_val' (stratified embryo split carved from --train-dates) or 'last' (final epoch on 100%% of --train-dates, zero per-epoch eval).",
    )
    p.add_argument(
        "--internal-val-frac",
        type=float,
        default=0.2,
        help="Embryo-level validation fraction carved strictly from --train-dates when selection_mode='internal_val'.",
    )
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu","cuda"], default=None)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--defer-test", action="store_true", help="Leave outer evaluation to the locked streaming head")
    args = p.parse_args()

    selection_mode = args.selection_mode
    if set(args.train_dates) & set(args.test_dates):
        raise ValueError(f"Data leakage: train_dates={args.train_dates} overlaps test_dates={args.test_dates}")

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")))

    cfg = json.loads(MANIFEST.read_text())["config"]
    cfg["train_dates"] = args.train_dates
    cfg["validation_dates"] = args.test_dates
    cfg["frames"] = args.frames
    cfg["horizon_minutes"] = args.horizon
    if args.frames > cfg.get("max_compare_frames", 16):
        cfg["max_compare_frames"] = args.frames

    train_rows = json.loads((CACHE / "train_pixels/rows.json").read_text())
    dev_samples, _ = build_windows(train_rows, cfg)
    all_train_samples = [s for s in dev_samples if s["split"] == "train"]
    test_fold_samples = [s for s in dev_samples if s["split"] == "validation"]

    cfg_probe = dict(cfg, train_dates=args.train_dates, validation_dates=["210423"])
    probe_all = [] if args.defer_test else build_windows(train_rows, cfg_probe)[0]
    probe_samples = [s for s in probe_all if s["split"] == "validation"]

    if selection_mode == "internal_val":
        # Strictly leak-free WELL-level split from train_dates ONLY:
        # zero test_dates leakage AND zero well early-baseline mixing between inner_train and inner_val!
        inner_tr_tids, inner_va_tids, inner_tr_wells, inner_va_wells = split_wells_stratified(
            all_train_samples, val_frac=args.internal_val_frac, seed=args.seed
        )
        train_samples = [s for s in all_train_samples if s["track_id"] in inner_tr_tids]
        select_val_samples = [s for s in all_train_samples if s["track_id"] in inner_va_tids]
        early_train_samples = build_early_lo_samples(train_rows, set(args.train_dates), frames=args.frames, allowed_track_ids=inner_tr_tids)
        early_select_samples = build_early_lo_samples(train_rows, set(args.train_dates), frames=args.frames, allowed_track_ids=inner_va_tids)
    else:
        # Fixed-schedule training on 100% of train_dates; zero per-epoch validation or early stopping; evaluate test_dates ONCE at end.
        inner_tr_tids = {s["track_id"] for s in all_train_samples}
        inner_va_tids = set()
        inner_tr_wells = {_sample_well_key(s) for s in all_train_samples}
        inner_va_wells = set()
        train_samples = all_train_samples
        select_val_samples = []
        early_train_samples = build_early_lo_samples(train_rows, set(args.train_dates), frames=args.frames)
        early_select_samples = []

    early_test_fold_samples = build_early_lo_samples(train_rows, set(args.test_dates), frames=args.frames)
    split_tracks_meta = {
        "split_unit": "well",
        "train_dates": list(args.train_dates),
        "test_dates": list(args.test_dates),
        "selection_mode": selection_mode,
        "internal_val_frac": args.internal_val_frac if selection_mode == "internal_val" else 0.0,
        "inner_train_wells": sorted(inner_tr_wells),
        "inner_val_wells": sorted(inner_va_wells),
        "inner_train_track_ids": sorted(inner_tr_tids),
        "inner_val_track_ids": sorted(inner_va_tids),
    }

    track_counts = Counter(s["track_id"] for s in train_samples)
    weights = torch.tensor([1.0 / track_counts[s["track_id"]] for s in train_samples], dtype=torch.double)

    model = DecoupledEmbryoNetV2(arch=args.arch, input_mode=args.input_mode).to(device)
    cnn_params = list(model.encoder.parameters())
    head_params = [param for n, param in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [{"params": cnn_params, "lr": args.lr_cnn}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train_ds = WindowDataset(CACHE / "train_pixels/pixels.npy", train_samples)
    early_train_ds = WindowDataset(CACHE / "train_pixels/pixels.npy", early_train_samples)

    print(
        f"=== V2 START arch={args.arch} input={args.input_mode} frames={args.frames} hor={args.horizon}m "
        f"anti_lam={args.anti_shortcut_lambda} seed={args.seed} sel_mode={selection_mode} "
        f"train={len(train_samples)} ({len(inner_tr_tids)} trks) inner_val={len(select_val_samples)} ({len(inner_va_tids)} trks) "
        f"test_fold={len(test_fold_samples)} probe={len(probe_samples)} early_tr={len(early_train_samples)} ===",
        flush=True,
    )

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    t_total = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        gen = torch.Generator().manual_seed(args.seed + epoch * 997)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_samples), replacement=True, generator=gen)
        train_dl = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
            **_safe_loader_kwargs(args.frames, args.batch_size, max_workers=8),
        )

        early_iter = None
        if args.anti_shortcut_lambda > 0 and len(early_train_samples) > 0:
            early_bs = max(16, args.batch_size // 4)
            early_dl = DataLoader(
                early_train_ds, batch_size=early_bs, shuffle=True, drop_last=True,
                **_safe_loader_kwargs(args.frames, early_bs, max_workers=4),
            )
            early_iter = iter(early_dl)

        model.train()
        ce_sum, anti_sum, steps = 0.0, 0.0, 0
        for imgs, meta, y, fi, _ in train_dl:
            imgs = imgs.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            fi = fi.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type=="cuda"):
                logits = model(imgs, meta)
                per_loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing, reduction="none")
                if args.early_downweight:
                    w_stage = torch.where(fi <= 280, torch.full_like(per_loss, 0.5), torch.ones_like(per_loss))
                    loss_ce = (per_loss * w_stage).mean()
                else:
                    loss_ce = per_loss.mean()

                loss_anti = torch.tensor(0.0, device=device)
                if early_iter is not None:
                    try:
                        e_imgs, e_meta, _, _, _ = next(early_iter)
                    except StopIteration:
                        early_iter = iter(early_dl)
                        e_imgs, e_meta, _, _, _ = next(early_iter)
                    e_imgs = e_imgs.to(device, non_blocking=True)
                    e_meta = e_meta.to(device, non_blocking=True)
                    e_logits = model(e_imgs, e_meta)
                    # Force max-entropy [0.5, 0.5] on LO15..LO80 undifferentiated frames!
                    e_logp = F.log_softmax(e_logits, dim=-1)
                    loss_anti = -0.5 * (e_logp[:, 0] + e_logp[:, 1]).mean() - float(np.log(2.0))

                loss = loss_ce + args.anti_shortcut_lambda * loss_anti

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ce_sum += float(loss_ce.item())
            anti_sum += float(loss_anti.item())
            steps += 1
        scheduler.step()
        ep_s = time.perf_counter() - t_ep

        if selection_mode == "last":
            # Fixed-schedule training without per-epoch validation: never peek at test_dates inside the loop.
            rec = {
                "epoch": epoch,
                "ce_loss": round(ce_sum / max(1, steps), 5),
                "anti_loss": round(anti_sum / max(1, steps), 5),
                "epoch_s": round(ep_s, 1),
            }
            history.append(rec)
            print(
                f"Ep {epoch:02d}/{args.epochs:02d} ({ep_s:4.1f}s) ce={rec['ce_loss']:.4f} anti={rec['anti_loss']:.4f} [selection_mode=last]",
                flush=True,
            )
            if epoch == args.epochs:
                best_epoch = epoch
                torch.save({
                    "args": vars(args),
                    "selection_mode": selection_mode,
                    "split_tracks": split_tracks_meta,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                }, out_dir / "best.pt")
        else:
            # Evaluate strictly on inner_val carved from --train-dates ONLY. NEVER evaluate --test-dates inside the loop!
            m_val, _ = evaluate(model, CACHE / "train_pixels/pixels.npy", select_val_samples, device=device)
            m_early, _ = evaluate(model, CACHE / "train_pixels/pixels.npy", early_select_samples, device=device)

            val_f1 = m_val["track_balanced"]["macro_f1"] * 100.0
            val_norm = m_val["track_balanced"]["normal_specificity"] * 100.0
            val_nod = m_val["track_balanced"]["nodal_recall"] * 100.0
            val_auc = (m_val["track_balanced"]["roc_auc"] or 0.0) * 100.0
            early_auc = (m_early["track_balanced"]["roc_auc"] or 0.0) * 100.0

            rec = {
                "epoch": epoch,
                "ce_loss": round(ce_sum / max(1, steps), 5),
                "anti_loss": round(anti_sum / max(1, steps), 5),
                "inner_val_macro_f1": round(val_f1, 4),
                "inner_val_normal_spec": round(val_norm, 4),
                "inner_val_nodal_rec": round(val_nod, 4),
                "inner_val_roc_auc": round(val_auc, 4),
                "early_LO15_80_auc": round(early_auc, 2),
                "epoch_s": round(ep_s, 1),
            }
            print(
                f"Ep {epoch:02d} ({ep_s:4.1f}s) ce={rec['ce_loss']:.4f} anti={rec['anti_loss']:.4f} | "
                f"inner_val_F1={val_f1:6.2f}% (NORM={val_norm:6.2f}% NOD={val_nod:6.2f}% AUC={val_auc:6.2f}%) | "
                f"early_AUC={early_auc:5.1f}%",
                flush=True,
            )
            history.append(rec)

            # Selection strictly by inner_val_macro_f1 (carved from train_dates ONLY: zero test_dates leakage!)
            if val_f1 > best_score:
                best_score = val_f1
                best_epoch = epoch
                no_improve = 0
                torch.save({
                    "args": vars(args),
                    "selection_mode": selection_mode,
                    "split_tracks": split_tracks_meta,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                }, out_dir / "best.pt")
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (best={best_epoch}, inner_val_F1={best_score:.4f}%)", flush=True)
                    break

    summary = {
        "args": vars(args),
        "selection_mode": selection_mode,
        "dt_quant_s": 5.0,
        "train_supervised_key_count": len({(s["track_id"], int(s["frame_index"])) for s in train_samples}),
        "val_supervised_key_count": len({(s["track_id"], int(s["frame_index"])) for s in select_val_samples}),
        "split_tracks": split_tracks_meta,
        "best_epoch": best_epoch,
        "best_inner_val": history[best_epoch - 1],
        "history": history,
        "total_s": round(time.perf_counter() - t_total, 1),
    }

    # One-shot evaluation on strictly held-out --test-dates (touched ONCE after training & selection are frozen!)
    if test_fold_samples and not args.defer_test:
        ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        m_ho, _ = evaluate(model, CACHE / "train_pixels/pixels.npy", test_fold_samples, device=device)
        m_ho_early, _ = evaluate(model, CACHE / "train_pixels/pixels.npy", early_test_fold_samples, device=device)
        _, p_probe = evaluate(model, CACHE / "train_pixels/pixels.npy", probe_samples, device=device)
        summary["test_fold_eval"] = {
            "test_dates": list(args.test_dates),
            "n": len(test_fold_samples),
            "macro_f1": round(m_ho["track_balanced"]["macro_f1"] * 100.0, 4),
            "normal_spec": round(m_ho["track_balanced"]["normal_specificity"] * 100.0, 4),
            "nodal_rec": round(m_ho["track_balanced"]["nodal_recall"] * 100.0, 4),
            "roc_auc": round((m_ho["track_balanced"]["roc_auc"] or 0.0) * 100.0, 4),
            "early_LO15_80_auc": round((m_ho_early["track_balanced"]["roc_auc"] or 0.0) * 100.0, 2),
            "probe_210423_dev_rec": round(float((p_probe >= 0.5).mean()) * 100.0, 4),
        }
        print("=== ONE-SHOT TEST FOLD EVAL ===", json.dumps(summary["test_fold_eval"], indent=2), flush=True)
    if args.eval_test:
        ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        test_rows = json.loads((CACHE / "test_pixels/rows.json").read_text())
        test_samples, _ = build_windows(test_rows, cfg, external_split="test")
        m_test, p_test = evaluate(model, CACHE / "test_pixels/pixels.npy", test_samples)
        ix_210423 = [i for i, s in enumerate(test_samples) if s["experiment"].startswith("210423")]
        by_exp = defaultdict(list)
        for i, s in enumerate(test_samples):
            by_exp[s["experiment"]].append((s["label"], p_test[i]))
        summary["official_test"] = {
            "n": len(test_samples),
            "macro_f1": round(m_test["track_balanced"]["macro_f1"] * 100.0, 4),
            "normal_spec": round(m_test["track_balanced"]["normal_specificity"] * 100.0, 4),
            "nodal_rec": round(m_test["track_balanced"]["nodal_recall"] * 100.0, 4),
            "roc_auc": round((m_test["track_balanced"]["roc_auc"] or 0.0) * 100.0, 4),
            "test_210423_A001_rec": round(float((p_test[ix_210423] >= 0.5).mean()) * 100.0, 4),
            "test_210423_A001_hits": int((p_test[ix_210423] >= 0.5).sum()),
            "by_experiment_acc": {e: round(float(((np.array([x[1] for x in v]) >= 0.5) == np.array([x[0] for x in v])).mean()) * 100.0, 2) for e, v in sorted(by_exp.items())},
        }
        print("=== OFFICIAL TEST ===", json.dumps(summary["official_test"], indent=2), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'summary.json'} in {summary['total_s']}s", flush=True)


if __name__ == "__main__":
    main()

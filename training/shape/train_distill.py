import os
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from embryo.metrics import grouped_metrics
from embryo.sampling import build_windows
from train_v2 import (
    DecoupledEmbryoNetV2, WindowDataset, _safe_loader_kwargs, build_early_lo_samples, evaluate, set_seed
)


CACHE = Path(os.environ.get("MEDAKA_A_CACHE", Path(__file__).resolve().parents[2] / "data/shape"))
MANIFEST = Path(os.environ.get("MEDAKA_A_CONFIG", Path(__file__).resolve().parents[1] / "sampling.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-ckpt", required=True)
    p.add_argument("--shared-fold", action="store_true")
    p.add_argument("--student-arch", default="mobilenet_v2")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-cnn", type=float, default=1.5e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--anti-lambda", type=float, default=0.3)
    p.add_argument("--kd-alpha", type=float, default=0.5)
    p.add_argument("--feat-beta", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--out", required=True)
    p.add_argument("--device", choices=["cpu","cuda"], default=None)
    args = p.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or "cuda")

    cfg = json.loads(MANIFEST.read_text())["config"]
    train_rows = json.loads((CACHE / "train_pixels/rows.json").read_text())
    t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=True)
    meta = t_ckpt.get("split_tracks") if args.shared_fold else None
    if args.shared_fold:
        if (not meta or meta["split_unit"] != "well" or meta["selection_mode"] != "internal_val"
                or t_ckpt["args"]["arch"] != "convnext_tiny" or t_ckpt["args"]["input_mode"] != "zscore"):
            raise ValueError("Expected the matching whole-well ConvNeXt teacher")
        cfg.update(train_dates=meta["train_dates"], validation_dates=meta["test_dates"])
    dev_samples, _ = build_windows(train_rows, cfg)
    pool = [s for s in dev_samples if s["split"] == "train"]
    if meta:
        from train_v2 import split_wells_stratified
        split = split_wells_stratified(pool, meta["internal_val_frac"], t_ckpt["args"]["seed"])
        fields = ("inner_train_track_ids", "inner_val_track_ids", "inner_train_wells", "inner_val_wells")
        if any(sorted(v) != meta[k] for k, v in zip(fields, split)):
            raise ValueError("Student and teacher partition mismatch")
        tr, va = split[:2]
        train_samples = [s for s in pool if s["track_id"] in tr]
        val_samples = [s for s in pool if s["track_id"] in va]
        early_train_samples = build_early_lo_samples(train_rows, set(cfg["train_dates"]), 4, tr)
        early_val_samples = build_early_lo_samples(train_rows, set(cfg["train_dates"]), 4, va)
    else:
        train_samples = pool
        val_samples = [s for s in dev_samples if s["split"] == "validation"]
        early_train_samples = build_early_lo_samples(train_rows, set(cfg["train_dates"]), 4)
        early_val_samples = build_early_lo_samples(train_rows, set(cfg["validation_dates"]), 4)
    probe_samples = [] if meta else [s for s in build_windows(train_rows, dict(cfg, validation_dates=["210423"]))[0]
                                     if s["split"] == "validation"]
    teacher = DecoupledEmbryoNetV2(arch=t_ckpt["args"]["arch"], input_mode=t_ckpt["args"]["input_mode"], pretrained=False).to(device)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    # Student + feature projector (1280 -> 768) for cosine distillation
    student = DecoupledEmbryoNetV2(arch=args.student_arch, input_mode="zscore").to(device)
    feat_proj = nn.Linear(student.encoder.feat_dim, teacher.encoder.feat_dim).to(device)

    cnn_params = list(student.encoder.parameters())
    head_params = [param for n, param in student.named_parameters() if not n.startswith("encoder.")] + list(feat_proj.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": cnn_params, "lr": args.lr_cnn}, {"params": head_params, "lr": args.lr_head}],
        weight_decay=1e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    track_counts = Counter(s["track_id"] for s in train_samples)
    weights = torch.tensor([1.0 / track_counts[s["track_id"]] for s in train_samples], dtype=torch.double)
    train_ds = WindowDataset(CACHE / "train_pixels/pixels.npy", train_samples)
    early_train_ds = WindowDataset(CACHE / "train_pixels/pixels.npy", early_train_samples)

    print(f"=== DISTILL START teacher={t_ckpt['args']['arch']} -> student={args.student_arch} epochs={args.epochs} ===", flush=True)
    best_f1, best_ep, no_improve = -1.0, 0, 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        gen = torch.Generator().manual_seed(args.seed + epoch * 997)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_samples), replacement=True, generator=gen)
        train_dl = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
            **_safe_loader_kwargs(4, args.batch_size, max_workers=8),
        )
        early_bs = max(16, args.batch_size // 4)
        early_dl = DataLoader(
            early_train_ds, batch_size=early_bs, shuffle=True, drop_last=True,
            **_safe_loader_kwargs(4, early_bs, max_workers=4),
        )
        early_iter = iter(early_dl)

        student.train(); feat_proj.train()
        ce_s, kd_s, ft_s, steps = 0.0, 0.0, 0.0, 0
        for imgs, batch_meta, y, _, _ in train_dl:
            imgs = imgs.to(device, non_blocking=True)
            batch_meta = batch_meta.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type=="cuda"):
                # Shared augmented normalized tensor for both student and teacher!
                x_aug = student.pre(imgs, training=True)
                B, T = imgs.shape[0], imgs.shape[1]
                s_feats = student.encoder(x_aug).view(B, T, -1)
                s_logits = student.forward_head(s_feats, batch_meta)
                with torch.no_grad():
                    t_feats = teacher.encoder(x_aug).view(B, T, -1)
                    t_logits = teacher.forward_head(t_feats, batch_meta)

                loss_ce = F.cross_entropy(s_logits, y, label_smoothing=0.05)
                T_kd = args.temp
                loss_kd = F.kl_div(
                    F.log_softmax(s_logits / T_kd, dim=-1),
                    F.softmax(t_logits / T_kd, dim=-1),
                    reduction="batchmean",
                ) * (T_kd * T_kd)
                s_proj = F.normalize(feat_proj(s_feats), dim=-1)
                t_norm = F.normalize(t_feats, dim=-1)
                loss_feat = (1.0 - (s_proj * t_norm).sum(dim=-1)).mean()

                try:
                    e_imgs, e_meta, _, _, _ = next(early_iter)
                except StopIteration:
                    early_iter = iter(early_dl)
                    e_imgs, e_meta, _, _, _ = next(early_iter)
                e_imgs = e_imgs.to(device, non_blocking=True)
                e_meta = e_meta.to(device, non_blocking=True)
                e_logits = student(e_imgs, e_meta)
                e_lp = F.log_softmax(e_logits, dim=-1)
                loss_anti = -0.5 * (e_lp[:, 0] + e_lp[:, 1]).mean() - float(np.log(2.0))

                loss = (1.0 - args.kd_alpha) * loss_ce + args.kd_alpha * loss_kd + args.feat_beta * loss_feat + args.anti_lambda * loss_anti

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(feat_proj.parameters()), 5.0)
            optimizer.step()
            ce_s += float(loss_ce.item()); kd_s += float(loss_kd.item()); ft_s += float(loss_feat.item()); steps += 1
        scheduler.step()

        m_val, _ = evaluate(student, CACHE / "train_pixels/pixels.npy", val_samples, device=device)
        p_probe = evaluate(student, CACHE / "train_pixels/pixels.npy", probe_samples, device=device)[1] if probe_samples else []
        m_early, _ = evaluate(student, CACHE / "train_pixels/pixels.npy", early_val_samples, device=device)

        val_f1 = m_val["track_balanced"]["macro_f1"] * 100.0
        val_norm = m_val["track_balanced"]["normal_specificity"] * 100.0
        val_nod = m_val["track_balanced"]["nodal_recall"] * 100.0
        val_auc = (m_val["track_balanced"]["roc_auc"] or 0.0) * 100.0
        probe_rec = float((p_probe >= 0.5).mean()) * 100.0 if probe_samples else None
        early_auc = (m_early["track_balanced"]["roc_auc"] or 0.0) * 100.0
        by_well = defaultdict(list)
        for s, pr in zip(probe_samples, p_probe):
            by_well[s["track_id"].split("/")[-2]].append(pr >= 0.5)
        well_str = " ".join(f"{w}={np.mean(v)*100:.1f}%" for w, v in sorted(by_well.items()))
        ep_s = time.perf_counter() - t_ep

        rec = {
            "epoch": epoch,
            "ce_loss": round(ce_s / steps, 5), "kd_loss": round(kd_s / steps, 5), "feat_loss": round(ft_s / steps, 5),
            "val_macro_f1": round(val_f1, 4), "val_normal_spec": round(val_norm, 4),
            "val_nodal_rec": round(val_nod, 4), "val_roc_auc": round(val_auc, 4),
            "probe_210423_dev_rec": round(probe_rec, 4) if probe_samples else None,
            "probe_by_well": {w: round(float(np.mean(v)) * 100.0, 2) for w, v in sorted(by_well.items())},
            "early_LO15_80_auc": round(early_auc, 2), "epoch_s": round(ep_s, 1),
        }
        history.append(rec)
        print(
            f"Ep {epoch:02d} ({ep_s:4.1f}s) ce={rec['ce_loss']:.4f} kd={rec['kd_loss']:.4f} ft={rec['feat_loss']:.4f} | "
            f"val_F1={val_f1:6.2f}% (NORM={val_norm:6.2f}% NOD={val_nod:6.2f}% AUC={val_auc:6.2f}%) | "
            f"early_AUC={early_auc:5.1f}%",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1, best_ep, no_improve = val_f1, epoch, 0
            torch.save({
                "args": {"arch": args.student_arch, "input_mode": "zscore", "frames": 4, "horizon": 120, "distilled_from": t_ckpt["args"]["arch"]},
                "epoch": epoch, "split_tracks": meta, "state_dict": student.state_dict()
            }, out_dir / "best.pt")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping student at epoch {epoch} (best={best_ep}, val_F1={best_f1:.4f}%)", flush=True)
                break

    summary = {
        "args": vars(args),
        "dt_quant_s": 5.0,
        "train_supervised_key_count": len({(s["track_id"], int(s["frame_index"])) for s in train_samples}),
        "val_supervised_key_count": len({(s["track_id"], int(s["frame_index"])) for s in val_samples}),
        "split_tracks": meta,
        "best_epoch": best_ep,
        "best_val": history[best_ep - 1],
        "history": history,
        "total_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"DISTILL DONE in {summary['total_s']}s (best ep={best_ep}, val_F1={best_f1:.4f}%)", flush=True)


if __name__ == "__main__":
    main()

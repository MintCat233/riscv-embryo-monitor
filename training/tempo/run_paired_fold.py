"""One full-budget development fold. No export, deployment or automatic winner."""
import argparse
import json
from pathlib import Path

import numpy as np

from config import ALL_TEMPS, get_ablation_presets, temp_to_tag
from dataset import MedakaMultimodalCache
from train_fold import run_single_fold, select_device, fold_membership
from paired_study import selection_tracks


def check_cache(cache):
    """Validate six-minute paired-study timing and image row ownership before GPU work."""
    owners = set()
    metadata = {}
    for r in cache.records:
        key = (r.npy_key, r.row_idx)
        if key in owners or not 0 <= r.row_idx < len(cache.arrays[r.npy_key]):
            raise ValueError(f"Repeated or invalid image row: {key}")
        owners.add(key)
        labels = (r.temp_c, r.dataset_name, r.npy_key)
        if metadata.setdefault(r.embryo_id, labels) != labels:
            raise ValueError(f"Mixed embryo source: {r.embryo_id}")
    for tr in cache.tracks:
        intervals = np.diff(tr.hpf)
        if len(intervals) < 10 or not np.allclose(intervals, .1, atol=2e-4, rtol=0):
            raise ValueError(f"Expected six-minute observations: {tr.embryo_id}")
    for npy_key, arr in sorted(cache.arrays.items()):
        if isinstance(arr, np.ndarray) and arr.ndim >= 2:
            n = int(len(arr))
            if n == 0:
                raise ValueError(f"Empty pixel array: {npy_key}")
            chunk = 256
            use_stride = arr.ndim >= 3 and arr.shape[1] >= 16 and arr.shape[2] >= 16
            axes = tuple(range(1, arr.ndim))
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                block = arr[s:e]
                if use_stride:
                    fast_nz = np.any(block[:, ::16, ::16], axis=axes)
                    for rel in np.flatnonzero(~fast_nz):
                        if not bool(np.any(block[int(rel)])):
                            raise ValueError(f"All-zero frame detected in {npy_key} at row {s + int(rel)}")
                else:
                    nz = np.any(block, axis=axes)
                    if not bool(np.all(nz)):
                        bad = int(np.flatnonzero(~nz)[0])
                        raise ValueError(f"All-zero frame detected in {npy_key} at row {s + bad}")


def plan(root, temperature, distilled):
    names = (["teacher_convnext_tiny", "student_mobilenet_distilled"] if distilled
             else ["ours_nonlinear_temp"])
    jobs = []
    for name in names:
        cfg = get_ablation_presets()[name]
        cfg.paired_study = True
        folder = root / name / f"holdout_{temp_to_tag(temperature)}C"
        jobs.append((cfg, folder, jobs[0][1] if len(jobs) else None))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--test-temp", type=float, default=26., choices=ALL_TEMPS)
    p.add_argument("--distilled", action="store_true", help="Run matching teacher and student")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="Print planned jobs without reading data")
    p.add_argument("--check-only", action="store_true", help="Validate the cache split without training")
    args = p.parse_args()
    jobs = plan(args.out_dir, args.test_temp, args.distilled)
    for cfg, folder, teacher in jobs:
        print(json.dumps(dict(preset=cfg.exp_name, fold=str(folder), teacher=str(teacher) if teacher else None,
                              cnn_epochs=cfg.cnn_epochs, head_epochs=cfg.head_epochs,
                              seeds=cfg.head_seeds, paired_study=cfg.paired_study)))
    if args.dry_run:
        return
    cache = MedakaMultimodalCache(args.cache_dir)
    check_cache(cache)
    for cfg, folder, teacher in jobs:
        parts = cache.split_loto(args.test_temp, cfg.val_frac, cfg.seed)
        members = fold_membership(parts, args.test_temp)
        selection_tracks(parts, args.test_temp, members)
        print("Embryos", {k:len(v) for k, v in members.items()}, flush=True)
        if not args.check_only:
            run_single_fold(cache, args.test_temp, cfg, folder, select_device(args.device),
                            teacher_fold_dir=teacher)
    if not args.check_only:
        print(jobs[-1][1] / "PAIRED_REPORT.md")


if __name__ == "__main__":
    main()

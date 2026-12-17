#!/usr/bin/env python3
"""
Cache loader, embryo trajectory index, stage-uniform frame sampler,
and anti-step-counting tempo-warped sequence sampler for KonDATA 10.48606/100.

Supports the unified PRO 6000 cache format:
  - pixels_{temp_tag}.npy   (e.g. pixels_18_0.npy ... pixels_36_0.npy, [N_t, 224, 224, 3] uint8)
  - all_meta.csv            (temp_c, date, dataset_name, embryo_id, well_xy, lo, hpf,
                             row_idx, pix_mean, pix_std, orig_w, orig_h [, npy_file])
"""
import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import temp_to_tag


@dataclass
class FrameRecord:
    global_idx: int
    temp_c: float
    date: str
    dataset_name: str
    embryo_id: str          # globally unique: "{dataset_name}/{local_id}"
    well_xy: str
    lo: int
    hpf: float
    t_elapsed_h: float
    npy_key: str
    row_idx: int


@dataclass
class EmbryoTrack:
    embryo_id: str
    temp_c: float
    date: str
    dataset_name: str
    well_xy: str
    hpf_init: float
    lo: np.ndarray              # [L] int64
    hpf: np.ndarray             # [L] float64
    t_elapsed_h: np.ndarray     # [L] float64
    global_indices: np.ndarray  # [L] int64
    npy_key: str
    row_indices: np.ndarray     # [L] int64

    @property
    def length(self) -> int:
        return int(len(self.hpf))


class MedakaMultimodalCache:
    """
    Memory-mapped (or RAM-preloaded) multi-temperature Medaka image cache.
    Shared OS page-cache via mmap allows --workers 2 on PRO 6000 with zero duplicate RAM.
    """

    def __init__(self, cache_dir: Path, preload_ram: bool = False):
        self.cache_dir = Path(cache_dir)
        meta_csv = self.cache_dir / "all_meta.csv"
        if not meta_csv.exists():
            raise FileNotFoundError(f"Missing all_meta.csv in {self.cache_dir}")

        self.arrays: Dict[str, np.ndarray] = {}
        self.records: List[FrameRecord] = []
        self.tracks: List[EmbryoTrack] = []
        self.tracks_by_temp: Dict[float, List[EmbryoTrack]] = defaultdict(list)

        raw_rows = []
        with meta_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                raw_rows.append(r)

        if not raw_rows:
            raise ValueError(f"all_meta.csv is empty in {self.cache_dir}")

        # Determine initial hpf per dataset_name so t_elapsed_h starts cleanly at 0.0
        min_hpf_by_ds: Dict[str, float] = {}
        for r in raw_rows:
            ds = r["dataset_name"].strip()
            h = float(r["hpf"])
            if ds not in min_hpf_by_ds or h < min_hpf_by_ds[ds]:
                min_hpf_by_ds[ds] = h

        # Load/mmap all referenced pixel arrays
        def resolve_npy_key(row: dict) -> str:
            nf = (row.get("npy_file") or "").strip()
            if nf:
                return nf
            t_val = float(row["temp_c"])
            t_int = int(round(t_val))
            candidates = [
                f"pixels_{temp_to_tag(t_val)}.npy",
                f"pixels_{t_int}.npy",
                f"pixels_{t_int}C.npy",
                f"pixels_{t_val:.1f}C.npy",
                f"pixels_{temp_to_tag(t_val)}C.npy",
            ]
            for cand in candidates:
                if (self.cache_dir / cand).exists():
                    return cand
            raise FileNotFoundError(f"Cannot resolve pixel npy for temp={t_val} in {self.cache_dir} (tried {candidates})")

        by_embryo = defaultdict(list)
        for gidx, r in enumerate(raw_rows):
            temp_c = round(float(r["temp_c"]), 2)
            date_s = str(r["date"]).strip()
            ds = str(r["dataset_name"]).strip()
            raw_eid = str(r["embryo_id"]).strip()
            eid = raw_eid if "/" in raw_eid else f"{ds}/{raw_eid}"
            well = str(r.get("well_xy", "XY00")).strip()
            lo = int(float(r["lo"]))
            hpf = float(r["hpf"])
            hpf_init = min_hpf_by_ds[ds]
            t_elapsed = max(0.0, hpf - hpf_init)
            row_idx = int(r["row_idx"])
            npy_key = resolve_npy_key(r)

            if npy_key not in self.arrays:
                npy_path = self.cache_dir / npy_key
                mmap_mode = None if preload_ram else "r"
                arr = np.load(npy_path, mmap_mode=mmap_mode)
                if arr.ndim != 4 or arr.shape[1:] != (224, 224, 3):
                    raise ValueError(f"Unexpected shape {arr.shape} in {npy_path}, expected [N, 224, 224, 3]")
                self.arrays[npy_key] = arr

            rec = FrameRecord(
                global_idx=gidx,
                temp_c=temp_c,
                date=date_s,
                dataset_name=ds,
                embryo_id=eid,
                well_xy=well,
                lo=lo,
                hpf=hpf,
                t_elapsed_h=t_elapsed,
                npy_key=npy_key,
                row_idx=row_idx,
            )
            self.records.append(rec)
            by_embryo[eid].append(rec)

        for eid in sorted(by_embryo.keys()):
            seq = sorted(by_embryo[eid], key=lambda x: (x.lo, x.hpf))
            hpf_arr = np.array([x.hpf for x in seq], dtype=np.float64)
            te_arr = np.array([x.t_elapsed_h for x in seq], dtype=np.float64)
            lo_arr = np.array([x.lo for x in seq], dtype=np.int64)
            g_arr = np.array([x.global_idx for x in seq], dtype=np.int64)
            r_arr = np.array([x.row_idx for x in seq], dtype=np.int64)
            tr = EmbryoTrack(
                embryo_id=eid,
                temp_c=seq[0].temp_c,
                date=seq[0].date,
                dataset_name=seq[0].dataset_name,
                well_xy=seq[0].well_xy,
                hpf_init=float(min_hpf_by_ds[seq[0].dataset_name]),
                lo=lo_arr,
                hpf=hpf_arr,
                t_elapsed_h=te_arr,
                global_indices=g_arr,
                npy_key=seq[0].npy_key,
                row_indices=r_arr,
            )
            self.tracks.append(tr)
            self.tracks_by_temp[tr.temp_c].append(tr)

        self.available_temps: List[float] = sorted(self.tracks_by_temp.keys())

    @property
    def num_frames(self) -> int:
        return len(self.records)

    @property
    def num_embryos(self) -> int:
        return len(self.tracks)

    def fetch_frames_by_global_indices(self, global_indices: Sequence[int]) -> np.ndarray:
        """Fetch [B, 224, 224, 3] uint8 batch cleanly across multiple per-temperature npy files."""
        n = len(global_indices)
        out = np.empty((n, 224, 224, 3), dtype=np.uint8)
        grouped: Dict[str, Tuple[List[int], List[int]]] = defaultdict(lambda: ([], []))
        for pos, gidx in enumerate(global_indices):
            rec = self.records[int(gidx)]
            grouped[rec.npy_key][0].append(pos)
            grouped[rec.npy_key][1].append(rec.row_idx)
        for npy_key, (positions, r_idxs) in grouped.items():
            out[positions] = self.arrays[npy_key][r_idxs]
        return out

    def fetch_track_frames(self, track: EmbryoTrack, frame_positions: Optional[np.ndarray] = None) -> np.ndarray:
        """Fetch [L, 224, 224, 3] uint8 frames for one embryo track."""
        arr = self.arrays[track.npy_key]
        if frame_positions is None:
            return np.asarray(arr[track.row_indices])
        return np.asarray(arr[track.row_indices[frame_positions]])

    def split_loto(
        self,
        test_temp: float,
        val_frac: float = 0.20,
        seed: int = 20261203,
    ) -> Tuple[List[EmbryoTrack], List[EmbryoTrack], List[EmbryoTrack]]:
        """
        Strictly leak-free Leave-One-Temperature-Out split with FOV-level (`dataset_name/well_xy`) isolation:
          - test_tracks: ALL embryos at test_temp
          - train_tracks / val_tracks: whole-FOV (`dataset_name/well_xy`) split within each remaining
            temperature so zero microscope fields of view are shared between train and val (selection/audit).
        """
        test_tracks: List[EmbryoTrack] = []
        train_tracks: List[EmbryoTrack] = []
        val_tracks: List[EmbryoTrack] = []

        found_test = False
        for t in self.available_temps:
            t_tracks = sorted(self.tracks_by_temp[t], key=lambda tr: tr.embryo_id)
            if abs(t - test_temp) < 1e-4:
                test_tracks.extend(t_tracks)
                found_test = True
            else:
                by_fov: Dict[str, List[EmbryoTrack]] = defaultdict(list)
                for tr in t_tracks:
                    fov_key = f"{tr.dataset_name}/{tr.well_xy}"
                    by_fov[fov_key].append(tr)
                fov_keys = sorted(by_fov.keys())
                if len(fov_keys) < 3:
                    raise ValueError(
                        f"Need at least 3 distinct well_xy FOVs at {t} C for leak-free "
                        f"train/selection/audit split, got {len(fov_keys)}"
                    )
                rng = random.Random(seed + int(round(t * 100)))
                rng.shuffle(fov_keys)
                n_val_fov = max(2, int(round(val_frac * len(fov_keys))))
                n_val_fov = min(n_val_fov, len(fov_keys) - 1)
                val_fovs = set(fov_keys[:n_val_fov])
                for fk in sorted(fov_keys):
                    if fk in val_fovs:
                        val_tracks.extend(by_fov[fk])
                    else:
                        train_tracks.extend(by_fov[fk])

        if not found_test or not test_tracks:
            raise ValueError(f"Requested test_temp={test_temp} not found in available_temps={self.available_temps}")
        return train_tracks, val_tracks, test_tracks


class StageUniformFrameSampler:
    """
    Samples balanced training batches across BOTH temperatures and uniform
    equivalent developmental stage bins s = hpf_init + r(T) * t_elapsed_h.
    Prevents high-temp late-stage dominance or low-temp early-stage bias.
    """

    def __init__(
        self,
        tracks: List[EmbryoTrack],
        rate_map: Dict[float, float],
        num_stage_bins: int = 16,
        stage_uniform: bool = True,
        seed: int = 20261203,
    ):
        self.rng = np.random.default_rng(seed)
        self.stage_uniform = stage_uniform
        self.temps = sorted({tr.temp_c for tr in tracks})

        # Collect all (global_idx, stage, temp_c, t_elapsed_h)
        by_temp: Dict[float, List[Tuple[int, float, float]]] = defaultdict(list)
        all_stages = []
        for tr in tracks:
            r = rate_map[tr.temp_c]
            stages = tr.hpf_init + r * tr.t_elapsed_h
            all_stages.append(stages)
            for gidx, st, te in zip(tr.global_indices, stages, tr.t_elapsed_h):
                by_temp[tr.temp_c].append((int(gidx), float(st), float(te)))

        s_cat = np.concatenate(all_stages)
        self.s_min = float(np.min(s_cat))
        self.s_max = float(np.max(s_cat))
        self.bin_edges = np.linspace(self.s_min, self.s_max + 1e-4, num_stage_bins + 1)

        # Build per-(temp, stage_bin) pools AND per-temp flat pools
        self.flat_pools: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.binned_pools: Dict[float, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self.nonempty_bins_by_temp: Dict[float, List[int]] = {}

        for t in self.temps:
            items = by_temp[t]
            g_arr = np.array([x[0] for x in items], dtype=np.int64)
            s_arr = np.array([x[1] for x in items], dtype=np.float32)
            te_arr = np.array([x[2] for x in items], dtype=np.float32)
            self.flat_pools[t] = (g_arr, s_arr, te_arr)

            bin_ids = np.clip(np.digitize(s_arr, self.bin_edges) - 1, 0, num_stage_bins - 1)
            bins_list = []
            nonempty = []
            for b in range(num_stage_bins):
                m = bin_ids == b
                if np.any(m):
                    bins_list.append((g_arr[m], s_arr[m], te_arr[m]))
                    nonempty.append(b)
                else:
                    bins_list.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)))
            self.binned_pools[t] = bins_list
            self.nonempty_bins_by_temp[t] = nonempty

    def sample_batch(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (global_indices, target_stage, temp_c, t_elapsed_h)."""
        g_out = np.empty(batch_size, dtype=np.int64)
        s_out = np.empty(batch_size, dtype=np.float32)
        t_out = np.empty(batch_size, dtype=np.float32)
        te_out = np.empty(batch_size, dtype=np.float32)

        n_t = len(self.temps)
        full_reps, rem = divmod(batch_size, n_t)
        temp_choices = self.temps * full_reps
        if rem > 0:
            rem_idx = self.rng.choice(n_t, size=rem, replace=False)
            temp_choices.extend(self.temps[int(k)] for k in rem_idx)
        self.rng.shuffle(temp_choices)

        for i, t in enumerate(temp_choices):
            if self.stage_uniform:
                b = int(self.rng.choice(self.nonempty_bins_by_temp[t]))
                g_arr, s_arr, te_arr = self.binned_pools[t][b]
            else:
                g_arr, s_arr, te_arr = self.flat_pools[t]
            j = int(self.rng.integers(0, len(g_arr)))
            g_out[i] = g_arr[j]
            s_out[i] = s_arr[j]
            t_out[i] = t
            te_out[i] = te_arr[j]
        return g_out, s_out, t_out, te_out


def sample_sequence_batch(
    emb_feats_list: List[dict],
    rate_map: Dict[float, float],
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    anti_step_warp: bool = True,
    warp_alpha_min: float = 0.4,
    warp_alpha_max: float = 2.2,
    stage_uniform: bool = True,
    feat_noise_std: float = 0.03,
    clock_mode: str = "physical_monotonic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample [B, seq_len, D] feature sequences and aligned targets for temporal head training.

    Anti-Step-Counting Tempo Warping (anti_step_warp=True):
      - 30% stage-uniform random-offset contiguous clips
      - 35% random-rate tempo warping alpha ~ U(min_a, max_a) + bounded start (zero end-clipping!)
      - 25% simulated freeze/arrest after random onset (teaches GRU frozen visuals -> frozen stage)
      - 10% piecewise speed-change / late-entry ramp (bounded within trajectory length)
    When anti_step_warp=False (ablation):
      - Contiguous alpha=1.0 clips with uniform random start across the full trajectory [0, L - seq_len].

    clock_mode:
      - 'physical_monotonic' (default): t_seq advances along the physical observation clock
        (t_el[st] + k * dt_step), matching stress-test replay semantics where time advances during arrest.
      - 'resampled_index': legacy index-matched t_el[idxs] (for diagnostic comparison only).

    Returns:
      X: [B, seq_len, D] float32 (visual delta_f or f_ln)
      Y: [B, seq_len] float32    (target equivalent stage s)
      T_seq: [B, seq_len] float32 (temperature C, ONLY used by early_concat_shortcut ablation)
      t_seq: [B, seq_len] float32 (physical elapsed hours, ONLY used by early_concat_shortcut ablation)
    """
    if clock_mode not in ("physical_monotonic", "resampled_index"):
        raise ValueError(f"Unsupported clock_mode: {clock_mode}")
    # Balance across temperatures
    by_temp = defaultdict(list)
    for e in emb_feats_list:
        by_temp[e["temp_c"]].append(e)
    temps = sorted(by_temp.keys())

    D = emb_feats_list[0]["feat_in"].shape[1]
    X = np.zeros((batch_size, seq_len, D), dtype=np.float32)
    Y = np.zeros((batch_size, seq_len), dtype=np.float32)
    T_seq = np.zeros((batch_size, seq_len), dtype=np.float32)
    t_seq = np.zeros((batch_size, seq_len), dtype=np.float32)

    for b in range(batch_size):
        t_sel = temps[b % len(temps)] if b < len(temps) else rng.choice(temps)
        e = rng.choice(by_temp[t_sel])
        L = int(e["L"])
        r = rate_map[e["temp_c"]]
        t_el = np.asarray(e["t_elapsed"], dtype=np.float64)
        s_true = float(e["hpf_init"]) + r * t_el
        dt_step = float(np.median(np.diff(t_el))) if L > 1 else 0.1
        if not math.isfinite(dt_step) or dt_step <= 0.0:
            dt_step = 0.1

        if not anti_step_warp:
            # Ablation: no tempo warping (alpha=1.0), uniform random start covering the full trajectory
            max_st = max(0, L - seq_len)
            st = rng.randint(0, max_st)
            idxs = np.minimum(st + np.arange(seq_len, dtype=np.int64), L - 1)
        else:
            mode = rng.random()
            if mode < 0.30:
                # Stage-uniform random start contiguous window
                if stage_uniform and L > seq_len:
                    target_s0 = rng.uniform(float(s_true[0]), float(s_true[L - seq_len]))
                    st = int(np.clip(np.searchsorted(s_true, target_s0), 0, L - seq_len))
                else:
                    st = rng.randint(0, max(0, L - seq_len))
                idxs = np.minimum(st + np.arange(seq_len, dtype=np.int64), L - 1)
            elif mode < 0.65:
                # Anti-step-counting tempo warping: strictly bound alpha and st so st + (seq_len-1)*alpha <= L-1
                max_alpha = min(float(warp_alpha_max), float(max(0, L - 1)) / float(max(1, seq_len - 1)))
                min_alpha = min(float(warp_alpha_min), max_alpha)
                alpha = rng.uniform(min_alpha, max_alpha)
                max_st = max(0, int(math.floor((L - 1) - (seq_len - 1) * alpha)))
                st = rng.randint(0, max_st)
                idxs = np.clip(np.round(st + np.arange(seq_len, dtype=np.float64) * alpha).astype(np.int64), 0, L - 1)
            elif mode < 0.90:
                # Simulated developmental arrest / freeze after random onset (bounded so freeze is interior)
                lo_on = min(max(6, seq_len // 8), max(1, seq_len - 2))
                hi_on = min(max(lo_on, (seq_len * 3) // 4), max(lo_on, seq_len - 1))
                onset = rng.randint(lo_on, hi_on)
                max_a = min(1.8, float(max(0, L - 1)) / float(max(1, onset)))
                min_a = min(0.5, max_a)
                alpha = rng.uniform(min_a, max_a)
                max_st = min(max(0, L // 3), max(0, int(math.floor((L - 1) - onset * alpha))))
                st = rng.randint(0, max_st)
                steps = np.arange(seq_len, dtype=np.float64)
                eff = np.where(steps < onset, steps, float(onset))
                idxs = np.clip(np.round(st + eff * alpha).astype(np.int64), 0, L - 1)
            else:
                # Piecewise speed change (bounded so total span never clips past L-1)
                lo_on = min(max(8, seq_len // 5), max(1, seq_len - 2))
                hi_on = min(max(lo_on, (seq_len * 2) // 3), max(lo_on, seq_len - 1))
                onset = rng.randint(lo_on, hi_on)
                alpha1 = rng.uniform(0.7, 1.8)
                alpha2 = rng.uniform(0.25, 0.85)
                total_span = onset * alpha1 + max(0, seq_len - 1 - onset) * alpha2
                if total_span > max(0, L - 1) and total_span > 0.0:
                    scale = float(max(0, L - 1)) / total_span
                    alpha1 *= scale
                    alpha2 *= scale
                    total_span = float(max(0, L - 1))
                max_st = min(max(0, L // 4), max(0, int(math.floor((L - 1) - total_span))))
                st = rng.randint(0, max_st)
                steps = np.arange(seq_len, dtype=np.float64)
                pos = np.where(steps < onset, steps * alpha1, onset * alpha1 + (steps - onset) * alpha2)
                idxs = np.clip(np.round(st + pos).astype(np.int64), 0, L - 1)

        feat_seq = e["feat_in"][idxs].copy()
        if feat_noise_std > 0.0:
            feat_seq += np.random.normal(0.0, feat_noise_std, size=feat_seq.shape).astype(np.float32)

        X[b] = feat_seq
        Y[b] = s_true[idxs].astype(np.float32)
        T_seq[b] = float(e["temp_c"])
        if clock_mode == "physical_monotonic":
            t_seq[b] = (t_el[st] + np.arange(seq_len, dtype=np.float64) * dt_step).astype(np.float32)
        else:
            t_seq[b] = t_el[idxs].astype(np.float32)

    return X, Y, T_seq, t_seq

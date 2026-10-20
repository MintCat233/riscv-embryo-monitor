"""Causal fixed-span sparse sampling; the eligibility set is common across models."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import re

import numpy as np


def date_of(row):
    match = re.match(r"(\d{6})", str(row["experiment"]))
    if not match:
        raise ValueError(f"Cannot infer six-digit experiment date: {row['experiment']!r}")
    return match[1]


def desired_offsets(frames, horizon_s, sampling="recent_dense", min_gap_s=300.0):
    """Offsets increase from oldest to current, ending in zero.

    Recent-dense sampling allocates more of the fixed span to older gaps.
    The minimum desired gap avoids requesting several photos between two
    five-minute observations. Actual times, rather than this schedule, enter
    the time-aware model.
    """
    if frames < 1 or horizon_s <= 0:
        raise ValueError("frames >= 1 and horizon > 0 required")
    if frames == 1:
        return np.array([0.0])
    if sampling == "uniform":
        return np.linspace(-horizon_s, 0.0, frames)
    if sampling != "recent_dense":
        raise ValueError("sampling must be uniform or recent_dense")
    if frames == 4 and horizon_s >= 7200:
        return -horizon_s * np.array([1.0, 1 / 3, 1 / 12, 0.0])
    gap = min(min_gap_s, horizon_s / (frames - 1))
    weights = np.arange(frames - 1, 0, -1, dtype=np.float64) ** 2
    intervals = gap + (horizon_s - gap * (frames - 1)) * weights / weights.sum()
    return np.r_[-horizon_s, -horizon_s + np.cumsum(intervals)][:-1].tolist() + [0.0]


def select_indices(times, current_pos, frames, horizon_s, sampling="recent_dense",
                   tolerance_s=180.0, min_gap_s=300.0):
    """Return unique chronological positions, or None for insufficient support."""
    times = np.asarray(times)
    if current_pos < 0 or current_pos >= len(times):
        raise ValueError("current_pos outside sequence")
    if frames == 1:
        return [current_pos]
    target = float(times[current_pos])
    offsets = desired_offsets(frames, horizon_s, sampling, min_gap_s)
    chosen = []
    for slot, offset in enumerate(offsets[:-1]):
        wanted = target + offset
        lower = chosen[-1] + 1 if chosen else 0
        # Reserve one distinct observation for each remaining slot.
        upper = current_pos - (frames - 1 - slot)
        if upper < lower:
            return None
        insertion = int(np.searchsorted(times, wanted, side="left"))
        options = {max(lower, min(upper, insertion)), max(lower, min(upper, insertion - 1))}
        pos = min(options, key=lambda j: (abs(float(times[j]) - wanted), j))
        if abs(float(times[pos]) - wanted) > tolerance_s:
            return None
        chosen.append(pos)
    chosen.append(current_pos)
    if any(times[j] > target for j in chosen) or len(set(chosen)) != frames:
        raise AssertionError("Causal unique sampling invariant broken")
    return chosen


def assign_dates(rows, config):
    train = set(config["train_dates"])
    validation = set(config["validation_dates"])
    calibration = set(config.get("calibration_dates", []))
    if not train or not validation:
        raise ValueError("Both train_dates and validation_dates must be nonempty")
    if train & validation or train & calibration or validation & calibration:
        raise ValueError("Experiment dates must be disjoint between train/validation/calibration")
    assignment = {date: split for split, dates in
                  (("train", train), ("validation", validation), ("calibration", calibration))
                  for date in dates}
    tracks = {}
    for row in rows:
        split = assignment.get(date_of(row), "excluded")
        old = tracks.setdefault(row["track_id"], split)
        if old != split:
            raise ValueError(f"Track crosses date split: {row['track_id']}")
    return assignment


def build_windows(rows, config, external_split=None):
    """Eligibility uses all configured comparison grids, including single-frame.

    Every model therefore has identical target IDs for a common configuration.
    UNKNOWN/BOOM can be past imagery, but only NORMAL/NODAL are target labels.
    external_split="test" explicitly evaluates external records without assigning
    them through the checkpoint's development dates. Identity overlap checks are
    the caller's responsibility; a shared date does not establish shared images.
    """
    if external_split not in (None, "test"):
        raise ValueError("external_split must be None or 'test'")
    assignment = assign_dates(rows, config) if external_split is None else {}
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["track_id"]].append(index)
    horizon = float(config["horizon_minutes"]) * 60
    tolerance = float(config.get("sampling_tolerance_seconds", 180))
    min_gap = float(config.get("nominal_interval_seconds", 300))
    comparison_frames = sorted(set([int(config.get("max_compare_frames", 16))]
                                  + [x for x in (4, 8, 16) if x <= int(config.get("max_compare_frames", 16))]))
    if int(config["frames"]) > max(comparison_frames):
        raise ValueError("frames must not exceed max_compare_frames")
    samples = []
    counts = Counter()
    rejection = Counter()
    for track_id, indices in sorted(groups.items()):
        indices.sort(key=lambda i: (float(rows[i]["relative_time_s"]), int(rows[i]["frame_index"])))
        times = np.array([rows[i]["relative_time_s"] for i in indices], dtype=np.float64)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"Track has nonfinite or duplicate/reversed times: {track_id}")
        for pos, row_index in enumerate(indices):
            row = rows[row_index]
            label = int(row["label"])
            if label not in (0, 1):
                continue
            date = date_of(row)
            split = external_split if external_split is not None else assignment.get(date, "excluded")
            key = f"{split}/{date}/{label}"
            counts[key] += 1
            if split == "excluded":
                rejection[key + "/excluded_date"] += 1
                continue
            if times[pos] - times[0] < horizon - tolerance:
                rejection[key + "/short_history"] += 1
                continue
            selections = {}
            for n in comparison_frames:
                for schedule in ("uniform", "recent_dense"):
                    selected = select_indices(times, pos, n, horizon, schedule, tolerance, min_gap)
                    if selected is None:
                        break
                    selections[(n, schedule)] = selected
                else:
                    continue
                break
            if len(selections) != 2 * len(comparison_frames):
                rejection[key + "/insufficient_common_sampling_support"] += 1
                continue
            n, schedule = int(config["frames"]), config["sampling"]
            selected = selections.get((n, schedule))
            if selected is None:
                selected = select_indices(times, pos, n, horizon, schedule, tolerance, min_gap)
            if selected is None:
                raise ValueError("Chosen sampling is outside the common eligible grid")
            sample = {
                "target_index": row_index, "track_id": track_id, "experiment": row["experiment"],
                "frame_index": int(row["frame_index"]), "time_s": float(times[pos]),
                "label": label, "split": split,
                "indices": [indices[j] for j in selected],
                "selected_times_s": [float(times[j]) for j in selected],
            }
            samples.append(sample)
    summary = {
        "raw_binary_targets_by_split_date_label": dict(sorted(counts.items())),
        "excluded_by_reason": dict(sorted(rejection.items())),
        "eligible_by_split_date_label": dict(sorted(Counter(
            f"{r['split']}/{date_of(r)}/{r['label']}" for r in samples).items())),
        "eligible_targets": len(samples),
        "eligibility_grids": {"frames": comparison_frames, "sampling": ["uniform", "recent_dense"],
                              "horizon_s": horizon, "tolerance_s": tolerance},
        "target_ids_sha256": hashlib.sha256(json.dumps(
            [(x["track_id"], x["frame_index"]) for x in samples],
            separators=(",", ":")).encode()).hexdigest(),
    }
    return samples, summary


def collate(features, samples, device, frames, history_dropout=0.0, generator=None):
    """Gather only this batch from a memmap; dropped history is compacted."""
    import torch
    if not 0 <= history_dropout < 1:
        raise ValueError("history_dropout must be in [0,1)")
    width = features.shape[1]
    image = np.zeros((len(samples), frames, width), dtype=np.float32)
    meta = np.zeros((len(samples), frames, 3), dtype=np.float32)
    mask = np.zeros((len(samples), frames), dtype=bool)
    for i, sample in enumerate(samples):
        selected = list(sample["indices"])
        seconds = np.asarray(sample["selected_times_s"], dtype=np.float64)
        if len(selected) > frames or len(selected) == 0:
            raise ValueError("Invalid sequence length")
        keep = np.ones(len(selected), dtype=bool)
        if history_dropout and len(selected) > 1:
            keep[:-1] = (torch.rand(len(selected) - 1, generator=generator).numpy() >= history_dropout)
        selected = np.asarray(selected)[keep]
        seconds = seconds[keep]
        n = len(selected)
        image[i, :n] = features[selected]
        meta[i, :n, 0] = np.r_[0, np.diff(seconds)] / 3600.0
        meta[i, :n, 1] = (sample["time_s"] - seconds) / 3600.0
        meta[i, :n, 2] = 1.0
        mask[i, :n] = True
    time = np.array([[s["time_s"] / 86400] for s in samples], dtype=np.float32)
    labels = np.array([s.get("label", -1) for s in samples], dtype=np.int64)
    return tuple(torch.from_numpy(x).to(device) for x in (image, time, meta, mask, labels))

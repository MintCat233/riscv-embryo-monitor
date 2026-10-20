"""Read audited object records and completed, portable frozen-feature caches."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import numpy as np


LABELS = {"NORMAL": 0, "NODAL": 1}
SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path: str | Path, value: object) -> None:
    """Replace a JSON file atomically; never leave a truncated progress file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
    temporary.replace(path)


def read_index(index_path: str | Path, time_csv: str | Path,
               max_images: int | None = None) -> tuple[list[dict], dict]:
    """Use explicit relabelled class_name, not stale class_id or model predictions.

    The optional small-image selection is a pipeline smoke subset. Images are
    selected round-robin across experiments, starting at their first labelled
    image. It is deliberately marked limited_cache, not a scientific split.
    """
    if max_images is not None and max_images <= 0:
        raise ValueError("max_images must be positive")
    times: dict[str, float] = {}
    with Path(time_csv).open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            key = item["image_entry"]
            value = float(item["relative_acquisition_s"])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid relative acquisition time for {key}")
            if key in times:
                raise ValueError(f"Duplicate image in time audit: {key}")
            times[key] = value
    conn = sqlite3.connect(Path(index_path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        source = [dict(row) for row in conn.execute("SELECT * FROM frames")]
    finally:
        conn.close()
    excluded: Counter = Counter()
    keys = Counter((row["track_id"], row["frame_index"].lstrip("0") or "0") for row in source)
    target_classes: dict[str, set] = defaultdict(set)
    for row in source:
        if row["class_name"] in LABELS:
            target_classes[row["track_id"]].add(row["class_name"])
    conflict_tracks = {track for track, classes in target_classes.items() if len(classes) > 1}
    rows = []
    for row in source:
        reason = None
        frame = row["frame_index"].lstrip("0") or "0"
        try:
            bbox = [float(row[key]) for key in ("tlx", "tly", "brx", "bry")]
            frame_index = int(frame)
            valid_box = (all(math.isfinite(value) for value in bbox)
                         and min(bbox) >= 0 and bbox[2] > bbox[0] and bbox[3] > bbox[1])
        except (TypeError, ValueError, KeyError):
            valid_box = False
            frame_index = -1
        if row["track_id"] in conflict_tracks:
            reason = "normal_nodal_conflict_track"
        elif keys[row["track_id"], frame] > 1:
            reason = "duplicate_track_frame"
        elif str(row.get("duplicate_object_id", "")).lower() != "false":
            reason = "duplicate_or_unknown_object_id_status"
        elif str(row.get("image_exists", "")).lower() != "true":
            reason = "missing_image"
        elif row["image_entry"] not in times:
            reason = "missing_time"
        elif not valid_box or frame_index < 0:
            reason = "invalid_box_or_frame"
        if reason:
            excluded[reason] += 1
            continue
        rows.append({
            "track_id": row["track_id"],
            "experiment": row["experiment"],
            "well": row["well"],
            "frame_index": frame_index,
            "relative_time_s": times[row["image_entry"]],
            "label": LABELS.get(row["class_name"], -1),
            "class_name": row["class_name"],
            "image_entry": row["image_entry"],
            "annotation_entry": row["annotation_entry"],
            "bbox": bbox,
        })
    if max_images is not None:
        # Keep neighbouring frames within a well, while covering experiments.
        by_experiment: dict[str, dict[str, tuple]] = defaultdict(dict)
        for row in rows:
            entry = row["image_entry"]
            rank = (row["label"] < 0, row["well"], row["frame_index"], entry)
            previous = by_experiment[row["experiment"]].get(entry)
            if previous is None or rank < previous:
                by_experiment[row["experiment"]][entry] = rank
        queues = [deque(sorted(items, key=items.get))
                  for _, items in sorted(by_experiment.items())]
        selected = set()
        while any(queues) and len(selected) < max_images:
            for queue in queues:
                if queue and len(selected) < max_images:
                    selected.add(queue.popleft())
        excluded["outside_smoke_image_limit"] = sum(row["image_entry"] not in selected for row in rows)
        rows = [row for row in rows if row["image_entry"] in selected]
    rows.sort(key=lambda row: (row["track_id"], row["relative_time_s"], row["frame_index"]))
    for previous, current in zip(rows, rows[1:]):
        if previous["track_id"] == current["track_id"]:
            if (current["relative_time_s"] <= previous["relative_time_s"]
                    or current["frame_index"] <= previous["frame_index"]):
                raise ValueError(f"Non-increasing frame/time order for {current['track_id']}")
    if not rows:
        raise ValueError("No valid object rows remain after filtering")
    summary = {
        "source_object_rows": len(source), "included_object_rows": len(rows),
        "included_images": len({row["image_entry"] for row in rows}),
        "excluded_rows": dict(excluded), "conflicting_tracks": sorted(conflict_tracks),
        "class_counts": dict(Counter(row["class_name"] for row in rows)),
        "experiment_counts": dict(Counter(row["experiment"] for row in rows)),
    }
    return rows, summary


def load_cache(cache_dir: str | Path, verify_hash: bool = True) -> tuple[np.ndarray, dict]:
    """Load a completed read-only mmap; reject partial or mismatched cache files."""
    root = Path(cache_dir)
    if not (root / "COMPLETE.json").is_file():
        raise ValueError(f"Feature cache is incomplete: {root}. Re-run prepare first.")
    marker = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION or not metadata.get("complete"):
        raise ValueError("Unsupported or incomplete cache metadata")
    if sha256_file(root / "metadata.json") != marker.get("metadata_sha256"):
        raise ValueError("Cache metadata hash does not match COMPLETE.json")
    feature_file = root / "features.npy"
    if feature_file.stat().st_size != marker.get("features_bytes"):
        raise ValueError("Feature cache size changed")
    expected = metadata.get("features_sha256")
    if expected != marker.get("features_sha256"):
        raise ValueError("Feature hash differs between metadata and completion marker")
    if verify_hash and sha256_file(feature_file) != expected:
        raise ValueError("Feature cache SHA256 mismatch")
    features = np.load(feature_file, mmap_mode="r", allow_pickle=False)
    if features.dtype != np.float32 or features.shape != (len(metadata["rows"]), 1280):
        features._mmap.close()
        raise ValueError("Feature matrix shape or dtype does not match metadata")
    return features, metadata

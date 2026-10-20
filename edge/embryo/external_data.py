"""Read EmbryoNet's held-out medaka ZIP without changing the training index.

The published ``matvey_relabel_json`` is a manual/time-rule-derived annotation
source. Its explicit className is authoritative: the published classId may
still refer to UNKNOWN after relabelling. Model-generated Classified_result
directories are never accepted as ground truth.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import zipfile

from .data import LABELS, json_digest


DEFAULT_ANNOTATION_SOURCE = "matvey_relabel_json"
ANNOTATION_SOURCES = (DEFAULT_ANNOTATION_SOURCE, "D_json", "D2_json")
HISTORY_CLASSES = {"NORMAL", "NODAL", "UNKNOWN", "BOOM"}
_FRAME = re.compile(r"--LO(\d+)--")
_TIME = re.compile(r"--T(\d+)--")


def resolve_test_archive(path):
    """Accept the explicit ZIP or the dataset folder supplied by the user."""
    path = Path(path)
    if path.is_dir():
        path = path / "medaka_test_data.zip"
    if not path.is_file():
        raise FileNotFoundError(f"Official test ZIP not found: {path}")
    return path


def _object_id(value):
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not re.fullmatch(r"\d+", text):
        return None
    return str(int(text))


def _image_identity(name):
    parts = PurePosixPath(name).parts
    if (len(parts) != 6 or parts[0] != "medaka_test_data"
            or parts[4] != "images" or Path(parts[5]).suffix.lower() not in
            {".jpg", ".jpeg", ".png"}):
        return None
    frame, timestamp = _FRAME.search(parts[5]), _TIME.search(parts[5])
    return {
        "group": parts[1], "experiment": parts[2], "well": parts[3],
        "well_key": "/".join(parts[1:4]), "image_entry": name,
        "frame_index": int(frame[1]) if frame else None,
        "timestamp_ms": int(timestamp[1]) if timestamp else None,
    }


def read_test_archive(archive_path, annotation_source=None):
    """Return object rows and a JSON-serializable source/exclusion audit.

    Rows follow ``data.read_index`` and additionally retain group, object_id,
    class_id, class_dictionary_name and timestamp_ms. Image bytes are decoded
    later by inference, which validates the crop bounds against actual images.
    All image filenames establish each well's time origin, including the
    early frames without object annotations. No training-date filter is used.
    """
    path = resolve_test_archive(archive_path)
    source = annotation_source or DEFAULT_ANNOTATION_SOURCE
    if source not in ANNOTATION_SOURCES:
        raise ValueError(
            f"Unsupported ground-truth source {source!r}; choose one of "
            f"{ANNOTATION_SOURCES}. Classified_result folders are predictions."
        )
    excluded = Counter()
    issues = []
    raw_classes = Counter()
    mismatch_classes = Counter()
    labelers = Counter()
    raw_objects = empty_annotations = 0
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [item.filename for item in entries]
        repeated = [name for name, count in Counter(names).items() if count > 1]
        if repeated:
            raise ValueError(f"Duplicate ZIP entry names: {repeated[:3]}")
        if any("\\" in name or name.startswith("/") or ".." in PurePosixPath(name).parts
               for name in names):
            raise ValueError("ZIP must contain normalized relative POSIX entry paths")
        if any(name.startswith("medaka_train_data/") for name in names):
            raise ValueError("This is a medaka_train_data archive; use medaka_test_data.zip")
        images = {name: identity for name in names
                  if (identity := _image_identity(name)) is not None}
        annotations = sorted(name for name in names if (
            len(PurePosixPath(name).parts) == 6
            and PurePosixPath(name).parts[0] == "medaka_test_data"
            and PurePosixPath(name).parts[4] == source
            and name.lower().endswith(".json")))
        if not images:
            raise ValueError("No medaka_test_data/<group>/<experiment>/<well>/images found")
        if not annotations:
            raise ValueError(f"No {source} annotations found; no automatic label-source fallback")

        wells = defaultdict(list)
        for image in images.values():
            wells[image["well_key"]].append(image)
        unusable_wells = set()
        origins = {}
        well_audit = {}
        for key, observed in sorted(wells.items()):
            if any(x["frame_index"] is None or x["timestamp_ms"] is None for x in observed):
                unusable_wells.add(key)
                issues.append({"well": key, "reason": "missing_frame_or_timestamp"})
                well_audit[key] = {"archive_images": len(observed), "timeline_usable": False}
                continue
            ordered = sorted(observed, key=lambda x: (x["frame_index"], x["image_entry"]))
            frames = [x["frame_index"] for x in ordered]
            times = [x["timestamp_ms"] for x in ordered]
            if len(set(frames)) != len(frames) or any(b <= a for a, b in zip(times, times[1:])):
                unusable_wells.add(key)
                issues.append({"well": key, "reason": "duplicate_frame_or_nonincreasing_time"})
                well_audit[key] = {"archive_images": len(observed), "timeline_usable": False}
                continue
            origins[key] = times[0]
            intervals = [(b - a) / 1000 for a, b in zip(times, times[1:])]
            well_audit[key] = {
                "archive_images": len(observed), "timeline_usable": True,
                "origin_image": ordered[0]["image_entry"], "origin_timestamp_ms": times[0],
                "first_frame": frames[0], "last_frame": frames[-1],
                "missing_image_frame_numbers": sum(max(0, b - a - 1)
                                                   for a, b in zip(frames, frames[1:])),
                "interval_seconds_min": min(intervals) if intervals else None,
                "interval_seconds_median": statistics.median(intervals) if intervals else None,
                "interval_seconds_max": max(intervals) if intervals else None,
            }

        rows = []
        annotated_images = set()
        for entry in annotations:
            try:
                document = json.loads(archive.read(entry).decode("utf-8-sig"))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"Unreadable annotation JSON: {entry}") from exc
            if not isinstance(document, dict) or not isinstance(document.get("detection_list"), list):
                raise ValueError(f"Annotation requires a detection_list array: {entry}")
            objects = document["detection_list"]
            raw_objects += len(objects)
            labelers[str(document.get("labeler", ""))] += 1
            if not objects:
                empty_annotations += 1
            parts = PurePosixPath(entry).parts
            prefix = "/".join(parts[:4])
            image_name = str(document.get("source_name") or "").replace("\\", "/").split("/")[-1]
            image_entry = f"{prefix}/images/{image_name}"
            well_key = "/".join(parts[1:4])
            reason = None
            if not image_name:
                reason = "missing_source_name"
            elif PurePosixPath(image_name).stem != PurePosixPath(entry).stem:
                reason = "annotation_image_name_mismatch"
            elif image_entry not in images:
                reason = "missing_image"
            elif well_key in unusable_wells:
                reason = "unusable_well_timeline"
            if reason:
                excluded[reason] += len(objects)
                issues.append({"annotation": entry, "reason": reason, "objects": len(objects)})
                continue
            image = images[image_entry]
            annotated_images.add(image_entry)
            class_dictionary = {}
            for item in document.get("classes", []):
                if isinstance(item, dict) and "id" in item:
                    class_dictionary[str(item["id"])] = str(item.get("name", ""))
            identifiers = Counter(_object_id(item.get("id"))
                                  for item in objects if isinstance(item, dict))
            for item in objects:
                if not isinstance(item, dict):
                    excluded["invalid_detection_object"] += 1
                    continue
                object_id = _object_id(item.get("id"))
                class_name = item.get("className")
                raw_classes[str(class_name)] += 1
                reason = None
                if object_id is None:
                    reason = "missing_or_invalid_object_id"
                elif identifiers[object_id] > 1:
                    reason = "duplicate_object_id_in_frame"
                elif not isinstance(class_name, str) or not class_name:
                    reason = "missing_class_name"
                elif class_name not in HISTORY_CLASSES:
                    reason = "unsupported_class_name"
                try:
                    bbox = [float(item[field]) for field in ("tlx", "tly", "brx", "bry")]
                    valid_box = (all(math.isfinite(value) for value in bbox) and min(bbox) >= 0
                                 and bbox[2] > bbox[0] and bbox[3] > bbox[1])
                except (KeyError, TypeError, ValueError):
                    valid_box = False
                if reason is None and not valid_box:
                    reason = "invalid_bbox"
                if reason:
                    excluded[reason] += 1
                    continue
                class_id = str(item.get("classId", ""))
                dictionary_name = class_dictionary.get(class_id)
                if dictionary_name is not None and dictionary_name != class_name:
                    mismatch_classes[f"{class_name} / dictionary:{dictionary_name}"] += 1
                rows.append({
                    "track_id": f"{well_key}/{object_id}",
                    "group": image["group"], "experiment": image["experiment"],
                    "well": image["well"], "object_id": object_id,
                    "frame_index": image["frame_index"],
                    "timestamp_ms": image["timestamp_ms"],
                    "relative_time_s": (image["timestamp_ms"] - origins[well_key]) / 1000,
                    "label": LABELS.get(class_name, -1), "class_name": class_name,
                    "class_id": class_id, "class_dictionary_name": dictionary_name,
                    "image_entry": image_entry, "annotation_entry": entry, "bbox": bbox,
                })

        keys = Counter((row["track_id"], row["frame_index"]) for row in rows)
        unique_rows = []
        for row in rows:
            if keys[row["track_id"], row["frame_index"]] > 1:
                excluded["duplicate_track_frame"] += 1
            else:
                unique_rows.append(row)
        rows = sorted(unique_rows, key=lambda row:
                      (row["track_id"], row["relative_time_s"], row["frame_index"]))
        if not rows:
            raise ValueError("No valid annotated test object rows remain")
        track_classes = defaultdict(set)
        track_frames = defaultdict(list)
        for row in rows:
            track_frames[row["track_id"]].append(row["frame_index"])
            if row["label"] in (0, 1):
                track_classes[row["track_id"]].add(row["class_name"])
        multiple_target_labels = sorted(track for track, labels in track_classes.items() if len(labels) > 1)
        gaps = {track: sum(max(0, b - a - 1) for a, b in zip(frames, frames[1:]))
                for track, frames in sorted(track_frames.items())}
        audit = {
            "archive_path": str(path.resolve()), "archive_bytes": path.stat().st_size,
            "annotation_source": source,
            "label_definition": ("Explicit className from manual/time-rule-derived relabels; "
                                 "not per-frame independent visible-onset labels."
                                 if source == DEFAULT_ANNOTATION_SOURCE else
                                 "Explicit className from the selected manual annotation directory."),
            "time_definition": "seconds since the first archived image of the original well; filename T is milliseconds; not hpf",
            "zip_entries": len(entries), "archive_images": len(images),
            "archive_wells": len(wells), "annotation_files": len(annotations),
            "empty_annotation_files": empty_annotations,
            "annotated_images": len(annotated_images),
            "images_without_selected_annotations": len(set(images) - annotated_images),
            "source_object_rows": raw_objects, "included_object_rows": len(rows),
            "included_images": len({row["image_entry"] for row in rows}),
            "included_tracks": len(track_frames),
            "raw_class_counts": dict(sorted(raw_classes.items())),
            "class_counts": dict(sorted(Counter(row["class_name"] for row in rows).items())),
            "excluded_rows": dict(sorted(excluded.items())),
            "class_name_dictionary_mismatches": dict(sorted(mismatch_classes.items())),
            "annotation_labelers": dict(sorted(labelers.items())),
            "tracks_with_both_target_labels_retained": multiple_target_labels,
            "tracks_with_both_labels_policy": "Retain per-time labels and report for review; do not silently drop entire tracks.",
            "object_frame_gaps": {track: count for track, count in gaps.items() if count},
            "experiment_counts": dict(sorted(Counter(row["experiment"] for row in rows).items())),
            "well_audit": well_audit, "issues": issues,
            "rows_sha256": json_digest(rows),
            "zip_manifest_sha256": json_digest(sorted(
                (item.filename, item.file_size, item.CRC) for item in entries)),
        }
    return rows, audit

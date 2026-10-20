"""Bounded, resumable ZIP-to-frozen-MobileNetV2 feature extraction."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
from PIL import Image

from .data import SCHEMA_VERSION, json_digest, load_cache, read_index, sha256_file, write_json


MOBILENET_V2_SHA256 = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"
PREPROCESS = {
    "weights": "torchvision.MobileNet_V2_Weights.IMAGENET1K_V2",
    "colour": "RGB", "resize_shorter": 232, "center_crop": 224,
    "interpolation": "bilinear", "antialias": True,
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    "bbox_rounding": "floor left/top; ceil right/bottom; reject out-of-image boxes",
    "augmentations": "none; frozen deterministic cache",
}


def resolve_device(device: str = "auto"):
    import torch
    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch and check nvidia-smi.")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if resolved.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {device}")
    return resolved


def make_encoder(weights_path: str | Path, device: str = "auto"):
    """No downloads: load the supplied, hash-verified ImageNet weights."""
    import torch
    import torchvision
    from torch import nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    if sha256_file(weights_path) != MOBILENET_V2_SHA256:
        raise ValueError("MobileNetV2 pretrained weight SHA256 does not match IMAGENET1K_V2")
    backend = resolve_device(device)
    model = mobilenet_v2(weights=None)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.classifier = nn.Identity()
    model.eval().requires_grad_(False).to(backend)
    transform = MobileNet_V2_Weights.IMAGENET1K_V2.transforms()

    def encode(crops: list[Image.Image]) -> np.ndarray:
        with torch.inference_mode():
            batch = torch.stack([transform(crop) for crop in crops]).to(backend)
            result = model(batch).float().cpu().numpy()
        return result

    return encode, {
        "device": str(backend), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "python": platform.python_version(),
        "frozen_eval": True, "preprocess": PREPROCESS,
    }


def crop_object(image: Image.Image, bbox: list[float]) -> Image.Image:
    left, top = math.floor(bbox[0]), math.floor(bbox[1])
    right, bottom = math.ceil(bbox[2]), math.ceil(bbox[3])
    if left < 0 or top < 0 or right > image.width or bottom > image.height:
        raise ValueError(f"Object box {bbox} exceeds image bounds {image.size}")
    if right <= left or bottom <= top:
        raise ValueError(f"Empty object box: {bbox}")
    return image.crop((left, top, right, bottom))


def _archive_info(archive: zipfile.ZipFile, entries: set[str]) -> tuple[dict, str]:
    members = {}
    for info in archive.infolist():
        if info.filename in entries:
            if info.filename in members:
                raise ValueError(f"Duplicate ZIP member: {info.filename}")
            members[info.filename] = info
    missing = entries - members.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} indexed images absent from ZIP; first: {min(missing)}")
    # Members are read through ZipFile.read, which validates their CRC. This
    # fingerprint is explicitly not represented as a full raw-archive SHA256.
    signature = json_digest([
        (name, info.CRC, info.file_size, info.compress_size)
        for name, info in sorted(members.items())
    ])
    return members, signature


def prepare_cache(index_path, time_csv, archive_path, weights_path, output_dir,
                  device="auto", batch_size=32, max_images=None, *, _encoder=None) -> dict:
    """Create or resume a cache without materialising all input images.

    ``_encoder`` is a test seam accepting RGB PIL crops and returning [B,1280]
    float features. Real extraction always uses make_encoder. A resumed cache
    must use the exact same index, time audit, image members and weight content.
    Re-run the same command after an interruption; finished rows are skipped.
    Use a separate output directory for smoke subsets or changed preprocessing.
    Run only one prepare process per cache directory at a time.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows, selection = read_index(index_path, time_csv, max_images)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["image_entry"]].append(index)
    started = time.perf_counter()
    with zipfile.ZipFile(archive_path) as archive, ExitStack() as mappings:
        def managed_mapping(array):
            # Windows refuses to remove/replace a file while its mmap is open.
            # Register immediately so validation and encoder failures close it.
            mappings.callback(array._mmap.close)
            return array

        _, archive_signature = _archive_info(archive, set(groups))
        provenance = {
            "index_sha256": sha256_file(index_path),
            "time_audit_sha256": sha256_file(time_csv),
            "weights_sha256": sha256_file(weights_path),
            # read_text normalises CRLF: a Windows Git checkout must not
            # invalidate an otherwise identical portable cache.
            "data_implementation_sha256": json_digest(
                Path(__file__).with_name("data.py").read_text(encoding="utf-8")),
            "feature_implementation_sha256": json_digest(Path(__file__).read_text(encoding="utf-8")),
            "archive_image_members_crc_signature": archive_signature,
            "archive_bytes": Path(archive_path).stat().st_size,
            "rows_sha256": json_digest(rows),
            "preprocess": PREPROCESS,
            "encoder": "injected_test_encoder" if _encoder is not None else "frozen_mobilenet_v2",
            "max_images": max_images,
        }
        fingerprint = json_digest(provenance)
        plan_path = root / "plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if plan.get("fingerprint") != fingerprint:
                raise ValueError("Cache inputs changed. Use a new output directory.")
        else:
            if any(root.glob("*.npy")) or (root / "COMPLETE.json").exists():
                raise ValueError("Cache files exist without plan.json. Use a new output directory.")
            plan = {
                "schema_version": SCHEMA_VERSION, "fingerprint": fingerprint,
                "provenance": provenance, "rows": rows, "selection": selection,
            }
            write_json(plan_path, plan)
        if (root / "COMPLETE.json").exists():
            cached, metadata = load_cache(root)
            managed_mapping(cached)
            print(f"Verified completed cache: {len(rows)} objects", flush=True)
            return metadata
        feature_path, done_path = root / "features.npy", root / "completed_rows.npy"
        shape = (len(rows), 1280)
        if feature_path.exists() != done_path.exists():
            # A crash before both arrays existed has no committed work.
            for partial in (feature_path, done_path):
                if partial.exists():
                    partial.unlink()
        if feature_path.exists():
            features = managed_mapping(np.load(feature_path, mmap_mode="r+", allow_pickle=False))
            done = managed_mapping(np.load(done_path, mmap_mode="r+", allow_pickle=False))
            if features.shape != shape or features.dtype != np.float32:
                raise ValueError("Partial cache has an incompatible feature matrix")
            if done.shape != (len(rows),) or done.dtype != np.uint8 or np.any(done > 1):
                raise ValueError("Partial cache has an incompatible completion bitmap")
        else:
            features = managed_mapping(np.lib.format.open_memmap(
                feature_path, mode="w+", dtype=np.float32, shape=shape))
            done = managed_mapping(np.lib.format.open_memmap(
                done_path, mode="w+", dtype=np.uint8, shape=(len(rows),)))
            done[:] = 0
            done.flush()
        completed_before = int(done.sum())
        if _encoder is None:
            encode, environment = make_encoder(weights_path, device)
        else:
            encode, environment = _encoder, {"device": "test", "encoder": "injected_test_encoder"}
        runs_path = root / "extraction_runs.json"
        extraction_runs = (json.loads(runs_path.read_text(encoding="utf-8"))
                           if runs_path.exists() else [])
        extraction_run = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": environment, "resumed_rows": completed_before,
            "batch_size": batch_size, "status": "running",
        }
        extraction_runs.append(extraction_run)
        write_json(runs_path, extraction_runs)
        pending_crops, pending_ids = [], []
        decoded_images = 0
        last_report = started

        def commit_batch():
            if not pending_ids:
                return
            result = np.asarray(encode(pending_crops), dtype=np.float32)
            if result.shape != (len(pending_ids), 1280) or not np.isfinite(result).all():
                raise ValueError("Encoder returned invalid feature values or dimensions")
            features[pending_ids] = result
            features.flush()  # Commit feature data before recording completion.
            done[pending_ids] = 1
            done.flush()
            pending_ids.clear()
            for crop in pending_crops:
                crop.close()
            pending_crops.clear()

        try:
            for name, indices in sorted(groups.items()):
                remaining = [index for index in indices if not done[index]]
                if not remaining:
                    continue
                with Image.open(io.BytesIO(archive.read(name))) as source:
                    image = source.convert("RGB")
                    try:
                        decoded_images += 1
                        for index in remaining:
                            try:
                                crop = crop_object(image, rows[index]["bbox"])
                            except ValueError as error:
                                raise ValueError(f"{name}: {error}") from error
                            pending_crops.append(crop)
                            pending_ids.append(index)
                            if len(pending_ids) >= batch_size:
                                commit_batch()
                    finally:
                        image.close()
                now = time.perf_counter()
                if now - last_report >= 10:
                    completed = int(done.sum())
                    print(f"Features {completed}/{len(rows)}; decoded {decoded_images} images; "
                          f"{now - started:.1f}s this run", flush=True)
                    write_json(root / "progress.json", {
                        "complete": False, "completed_rows": completed,
                        "total_rows": len(rows), "elapsed_seconds_this_run": now - started,
                    })
                    last_report = now
            commit_batch()
        finally:
            for crop in pending_crops:
                crop.close()
            features.flush()
            done.flush()
            extraction_run.update({
                "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                "completed_rows": int(done.sum()),
                "elapsed_seconds": time.perf_counter() - started,
                "status": "features_complete" if np.all(done == 1) else "interrupted",
            })
            write_json(runs_path, extraction_runs)
        if not np.all(done == 1):
            raise RuntimeError("Not every object feature completed")
        # Streaming validation limits peak RAM to a few MB.
        for offset in range(0, len(rows), 2048):
            if not np.isfinite(features[offset:offset + 2048]).all():
                raise ValueError("Stored features include non-finite values")
        feature_hash = sha256_file(feature_path)
        metadata = {
            "schema_version": SCHEMA_VERSION, "complete": True,
            "limited_cache": max_images is not None, "fingerprint": fingerprint,
            "features_sha256": feature_hash, "feature_dim": 1280, "feature_dtype": "float32",
            "rows": rows, "selection": selection, "provenance": provenance,
            "class_mapping": LABELS_DESCRIPTION,
            "time_definition": "seconds since first archived image in the same well; not hpf",
            "time_normalization": "current relative_time_s / 86400; fixed scale",
            "identity_status": "annotation-ID candidates; not all visually verified",
            "extraction_environment": environment,
            "extraction_runs": extraction_runs,
            "last_run": {"seconds": time.perf_counter() - started, "resumed_rows": completed_before,
                         "decoded_images": decoded_images, "batch_size": batch_size},
        }
        write_json(root / "metadata.json", metadata)
        write_json(root / "COMPLETE.json", {
            "schema_version": SCHEMA_VERSION, "metadata_sha256": sha256_file(root / "metadata.json"),
            "features_sha256": feature_hash, "features_bytes": feature_path.stat().st_size,
            "fingerprint": fingerprint,
        })
        write_json(root / "progress.json", {
            "complete": True, "completed_rows": len(rows), "total_rows": len(rows),
        })
        print(f"Completed {len(rows)} object features from {len(groups)} images: {root}", flush=True)
        return metadata


LABELS_DESCRIPTION = {"NORMAL": 0, "NODAL": 1, "UNKNOWN_or_other_history_only": -1}

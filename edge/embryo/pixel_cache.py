"""Resumable, bounded ZIP-to-RGB input cache for backbone fine tuning.

Pixels stay on disk as uint8. Normalization and the trainable CNN run afresh in
each training batch; these are inputs, not frozen neural-network features.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from PIL import Image

from .data import json_digest, load_cache, sha256_file, write_json
from .features import PREPROCESS, _archive_info, crop_object


PIXEL_SCHEMA_VERSION = 1
PIXEL_SHAPE = (224, 224, 3)


def _feature_identity(cache_dir, metadata):
    # Identical to engine._cache_fingerprint without importing torch.
    return json_digest({
        "metadata_sha256": sha256_file(Path(cache_dir) / "metadata.json"),
        "features_sha256": metadata["features_sha256"],
    })


def _feature_metadata(cache_dir, verify_hash=True):
    features, metadata = load_cache(cache_dir, verify_hash=verify_hash)
    features._mmap.close()
    return metadata, _feature_identity(cache_dir, metadata)


def resize_crop_pixels(crop: Image.Image) -> np.ndarray:
    """Match the PIL geometry of the bundled torchvision weight transforms."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F
    resized = F.resize(crop, [232], interpolation=InterpolationMode.BILINEAR, antialias=True)
    try:
        centered = F.center_crop(resized, [224, 224])
        try:
            return np.array(centered, dtype=np.uint8, copy=True)
        finally:
            centered.close()
    finally:
        resized.close()


def _allocated_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    stat = path.stat()
    if hasattr(stat, "st_blocks"):
        # A partially written numpy mmap can be a sparse file on Unix.
        return int(stat.st_blocks) * 512
    if os.name == "nt":
        # Logical file length is not the allocation size for sparse NTFS files.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        get_size = kernel.GetCompressedFileSizeW
        get_size.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
        get_size.restype = wintypes.DWORD
        high = wintypes.DWORD()
        ctypes.set_last_error(0)
        low = get_size(str(path.resolve()), ctypes.byref(high))
        if low != 0xFFFFFFFF or ctypes.get_last_error() == 0:
            return (int(high.value) << 32) | int(low)
    # Conservatively reserve the whole space on an unknown filesystem.
    return 0


def _check_space(root: Path, count: int):
    # Reserve room for both npy headers, metadata, and atomic JSON updates.
    expected = count * int(np.prod(PIXEL_SHAPE)) + count + 8192
    allocated = sum(_allocated_bytes(root / name)
                    for name in ("pixels.npy", "completed_rows.npy"))
    required = max(0, expected - allocated) + 100 * 1024**2
    free = shutil.disk_usage(root).free
    if free < required:
        raise OSError(
            f"Insufficient disk space for pixel cache: need another "
            f"{required / 1024**3:.2f} GiB; {free / 1024**3:.2f} GiB free. "
            "Choose a larger local disk; do not unpack the raw ZIP."
        )


def load_pixel_cache(image_cache_dir, feature_cache_dir, verify_hash=True):
    """Return a read-only [N,224,224,3] uint8 mmap; caller must close _mmap."""
    root = Path(image_cache_dir)
    if not (root / "COMPLETE.json").is_file():
        raise ValueError(f"Pixel cache is incomplete: {root}. Re-run prepare-images first.")
    marker = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("schema_version") != PIXEL_SCHEMA_VERSION
            or metadata.get("purpose") != "fine_tuning_pixel_inputs" or not metadata.get("complete")):
        raise ValueError("Unsupported or incomplete pixel cache metadata")
    if sha256_file(root / "metadata.json") != marker.get("metadata_sha256"):
        raise ValueError("Pixel cache metadata hash does not match COMPLETE.json")
    source, identity = _feature_metadata(feature_cache_dir, verify_hash)
    if (metadata.get("feature_cache_fingerprint") != identity
            or metadata.get("rows_sha256") != json_digest(source["rows"])
            or metadata.get("rows_count") != len(source["rows"])):
        raise ValueError("Pixel cache belongs to a different feature cache or row order")
    if metadata.get("preprocess") != PREPROCESS:
        raise ValueError("Pixel cache preprocessing differs from the frozen stage")
    pixel_path = root / "pixels.npy"
    if pixel_path.stat().st_size != marker.get("pixels_bytes"):
        raise ValueError("Pixel cache size changed")
    expected = metadata.get("pixels_sha256")
    if (expected != marker.get("pixels_sha256")
            or metadata.get("fingerprint") != marker.get("fingerprint")):
        raise ValueError("Pixel cache completion marker differs from metadata")
    if verify_hash and sha256_file(pixel_path) != expected:
        raise ValueError("Pixel cache SHA256 mismatch")
    pixels = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
    if pixels.dtype != np.uint8 or pixels.shape != (len(source["rows"]), *PIXEL_SHAPE):
        pixels._mmap.close()
        raise ValueError("Pixel matrix shape or dtype does not match metadata")
    return pixels, metadata


def prepare_pixel_cache(feature_cache_dir, archive_path, output_dir, *, batch_size=64):
    """Build or resume deterministic RGB inputs, decoding each raw image once.

    Feature metadata binds the row order, crop boxes, timestamps and ZIP source.
    The imported v0.69 feature-only smoke cache cannot be used: its source images
    are absent. Use the separate two-stage smoke fixture instead.
    Run only one preparation process per output directory.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    source, feature_identity = _feature_metadata(feature_cache_dir)
    rows = source["rows"]
    source_provenance = source.get("provenance", {})
    expected_signature = source_provenance.get("archive_image_members_crc_signature")
    if not expected_signature:
        raise ValueError("Feature cache lacks source ZIP identity; prepare a new cache from "
                         "the local ZIP, or use the separate two-stage smoke fixture.")
    if source_provenance.get("preprocess") != PREPROCESS:
        raise ValueError("Feature cache preprocessing differs from supported pixel inputs")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["image_entry"]].append(index)
    started = time.perf_counter()
    with zipfile.ZipFile(archive_path) as archive, ExitStack() as mappings:
        _, signature = _archive_info(archive, set(groups))
        if (signature != expected_signature
                or Path(archive_path).stat().st_size != source_provenance.get("archive_bytes")):
            raise ValueError("Source ZIP differs from the one used for frozen features")
        provenance = {
            "feature_cache_fingerprint": feature_identity,
            "rows_sha256": json_digest(rows),
            "archive_image_members_crc_signature": signature,
            "archive_bytes": Path(archive_path).stat().st_size,
            "preprocess": PREPROCESS,
            "storage": "RGB uint8 NHWC; normalize after loading the batch",
            "pixel_implementation_sha256": json_digest(Path(__file__).read_text(encoding="utf-8")),
            "crop_implementation_sha256": json_digest(
                Path(__file__).with_name("features.py").read_text(encoding="utf-8")),
        }
        fingerprint = json_digest(provenance)
        plan_path = root / "plan.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if plan.get("fingerprint") != fingerprint:
                raise ValueError("Pixel cache inputs changed. Use a new output directory.")
        else:
            if any(root.glob("*.npy")) or (root / "COMPLETE.json").exists():
                raise ValueError("Pixel files exist without plan.json. Use a new output directory.")
            write_json(plan_path, {"schema_version": PIXEL_SCHEMA_VERSION,
                                  "fingerprint": fingerprint, "provenance": provenance})
        if (root / "COMPLETE.json").exists():
            cached, metadata = load_pixel_cache(root, feature_cache_dir)
            cached._mmap.close()
            print(f"Verified completed pixel cache: {len(rows)} crops", flush=True)
            return metadata

        pixel_path, done_path = root / "pixels.npy", root / "completed_rows.npy"
        if pixel_path.exists() != done_path.exists():
            # Neither array has committed work if its companion never existed.
            for partial in (pixel_path, done_path):
                if partial.exists():
                    partial.unlink()
        _check_space(root, len(rows))

        def managed(array):
            mappings.callback(array._mmap.close)
            return array

        shape = (len(rows), *PIXEL_SHAPE)
        if pixel_path.exists():
            pixels = managed(np.load(pixel_path, mmap_mode="r+", allow_pickle=False))
            done = managed(np.load(done_path, mmap_mode="r+", allow_pickle=False))
            if pixels.shape != shape or pixels.dtype != np.uint8:
                raise ValueError("Partial pixel cache has an incompatible matrix")
            if done.shape != (len(rows),) or done.dtype != np.uint8 or np.any(done > 1):
                raise ValueError("Partial pixel cache has an incompatible completion bitmap")
        else:
            pixels = managed(np.lib.format.open_memmap(pixel_path, mode="w+", dtype=np.uint8, shape=shape))
            done = managed(np.lib.format.open_memmap(done_path, mode="w+", dtype=np.uint8, shape=(len(rows),)))
            done[:] = 0
            done.flush()
        resumed_rows = int(done.sum())
        pending_ids, pending_pixels = [], []
        decoded_images = 0
        last_report = started

        def commit():
            if not pending_ids:
                return
            pixels[pending_ids] = np.stack(pending_pixels)
            pixels.flush()
            done[pending_ids] = 1
            done.flush()
            pending_ids.clear()
            pending_pixels.clear()

        try:
            for name, indices in sorted(groups.items()):
                remaining = [index for index in indices if not done[index]]
                if not remaining:
                    continue
                with Image.open(io.BytesIO(archive.read(name))) as source_image:
                    with source_image.convert("RGB") as image:
                        decoded_images += 1
                        for index in remaining:
                            with crop_object(image, rows[index]["bbox"]) as crop:
                                array = resize_crop_pixels(crop)
                            if array.dtype != np.uint8 or array.shape != PIXEL_SHAPE:
                                raise ValueError(f"Invalid crop pixels for {name}")
                            pending_ids.append(index)
                            pending_pixels.append(array)
                            if len(pending_ids) >= batch_size:
                                commit()
                now = time.perf_counter()
                if now - last_report >= 10:
                    print(f"Pixel inputs {int(done.sum())}/{len(rows)}; "
                          f"decoded {decoded_images} images; {now - started:.1f}s this run", flush=True)
                    write_json(root / "progress.json", {
                        "complete": False, "completed_rows": int(done.sum()),
                        "total_rows": len(rows), "elapsed_seconds_this_run": now - started,
                    })
                    last_report = now
            commit()
        finally:
            pixels.flush()
            done.flush()
            write_json(root / "progress.json", {
                "complete": False, "completed_rows": int(done.sum()),
                "total_rows": len(rows), "elapsed_seconds_this_run": time.perf_counter() - started,
            })
        if not np.all(done == 1):
            raise RuntimeError("Not every pixel input completed")
        pixel_hash = sha256_file(pixel_path)
        metadata = {
            "schema_version": PIXEL_SCHEMA_VERSION, "purpose": "fine_tuning_pixel_inputs",
            "complete": True, "fingerprint": fingerprint, "pixels_sha256": pixel_hash,
            "feature_cache_fingerprint": feature_identity,
            "rows_count": len(rows), "rows_sha256": json_digest(rows),
            "shape": list(shape), "dtype": "uint8", "preprocess": PREPROCESS,
            "limited_cache": bool(source.get("limited_cache")),
            "provenance": provenance,
            "last_run": {"resumed_rows": resumed_rows, "decoded_images": decoded_images,
                         "seconds": time.perf_counter() - started, "batch_size": batch_size},
        }
        write_json(root / "metadata.json", metadata)
        write_json(root / "COMPLETE.json", {
            "schema_version": PIXEL_SCHEMA_VERSION, "metadata_sha256": sha256_file(root / "metadata.json"),
            "pixels_sha256": pixel_hash, "pixels_bytes": pixel_path.stat().st_size,
            "fingerprint": fingerprint,
        })
        write_json(root / "progress.json", {
            "complete": True, "completed_rows": len(rows), "total_rows": len(rows),
        })
        print(f"Completed {len(rows)} pixel inputs from {len(groups)} images: {root}", flush=True)
        return metadata

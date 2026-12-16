"""Standalone image preprocessing helpers for CanMV K230 (zero model coupling).

Each model runner selects the exact normalization contract it needs:
  - `preprocess_imagenet`: legacy ImageNet mean/std normalization (for `single` & `gru_dt`)
  - `preprocess_unit01`:   raw [0.0, 1.0] RGB tensor (for models with embedded Per-Crop Z-Score)
"""
import gc
import ulab.numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

try:
    import image as _canmv_image
    HAS_IMAGE = True
except Exception:
    HAS_IMAGE = False

FLOAT32 = np.float32 if hasattr(np, "float32") else getattr(np, "float")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_INV_STD = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)


def _load_rgb_crop_224(full_path, preserve_224=False):
    """Read image, resize shorter side to 232, center-crop to 224x224 RGB uint8."""
    if HAS_CV2:
        bgr = cv2.imread(full_path)
        if bgr is None:
            raise RuntimeError("读取图片失败: " + full_path)
        h, w = bgr.shape[0], bgr.shape[1]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        del bgr
        gc.collect()
    elif HAS_IMAGE:
        im = _canmv_image.Image(full_path).to_rgb888()
        h, w = im.height(), im.width()
        rgb = im.to_numpy_ref().copy()
        del im
        gc.collect()
    else:
        raise RuntimeError("板端缺少 cv2 / image 模块")

    if preserve_224 and h == 224 and w == 224:
        return rgb
    if h <= w:
        new_h = 232
        new_w = int(round(w * 232.0 / h))
    else:
        new_w = 232
        new_h = int(round(h * 232.0 / w))

    if HAS_CV2:
        resized = cv2.resize(rgb, (new_w, new_h))
        del rgb
        gc.collect()
    else:
        raise RuntimeError("需要 cv2.resize 支持 232 短边缩放")

    top = (new_h - 224) // 2
    left = (new_w - 224) // 2
    crop = resized[top : top + 224, left : left + 224, :].copy()
    del resized
    gc.collect()
    return crop


def _resolve_path(path_or_rel, base_dir=""):
    if path_or_rel.startswith("/") or not base_dir:
        return path_or_rel
    return base_dir.rstrip("/") + "/" + path_or_rel


def preprocess_frames(paths, mode="imagenet", base_dir=""):
    """Convert image files into NCHW float32 tensor [N, 3, 224, 224].

    mode:
      - "imagenet": (pixel / 255.0 - IMAGENET_MEAN) * IMAGENET_INV_STD
      - "unit01":   pixel / 255.0   (for models with in-graph Per-Crop Z-Score)
    """
    if mode not in ("imagenet", "unit01"):
        raise ValueError("不支持的预处理模式: " + str(mode))
    n = len(paths)
    plane_elems = 224 * 224
    flat = np.zeros((n * 3 * plane_elems,), dtype=FLOAT32)
    scale = 1.0 / 255.0

    for idx, p in enumerate(paths):
        full_path = _resolve_path(p, base_dir)
        crop = _load_rgb_crop_224(full_path, preserve_224=(mode == "unit01"))
        for c in range(3):
            plane_u8 = crop[:, :, c].copy().reshape((plane_elems,))
            ch = np.array(plane_u8, dtype=FLOAT32) * scale
            del plane_u8
            if mode == "imagenet":
                ch = (ch - IMAGENET_MEAN[c]) * IMAGENET_INV_STD[c]
            base = (idx * 3 + c) * plane_elems
            flat[base : base + plane_elems] = ch
            del ch
        del crop
        gc.collect()
    return flat.reshape((n, 3, 224, 224))


def preprocess_imagenet(paths, base_dir=""):
    return preprocess_frames(paths, mode="imagenet", base_dir=base_dir)


def preprocess_unit01(paths, base_dir=""):
    return preprocess_frames(paths, mode="unit01", base_dir=base_dir)

"""Zero-config dynamic model scanner & memory-safe hot switcher for CanMV K230.

Supports THREE ways to put models on the K230 SDCard (`/sdcard/embryo_demo/`):
1. Built-in `/sdcard/embryo_demo/single.kmodel` & `gru_dt.kmodel`
2. Bare `.kmodel` files dropped straight into `/sdcard/embryo_demo/models/*.kmodel`
   (NO JSON config required! Automatically probes `kpu.inputs_size()`:
    2 inputs -> `single` 1-frame contract, 3 inputs -> `gru_dt` 4-frame contract!)
3. Optional `/sdcard/embryo_demo/models/<id>/model_card.json` if custom title/notes are desired.
"""
import gc
import json
import math
import os
import time
import ulab.numpy as np
import nncase_runtime as nn

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

FLOAT32 = getattr(np, "float32", np.float)
CLASSES = ("NORMAL", "NODAL")
MEAN = (0.485, 0.456, 0.406)
INV_STD = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)


def _ticks():
    return time.ticks_ms() if hasattr(time, "ticks_ms") else int(time.time() * 1000)


def _diff_ms(t0):
    return time.ticks_diff(time.ticks_ms(), t0) if hasattr(time, "ticks_diff") else int(time.time() * 1000) - t0


def _exists(path):
    try:
        os.stat(path)
        return True
    except Exception:
        return False


def _is_dir(path):
    try:
        return (os.stat(path)[0] & 0x4000) != 0
    except Exception:
        return False


def _probe_kmodel(kmodel_path):
    """Inspect kmodel binary header for KPU/StackVM modules and probe input count."""
    quant_type = "float32"
    try:
        with open(kmodel_path, "rb") as f:
            head = f.read(256)
        if b"k230" in head:
            quant_type = "quantized_kpu"
    except Exception:
        pass
    kpu = nn.kpu()
    try:
        kpu.load_kmodel(kmodel_path)
        ins = kpu.inputs_size()
        outs = kpu.outputs_size()
    finally:
        del kpu
        nn.shrink_memory_pool()
        gc.collect()
    if outs != 1 or ins not in (2, 3):
        return None, quant_type
    return ("single" if ins == 2 else "gru_dt"), quant_type


class ModelManager:
    def __init__(self, demo_dir="/sdcard/embryo_demo", log_fn=None):
        self.demo_dir = demo_dir.rstrip("/")
        self.models_dir = self.demo_dir + "/models"
        self.log_fn = log_fn
        self.specs = {}
        self.active_id = None
        self.kpu = None
        if not _exists(self.models_dir):
            try:
                os.mkdir(self.models_dir)
            except Exception:
                pass
        self.scan()

    def log(self, message):
        text = str(message)
        if self.log_fn:
            self.log_fn(text)
        else:
            print("BOARD_LOG " + text)

    def scan(self):
        """Auto-discover all kmodels on SDCard (both bare `.kmodel` files and `model_card.json` folders)."""
        # Temporarily release active model if probing unknown bare kmodels is needed
        found = {}
        for builtin_id, title in (("single", "单帧 · MobileNetV2 + 时间"),
                                  ("gru_dt", "多帧 · MobileNetV2 + Δt-GRU")):
            p = self.demo_dir + "/" + builtin_id + ".kmodel"
            if _exists(p):
                found[builtin_id] = {
                    "id": builtin_id,
                    "title": title,
                    "input_contract": builtin_id,
                    "kmodel_path": p,
                    "kmodel_bytes": os.stat(p)[6],
                    "quant_type": "float32",
                    "notes": "板端基准模型",
                }

        # Also check extra `*.kmodel` placed directly in demo_dir (other than single.kmodel / gru_dt.kmodel)
        scan_roots = [self.demo_dir]
        if _exists(self.models_dir):
            scan_roots.append(self.models_dir)

        for folder_root in scan_roots:
            try:
                entries = sorted(os.listdir(folder_root))
            except Exception:
                continue
            for entry in entries:
                full = folder_root + "/" + entry
                if entry.endswith(".kmodel"):
                    stem = entry[:-7]
                    if stem in found:
                        continue
                    self.unload()
                    try:
                        contract, qtype = _probe_kmodel(full)
                        if contract:
                            found[stem] = {
                                "id": stem,
                                "title": "{} ({})".format(stem, "单帧" if contract == "single" else "四帧"),
                                "input_contract": contract,
                                "kmodel_path": full,
                                "kmodel_bytes": os.stat(full)[6],
                                "quant_type": qtype,
                                "notes": "K230 SD卡自动探测模型",
                            }
                    except Exception as exc:
                        self.log("跳过无法解析的 kmodel " + full + ": " + repr(exc))
                elif folder_root == self.models_dir and _is_dir(full):
                    card_file = full + "/model_card.json"
                    default_km = full + "/model.kmodel"
                    if _exists(card_file):
                        try:
                            card = json.loads(open(card_file).read())
                            mid = card.get("id", entry)
                            contract = card.get("input_contract")
                            km_rel = card.get("kmodel", "model.kmodel")
                            km_path = km_rel if km_rel.startswith("/") else (full + "/" + km_rel)
                            if _exists(km_path):
                                if contract not in ("single", "gru_dt"):
                                    self.unload()
                                    contract, auto_q = _probe_kmodel(km_path)
                                else:
                                    auto_q = "float32"
                                if contract in ("single", "gru_dt"):
                                    found[mid] = {
                                        "id": mid,
                                        "title": card.get("title", mid),
                                        "input_contract": contract,
                                        "kmodel_path": km_path,
                                        "kmodel_bytes": os.stat(km_path)[6],
                                        "quant_type": card.get("quant_type", auto_q),
                                        "notes": card.get("notes", "K230 板端模型卡"),
                                    }
                        except Exception as exc:
                            self.log("跳过无效 model_card " + full + ": " + repr(exc))
                    elif _exists(default_km) and entry not in found:
                        self.unload()
                        try:
                            contract, qtype = _probe_kmodel(default_km)
                            if contract:
                                found[entry] = {
                                    "id": entry,
                                    "title": "{} ({})".format(entry, "单帧" if contract == "single" else "四帧"),
                                    "input_contract": contract,
                                    "kmodel_path": default_km,
                                    "kmodel_bytes": os.stat(default_km)[6],
                                    "quant_type": qtype,
                                    "notes": "K230 SD卡文件夹自动探测",
                                }
                        except Exception as exc:
                            self.log("跳过无法解析的模型目录 " + full + ": " + repr(exc))

        self.specs = found
        if self.active_id and self.active_id not in self.specs:
            self.unload()
        self.log("板端扫描完成，发现 {} 个可用模型: {}".format(len(self.specs), list(self.specs.keys())))
        return self.specs

    def export_for_webui(self):
        out = []
        for mid, sp in self.specs.items():
            out.append({
                "id": mid,
                "title": sp["title"],
                "input_contract": sp["input_contract"],
                "kmodel_bytes": sp["kmodel_bytes"],
                "quant_type": sp["quant_type"],
                "notes": sp.get("notes", ""),
            })
        return out

    def unload(self):
        if self.kpu is not None:
            old = self.active_id
            del self.kpu
            self.kpu = None
            self.active_id = None
            nn.shrink_memory_pool()
            gc.collect()
            self.log("已卸载模型 {} | gc_free={}".format(old, gc.mem_free()))

    def switch(self, model_id):
        if model_id not in self.specs:
            self.scan()
        if model_id not in self.specs:
            raise ValueError("板端未找到模型: " + str(model_id))
        if self.active_id == model_id and self.kpu is not None:
            self.log("复用常驻内存模型 {} (0 ms)".format(model_id))
            return self.specs[model_id], 0
        self.unload()
        spec = self.specs[model_id]
        t0 = _ticks()
        kpu = nn.kpu()
        kpu.load_kmodel(spec["kmodel_path"])
        load_ms = _diff_ms(t0)
        self.kpu = kpu
        self.active_id = model_id
        self.log(
            "已加载模型 {} ({:.2f} MiB, {}) 耗时 {} ms | gc_free={}".format(
                model_id, spec["kmodel_bytes"] / 1048576.0, spec["input_contract"], load_ms, gc.mem_free()
            )
        )
        return spec, load_ms

    def preprocess_pngs(self, full_or_rel_paths):
        if not HAS_CV2:
            raise RuntimeError("板端缺少 cv2 模块")
        n = len(full_or_rel_paths)
        plane_elems = 224 * 224
        flat = np.zeros((n * 3 * plane_elems,), dtype=FLOAT32)
        for idx, rel in enumerate(full_or_rel_paths):
            full_path = rel if rel.startswith("/") else (self.demo_dir + "/" + rel)
            bgr = cv2.imread(full_path)
            if bgr is None:
                raise RuntimeError("读取图片失败: " + full_path)
            h, w = bgr.shape[0], bgr.shape[1]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            del bgr
            gc.collect()
            new_h, new_w = (232, int(round(w * 232.0 / h))) if h <= w else (int(round(h * 232.0 / w)), 232)
            resized = cv2.resize(rgb, (new_w, new_h))
            del rgb
            gc.collect()
            top, left = (new_h - 224) // 2, (new_w - 224) // 2
            crop = resized[top : top + 224, left : left + 224, :].copy()
            del resized
            gc.collect()
            for c in range(3):
                plane_u8 = crop[:, :, c].copy().reshape((plane_elems,))
                ch = (np.array(plane_u8, dtype=FLOAT32) * (1.0 / 255.0) - MEAN[c]) * INV_STD[c]
                del plane_u8
                base = (idx * 3 + c) * plane_elems
                flat[base : base + plane_elems] = ch
                del ch
            del crop
            gc.collect()
        return flat.reshape((n, 3, 224, 224))

    def infer(self, model_id, frame_paths, current_time_days, metadata_4x3=None):
        spec, load_ms = self.switch(model_id)
        contract = spec["input_contract"]
        use_paths = frame_paths[-1:] if contract == "single" else frame_paths
        if len(use_paths) != (1 if contract == "single" else 4):
            raise ValueError("帧数与模型契约不匹配: " + contract)

        self.log("开始图像预处理 ({} 帧)...".format(len(use_paths)))
        t_pre = _ticks()
        img_np = self.preprocess_pngs(use_paths)
        cur_np = np.array([float(current_time_days)], dtype=FLOAT32).reshape((1, 1))
        pre_ms = _diff_ms(t_pre)
        self.log("预处理完成 ({} ms)，开始执行 K230 模型推理...".format(pre_ms))

        t_inf = _ticks()
        self.kpu.set_input_tensor(0, nn.from_numpy(img_np))
        self.kpu.set_input_tensor(1, nn.from_numpy(cur_np))
        if contract == "gru_dt":
            if metadata_4x3 is None:
                raise ValueError("gru_dt 模型缺少 metadata_4x3")
            flat_meta = [float(v) for row in metadata_4x3 for v in row]
            meta_np = np.array(flat_meta, dtype=FLOAT32).reshape((1, 4, 3))
            self.kpu.set_input_tensor(2, nn.from_numpy(meta_np))
        self.kpu.run()
        out = self.kpu.get_output_tensor(0).to_numpy().reshape((2,))
        inf_ms = _diff_ms(t_inf)

        l0, l1 = float(out[0]), float(out[1])
        m = l0 if l0 >= l1 else l1
        p0, p1 = math.exp(l0 - m), math.exp(l1 - m)
        s = p0 + p1
        p0, p1 = p0 / s, p1 / s
        pred_idx = 1 if l1 >= l0 else 0

        del out, img_np, cur_np
        if contract == "gru_dt":
            del meta_np
        gc.collect()

        return {
            "model_id": model_id,
            "model_title": spec["title"],
            "input_contract": contract,
            "quant_type": spec["quant_type"],
            "kmodel_bytes": spec["kmodel_bytes"],
            "predicted_class": CLASSES[pred_idx],
            "scores": {"NORMAL": round(p0, 6), "NODAL": round(p1, 6)},
            "logits": [round(l0, 5), round(l1, 5)],
            "load_ms": load_ms,
            "preprocess_ms": pre_ms,
            "infer_ms": inf_ms,
            "gc_free_bytes": gc.mem_free(),
        }

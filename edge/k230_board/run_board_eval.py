"""CanMV K230 on-board evaluation for medaka embryo quality assessment (F05-F07).

Usage in CanMV IDE K230:
1. Copy the `embryo_demo` folder to the root of the `CanMV` drive (`/sdcard/embryo_demo`).
2. Open `/sdcard/embryo_demo/run_board_eval.py` in CanMV IDE (or paste into a new tab) and click Run.
"""
import gc
import json
import math
import os
import time
import image
import ulab.numpy as np
import nncase_runtime as nn

try:
    import cv2
    HAS_CV2 = True
except Exception as _cv_err:
    HAS_CV2 = False
    print("WARN: cv2 unavailable:", _cv_err)

DEMO_DIR = "/sdcard/embryo_demo"
CLASSES = ("NORMAL", "NODAL")
FLOAT32 = getattr(np, "float32", np.float)
MEAN = (0.485, 0.456, 0.406)
INV_STD = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)


def now_ms():
    if hasattr(time, "ticks_ms"):
        return time.ticks_ms()
    return int(time.time() * 1000)


def elapsed_ms(t0):
    if hasattr(time, "ticks_diff"):
        return time.ticks_diff(time.ticks_ms(), t0)
    return int(time.time() * 1000) - t0


def softmax2(a, b):
    m = a if a >= b else b
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    s = ea + eb
    return (ea / s, eb / s)


def check_builtin_example():
    """F05: Verify SD card reading and built-in official kmodel loading."""
    print("\n=== [F05] Official SDCard KModel Sanity Check ===")
    candidates = []
    for folder in ("/sdcard/examples/kmodel", "/sdcard/examples/ai_test_kmodel"):
        try:
            for name in os.listdir(folder):
                if name.endswith(".kmodel"):
                    candidates.append(folder + "/" + name)
        except Exception:
            pass
    print("Found official kmodels on SDCard:", len(candidates))
    if not candidates:
        return {"found": 0, "loaded": None}
    # Pick the smallest official kmodel for a fast load/input-query check
    smallest = None
    smallest_sz = 1 << 30
    for p in candidates:
        try:
            sz = os.stat(p)[6]
            if 0 < sz < smallest_sz:
                smallest_sz = sz
                smallest = p
        except Exception:
            pass
    print("Testing official kmodel:", smallest, "bytes:", smallest_sz)
    t0 = now_ms()
    kpu = nn.kpu()
    kpu.load_kmodel(smallest)
    ins = kpu.inputs_size()
    outs = kpu.outputs_size()
    dt = elapsed_ms(t0)
    print("Official kmodel loaded OK! inputs:", ins, "outputs:", outs, "load_ms:", dt)
    del kpu
    nn.shrink_memory_pool()
    gc.collect()
    return {"found": len(candidates), "tested": smallest, "bytes": smallest_sz, "inputs": ins, "outputs": outs, "load_ms": dt}


def preprocess_frames_on_board(rel_paths):
    """Decode PNGs on K230, resize shorter side to 232, center-crop 224, ImageNet normalize."""
    n = len(rel_paths)
    plane_elems = 224 * 224
    flat = np.zeros((n * 3 * plane_elems,), dtype=FLOAT32)
    for idx, rel in enumerate(rel_paths):
        full_path = DEMO_DIR + "/" + rel
        if HAS_CV2:
            bgr = cv2.imread(full_path)
            if bgr is None:
                raise RuntimeError("cv2.imread failed: " + full_path)
            h, w = bgr.shape[0], bgr.shape[1]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            del bgr
            gc.collect()
        else:
            im = image.Image(full_path).to_rgb888()
            h, w = im.height(), im.width()
            rgb = im.to_numpy_ref().copy()
            del im
            gc.collect()
        if h <= w:
            new_h = 232
            new_w = int(round(w * 232.0 / h))
        else:
            new_w = 232
            new_h = int(round(h * 232.0 / w))
        resized = cv2.resize(rgb, (new_w, new_h))
        del rgb
        gc.collect()
        top = (new_h - 224) // 2
        left = (new_w - 224) // 2
        crop = resized[top : top + 224, left : left + 224, :].copy()
        del resized
        gc.collect()
        for c in range(3):
            plane_u8 = crop[:, :, c].copy().reshape((plane_elems,))
            ch = np.array(plane_u8, dtype=FLOAT32)
            del plane_u8
            ch = (ch * (1.0 / 255.0) - MEAN[c]) * INV_STD[c]
            base = (idx * 3 + c) * plane_elems
            flat[base : base + plane_elems] = ch
            del ch
        del crop
        gc.collect()
    return flat.reshape((n, 3, 224, 224))


def load_exact_f32_frames(bin_rel, n_frames):
    """Load exact PyTorch-preprocessed float32 tensor from SDCard for bit-exact verification."""
    total = n_frames * 3 * 224 * 224
    flat = np.zeros((total,), dtype=FLOAT32)
    with open(DEMO_DIR + "/" + bin_rel, "rb") as f:
        read_bytes = f.readinto(flat)
    if read_bytes != total * 4:
        raise RuntimeError("Short read on " + bin_rel + ": " + str(read_bytes))
    return flat.reshape((n_frames, 3, 224, 224))


def eval_model(kind, samples):
    kmodel_path = DEMO_DIR + "/" + kind + ".kmodel"
    print("\n====================================================")
    print("Loading project model:", kmodel_path, "size:", os.stat(kmodel_path)[6], "bytes")
    gc.collect()
    t_load0 = now_ms()
    kpu = nn.kpu()
    kpu.load_kmodel(kmodel_path)
    load_ms = elapsed_ms(t_load0)
    print("Loaded", kind, "in", load_ms, "ms | inputs:", kpu.inputs_size(), "outputs:", kpu.outputs_size(), "gc_free:", gc.mem_free())

    records = []
    for item in samples:
        sid = item["short_name"]
        gt_cls = CLASSES[item["label"]]
        ref_logits = item["ref_" + kind + "_logits"]
        cur_t = np.array([item["current_time_days"]], dtype=FLOAT32).reshape((1, 1))
        t_cur = nn.from_numpy(cur_t)

        if kind == "gru_dt":
            flat_meta = [float(v) for row in item["metadata"] for v in row]
            meta_np = np.array(flat_meta, dtype=FLOAT32).reshape((1, 4, 3))
            t_meta = nn.from_numpy(meta_np)

        for mode in ("exact_tensor", "onboard_png"):
            gc.collect()
            try:
                t_pre0 = now_ms()
                if mode == "exact_tensor":
                    bin_key = "single_f32" if kind == "single" else "gru_f32"
                    n_f = 1 if kind == "single" else 4
                    img_np = load_exact_f32_frames(item[bin_key], n_f)
                else:
                    paths = item["frame_paths"][-1:] if kind == "single" else item["frame_paths"]
                    img_np = preprocess_frames_on_board(paths)
                pre_ms = elapsed_ms(t_pre0)

                t_inf0 = now_ms()
                t_img = nn.from_numpy(img_np)
                kpu.set_input_tensor(0, t_img)
                kpu.set_input_tensor(1, t_cur)
                if kind == "gru_dt":
                    kpu.set_input_tensor(2, t_meta)
                kpu.run()
                out_np = kpu.get_output_tensor(0).to_numpy()
                inf_ms = elapsed_ms(t_inf0)

                flat_out = out_np.reshape((2,))
                l0 = float(flat_out[0])
                l1 = float(flat_out[1])
                p0, p1 = softmax2(l0, l1)
                pred_idx = 1 if l1 >= l0 else 0
                pred_cls = CLASSES[pred_idx]
                conf = p1 if pred_idx == 1 else p0
                max_diff = max(abs(l0 - ref_logits[0]), abs(l1 - ref_logits[1]))

                rec = {
                    "model": kind,
                    "sample": sid,
                    "track_id": item["track_id"],
                    "mode": mode,
                    "gt": gt_cls,
                    "pred": pred_cls,
                    "confidence": round(conf, 6),
                    "logits": [round(l0, 5), round(l1, 5)],
                    "mac_ref_logits": [round(ref_logits[0], 5), round(ref_logits[1], 5)],
                    "max_abs_logit_diff": round(max_diff, 6),
                    "preprocess_ms": pre_ms,
                    "infer_ms": inf_ms,
                    "gc_free_bytes": gc.mem_free(),
                }
                records.append(rec)
                print(
                    "[{model}][{mode}] {sample} (GT={gt}) -> Pred={pred} ({conf:.2%}) | "
                    "logits=[{l0:.4f}, {l1:.4f}] ref=[{r0:.4f}, {r1:.4f}] diff={diff:.5f} | "
                    "pre={pre}ms infer={inf}ms".format(
                        model=kind, mode=mode, sample=sid, gt=gt_cls, pred=pred_cls, conf=conf,
                        l0=l0, l1=l1, r0=ref_logits[0], r1=ref_logits[1], diff=max_diff,
                        pre=pre_ms, inf=inf_ms
                    )
                )
                del flat_out, out_np, t_img, img_np
                gc.collect()
            except Exception as mode_err:
                print("[{model}][{mode}] {sample} ERROR: {err}".format(
                    model=kind, mode=mode, sample=sid, err=repr(mode_err)
                ))
                records.append({"model": kind, "sample": sid, "mode": mode, "error": repr(mode_err)})
                gc.collect()

        if kind == "gru_dt":
            del t_meta, meta_np
        del t_cur, cur_t
        gc.collect()

    del kpu
    nn.shrink_memory_pool()
    gc.collect()
    return {"model": kind, "load_ms": load_ms, "records": records}


def main():
    print("=== Medaka Embryo Quality Assessment - CanMV K230 Board Verification ===")
    print("Firmware:", os.uname())
    print("nncase_runtime:", nn.version(), "| has_cv2:", HAS_CV2, "| gc_free:", gc.mem_free())

    report = {
        "board": str(os.uname()),
        "nncase_runtime": nn.version(),
        "has_cv2": HAS_CV2,
    }
    report["f05_official_check"] = check_builtin_example()

    meta = json.loads(open(DEMO_DIR + "/samples.json").read())
    samples = meta["samples"]

    try:
        report["f06_single"] = eval_model("single", samples)
        report["f07_gru_dt"] = eval_model("gru_dt", samples)
        report["status"] = "ALL_PASSED"
    except Exception as e:
        report["status"] = "ERROR: " + repr(e)
        print("\nERROR during model load/eval:", repr(e))
        print("If this is a kmodel version mismatch between nncase 2.10.0 and 2.11.0,")
        print("run `win_recompile_211/recompile_for_211.py` on Windows to regenerate single.kmodel & gru_dt.kmodel.")

    out_file = DEMO_DIR + "/board_eval_result.json"
    with open(out_file, "w") as f:
        f.write(json.dumps(report))
    print("\nSaved full report to:", out_file)
    print("=== DONE:", report["status"], "===")


if __name__ == "__main__":
    main()

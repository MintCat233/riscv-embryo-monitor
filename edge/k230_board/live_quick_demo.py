"""30-second stage & video quick demo for CanMV K230 (F08).

Runs 1 real medaka embryo PNG (`nodal_210519_C001_1` or `normal_210519_A001_1`)
end-to-end on CanMV K230 in ~29.5 seconds so a 30-60s uncut video captures the
entire flow from click-to-result.
"""
import gc
import json
import math
import os
import time
import cv2
import ulab.numpy as np
import nncase_runtime as nn

DEMO_DIR = "/sdcard/embryo_demo"
CLASSES = ("NORMAL", "NODAL")
FLOAT32 = getattr(np, "float32", np.float)
MEAN = (0.485, 0.456, 0.406)
INV_STD = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)

# Change SAMPLE_INDEX to 0 for NORMAL (`210519_Normal/A001/1`) or 1 for NODAL (`210519_Nodal/C001/1`)
SAMPLE_INDEX = 1


def ticks():
    return time.ticks_ms() if hasattr(time, "ticks_ms") else int(time.time() * 1000)


def diff_ms(t0):
    return time.ticks_diff(time.ticks_ms(), t0) if hasattr(time, "ticks_diff") else int(time.time() * 1000) - t0


def main():
    gc.collect()
    print("==========================================================")
    print("  RISC-V K230 Medaka Embryo Quality On-Board Live Demo")
    print("  Board:", os.uname()[4], "| Firmware:", os.uname()[2], "| nncase:", nn.version())
    print("==========================================================")

    meta = json.loads(open(DEMO_DIR + "/samples.json").read())
    item = meta["samples"][SAMPLE_INDEX]
    img_rel = item["frame_paths"][-1]
    img_path = DEMO_DIR + "/" + img_rel
    print("[1/3] Reading SDCard sample:", item["track_id"], "| File:", img_rel)

    t0 = ticks()
    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    del bgr
    resized = cv2.resize(rgb, (232, 232))
    del rgb
    crop = resized[4:228, 4:228, :].copy()
    del resized
    flat = np.zeros((3 * 224 * 224,), dtype=FLOAT32)
    for c in range(3):
        ch = np.array(crop[:, :, c].copy().reshape((224 * 224,)), dtype=FLOAT32)
        flat[c * 50176 : (c + 1) * 50176] = (ch * (1.0 / 255.0) - MEAN[c]) * INV_STD[c]
        del ch
    del crop
    gc.collect()
    img_np = flat.reshape((1, 3, 224, 224))
    cur_t = np.array([item["current_time_days"]], dtype=FLOAT32).reshape((1, 1))
    pre_ms = diff_ms(t0)
    print("      Preprocessed 224x224 RGB tensor in", pre_ms, "ms")

    t1 = ticks()
    kpu = nn.kpu()
    kpu.load_kmodel(DEMO_DIR + "/single.kmodel")
    load_ms = diff_ms(t1)
    print("[2/3] Loaded single.kmodel (8.44 MiB) in", load_ms, "ms | Running K230 inference...")

    t2 = ticks()
    kpu.set_input_tensor(0, nn.from_numpy(img_np))
    kpu.set_input_tensor(1, nn.from_numpy(cur_t))
    kpu.run()
    out = kpu.get_output_tensor(0).to_numpy().reshape((2,))
    inf_ms = diff_ms(t2)

    l0, l1 = float(out[0]), float(out[1])
    m = l0 if l0 >= l1 else l1
    p0, p1 = math.exp(l0 - m), math.exp(l1 - m)
    s = p0 + p1
    p0, p1 = p0 / s, p1 / s
    pred_idx = 1 if l1 >= l0 else 0

    print("==========================================================")
    print("[3/3] K230 On-Board Inference Result:")
    print("      Embryo Track :", item["track_id"])
    print("      Ground Truth :", CLASSES[item["label"]])
    print("      Prediction   :", CLASSES[pred_idx], "({:.2%})".format(p1 if pred_idx else p0))
    print("      Board Logits : [{:.4f}, {:.4f}]".format(l0, l1))
    print("      Mac Reference: [{:.4f}, {:.4f}]".format(item["ref_single_logits"][0], item["ref_single_logits"][1]))
    print("      Latency      : preprocess={} ms | load={} ms | infer={} ms".format(pre_ms, load_ms, inf_ms))
    print("==========================================================")

    del kpu
    nn.shrink_memory_pool()
    gc.collect()


if __name__ == "__main__":
    main()

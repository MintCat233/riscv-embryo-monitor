"""30-second stage & video quick demo for CanMV K230 (decoupled ModelManager edition).

Default runs `v2_mobilenet_distilled` in 1-frame fast streaming mode (~29s on K230)
on the classic A-row challenge embryo `Nodal/210423_Nodal_40_20_10_5uM/A001/1`
(which legacy `gru_dt` misclassified, while the de-shortcut split model predicts NODAL).

You can switch `MODEL_ID` to "single", "gru_dt", or "v2_mobilenet_distilled"
and `SAMPLE_INDEX` to 0 (Normal 210519/A001), 1 (Nodal 210519/C001), or 2 (Nodal 210423/A001).
"""
import gc
import json
import os
import sys
import nncase_runtime as nn

DEMO_DIR = "/sdcard/embryo_demo"
if DEMO_DIR not in sys.path:
    sys.path.append(DEMO_DIR)

from model_manager import ModelManager

CLASSES = ("NORMAL", "NODAL")

# Default: showcase A001 challenge embryo with the new de-shortcut split model (~29s)
MODEL_ID = "v2_mobilenet_distilled"
SAMPLE_INDEX = 2          # 0: Normal 210519/A001 | 1: Nodal 210519/C001 | 2: Nodal 210423/A001
STEP_MODE = "single_last" # "single_last" (~29s) or "auto" (4 frames)


def _ref_logits(item, model_id, step_mode):
    if model_id == "single":
        return item.get("ref_single_logits")
    if model_id == "gru_dt":
        return item.get("ref_gru_dt_logits")
    if model_id == "v2_mobilenet_distilled":
        if step_mode == "single_last":
            return item.get("ref_v2_stream_1step_logits")
        return item.get("ref_v2_stream_4step_logits")
    return None


def main():
    gc.collect()
    print("==========================================================")
    print("  RISC-V K230 Medaka Embryo Quality On-Board Live Demo")
    print("  Board:", os.uname()[4], "| Firmware:", os.uname()[2], "| nncase:", nn.version())
    print("==========================================================")

    meta = json.loads(open(DEMO_DIR + "/samples.json").read())
    item = meta["samples"][SAMPLE_INDEX]
    mgr = ModelManager(DEMO_DIR)

    model_id = MODEL_ID
    if model_id not in mgr.specs:
        model_id = "single" if "single" in mgr.specs else list(mgr.specs.keys())[0]

    print("[1/2] Selected Sample:", item["track_id"], "| Ground Truth:", CLASSES[item["label"]])
    print("      Selected Model :", model_id, "| Runner:", mgr.specs[model_id]["runner"])

    req = {
        "frame_paths": item["frame_paths"],
        "frame_keys": item["frame_paths"],
        "current_time_days": item["current_time_days"],
        "metadata": item.get("metadata_4x3"),
        "track_id": item["track_id"],
        "step_mode": STEP_MODE,
        "keep_state": False,
    }
    res = mgr.infer(model_id, req)
    ref = _ref_logits(item, model_id, STEP_MODE)
    pred = res["predicted_class"]
    prob = res["scores"][pred]

    print("==========================================================")
    print("[2/2] K230 On-Board Inference Result:")
    print("      Embryo Track :", item["track_id"])
    print("      Ground Truth :", CLASSES[item["label"]])
    print("      Prediction   :", pred, "({:.2%})".format(prob))
    print("      Board Logits : [{:.4f}, {:.4f}]".format(res["logits"][0], res["logits"][1]))
    if ref:
        diff = max(abs(res["logits"][0] - ref[0]), abs(res["logits"][1] - ref[1]))
        print("      Ref Logits   : [{:.4f}, {:.4f}] (max_diff={:.5f})".format(ref[0], ref[1], diff))
    print(
        "      Latency      : load={} ms | preprocess={} ms | infer={} ms | gc_free={}".format(
            res["load_ms"], res["preprocess_ms"], res["infer_ms"], res["gc_free_bytes"]
        )
    )
    print("==========================================================")
    mgr.unload()


if __name__ == "__main__":
    main()

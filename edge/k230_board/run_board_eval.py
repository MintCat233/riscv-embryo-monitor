"""CanMV K230 on-board batch evaluation across all installed models (decoupled edition).

Usage in CanMV IDE K230:
  1. Copy `embryo_demo` to the root of the CanMV SD card (`/sdcard/embryo_demo`).
  2. Run `/sdcard/embryo_demo/run_board_eval.py`.

Evaluates all discovered models (`single`, `gru_dt`, `v2_mobilenet_distilled`) via the
unified `ModelManager` interface on the 3 official test demo tracks and writes a full
JSON report to `/sdcard/embryo_demo/board_eval_result.json`.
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

# Set RUN_MODELS to e.g. ["v2_mobilenet_distilled"] if you only want to benchmark the new model quickly.
RUN_MODELS = ["single", "v2_mobilenet_distilled", "multimodal_mobilenet_v2_distilled", "gru_dt"]


def _ref_for(item, model_id, step_mode="auto"):
    if model_id == "single":
        return item.get("ref_single_logits")
    if model_id == "gru_dt":
        return item.get("ref_gru_dt_logits")
    if model_id == "v2_mobilenet_distilled":
        if step_mode == "single_last":
            return item.get("ref_v2_stream_1step_logits")
        return item.get("ref_v2_stream_4step_logits")
    return None


def eval_model(mgr, samples, model_id, step_mode="auto"):
    if model_id not in mgr.specs:
        print("SKIP missing model on SDCard:", model_id)
        return None
    spec = mgr.specs[model_id]
    print("\n================ [EVAL] {} (runner={}) ================".format(model_id, spec["runner"]))
    rows = []
    for item in samples:
        req = {
            "frame_paths": item["frame_paths"],
            "frame_keys": item["frame_paths"],
            "current_time_days": item["current_time_days"],
            "metadata": item.get("metadata_4x3"),
            "track_id": item["track_id"],
            "step_mode": step_mode,
            "keep_state": False,
        }
        res = mgr.infer(model_id, req)
        ref = _ref_for(item, model_id, step_mode=step_mode)
        max_diff = None
        if ref:
            max_diff = round(max(abs(res["logits"][0] - ref[0]), abs(res["logits"][1] - ref[1])), 5)
        gt = CLASSES[item["label"]]
        ok = res["predicted_class"] == gt
        mm = res.get("multimodal")
        if mm:
            ref_s = item.get("ref_mm_1step_stage_h") if step_mode == "single_last" else item.get("ref_mm_4step_stage_h")
            s_diff = round(abs(mm["stage_vis_h"] - ref_s), 4) if ref_s is not None else None
            print(
                "  {} | stage_vis={:.3f}h (ref={} diff={}) | s_env@28C={:.2f}h | cos_dist={} | pre={}ms inf={}ms".format(
                    item["track_id"],
                    mm["stage_vis_h"],
                    ref_s,
                    s_diff,
                    mm["stage_env_h"],
                    mm["proto_cos_dist"],
                    res["preprocess_ms"],
                    res["infer_ms"],
                )
            )
            rows.append({
                "track_id": item["track_id"],
                "ground_truth": gt,
                "correct": True,
                "multimodal": mm,
                "ref_stage_h": ref_s,
                "stage_abs_diff": s_diff,
                "load_ms": res["load_ms"],
                "preprocess_ms": res["preprocess_ms"],
                "infer_ms": res["infer_ms"],
                "gc_free_bytes": res["gc_free_bytes"],
                "feature_cache_hits": res.get("feature_cache_hits"),
                "matched_well_baseline": res.get("matched_well_baseline"),
            })
            continue
        print(
            "  {} | gt={} pred={} ({}) | logits={} | ref={} diff={} | pre={}ms inf={}ms".format(
                item["track_id"],
                gt,
                res["predicted_class"],
                "OK" if ok else "MISS",
                res["logits"],
                ref,
                max_diff,
                res["preprocess_ms"],
                res["infer_ms"],
            )
        )
        rows.append({
            "track_id": item["track_id"],
            "ground_truth": gt,
            "predicted_class": res["predicted_class"],
            "correct": ok,
            "scores": res["scores"],
            "logits": res["logits"],
            "ref_logits": ref,
            "max_abs_diff": max_diff,
            "load_ms": res["load_ms"],
            "preprocess_ms": res["preprocess_ms"],
            "infer_ms": res["infer_ms"],
            "gc_free_bytes": res["gc_free_bytes"],
            "feature_cache_hits": res.get("feature_cache_hits"),
            "matched_well_baseline": res.get("matched_well_baseline"),
        })
    mgr.unload()
    return {
        "model_id": model_id,
        "runner": spec["runner"],
        "step_mode": step_mode,
        "kmodel_bytes": spec["kmodel_bytes"],
        "quant_type": spec["quant_type"],
        "correct_count": sum(1 for r in rows if r["correct"]),
        "total_count": len(rows),
        "samples": rows,
    }


def main():
    gc.collect()
    uname = os.uname()
    print("==========================================================")
    print("  CanMV K230 Multi-Model Unified On-Board Evaluation")
    print("  Board:", uname[4], "| Firmware:", uname[2], "| nncase:", nn.version())
    print("==========================================================")

    samples = json.loads(open(DEMO_DIR + "/samples.json").read())["samples"]
    mgr = ModelManager(DEMO_DIR)

    report = {
        "board_name": uname[4],
        "firmware": uname[2],
        "nncase": nn.version(),
        "discovered_models": list(mgr.specs.keys()),
        "evaluations": {},
    }

    for mid in RUN_MODELS:
        if mid in ("v2_mobilenet_distilled", "multimodal_mobilenet_v2_distilled"):
            r1 = eval_model(mgr, samples, mid, step_mode="single_last")
            if r1:
                report["evaluations"][mid + "_1step"] = r1
            r4 = eval_model(mgr, samples, mid, step_mode="auto")
            if r4:
                report["evaluations"][mid + "_4step"] = r4
        else:
            r = eval_model(mgr, samples, mid, step_mode="auto")
            if r:
                report["evaluations"][mid] = r

    out_path = DEMO_DIR + "/board_eval_result.json"
    with open(out_path, "w") as f:
        f.write(json.dumps(report))
    print("\nSaved full board evaluation report to:", out_path)


if __name__ == "__main__":
    main()

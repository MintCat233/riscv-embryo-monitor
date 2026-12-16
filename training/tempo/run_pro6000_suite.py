#!/usr/bin/env python3
"""
Master Orchestrator for the PRO 6000 (96GB, CUDA 13.0, PyTorch 2.12.1+cu130)
10-Temperature Multimodal Medaka Training, Ablation, Distillation & K230 Export Suite.

Usage examples:
  # Full 10-fold LOTO + 5-fold ablations + ConvNeXt-Tiny KD + K230 ONNX (2 parallel GPU workers):
  python3 run_pro6000_suite.py --cache-dir ../../data/tempo --out-dir ../../runs/pro6000 --mode 10fold --workers 2

  # Fast 5-fold representative LOTO (18, 21, 26, 31, 36 C):
  python3 run_pro6000_suite.py --cache-dir ../../data/tempo --out-dir ../../runs/pro6000 --mode 5fold --workers 2

  # End-to-end M4 real-data smoke test (1 fold x 1 epoch across main, ablations, early_concat, teacher->student KD, ONNX):
  python3 run_pro6000_suite.py --cache-dir ~/medaka_temp_pilot/pro6000_smoke_cache --out-dir ~/medaka_temp_pilot/pro6000_smoke_out --mode smoke --workers 1
"""
import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import continuous_calibration as continuous
from config import ALL_TEMPS, REP5_TEMPS, ExperimentConfig, temp_to_tag
from export_k230_onnx import export_k230_bundle
from train_fold import (ALERT_RULE_SPEC, EVAL_PROTOCOL_VERSION, build_protocol_signature,
                        verify_existing_fold_result)

ABLATION_EXPS: List[str] = [
    "no_zscore_no_aug",
    "zscore_aug_no_earlysub",
    "no_anti_step_warp",
    "early_concat_shortcut",
    "single_frame_no_gru",
    "ours_self_calibrated",
]


def _run_job_subprocess(job: dict) -> dict:
    """Execute one train_fold.py job in an isolated subprocess (enables --workers 2 on 96GB PRO 6000)."""
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / "fold_result.json"
    if result_json.exists():
        existing = json.loads(result_json.read_text(encoding="utf-8"))
        ok_proto = (
            existing.get("protocol_version") == EVAL_PROTOCOL_VERSION
            and existing.get("exp_name") == job["preset"]
            and abs(float(existing.get("test_temp_c", -999.0)) - float(job["test_temp"])) < 1e-4
            and existing.get("alert_rule_spec") == ALERT_RULE_SPEC
            and bool(existing.get("data_fingerprint"))
            and bool(existing.get("protocol_fingerprint"))
            and continuous.complete(existing)
        )
        if not ok_proto:
            raise RuntimeError(
                f"Job {job['job_id']} found historical/incompatible fold_result.json at {result_json} "
                f"(existing protocol_version={existing.get('protocol_version')!r}, expected={EVAL_PROTOCOL_VERSION!r}). "
                "Old-protocol results are NEVER skipped or overwritten. Please pass a NEW independent --out-dir."
            )
        # The child verifies the actual cache and complete training config before skipping.

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "train_fold.py"),
        "--cache-dir", str(job["cache_dir"]),
        "--out-dir", str(out_dir),
        "--preset", job["preset"],
        "--test-temp", str(job["test_temp"]),
        "--device", str(job.get("device", "auto")),
    ]
    if job.get("teacher_fold_dir"):
        cmd.extend(["--teacher-fold-dir", str(job["teacher_fold_dir"])])
    if job.get("preload_ram"):
        cmd.append("--preload-ram")
    if job.get("force"):
        cmd.append("--force")
    if job.get("extra_args"):
        cmd.extend(job["extra_args"])

    log_path = out_dir / ("resume.log" if result_json.exists() else "train.log")
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    wall_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(
            f"Job {job['job_id']} FAILED (rc={proc.returncode}, {wall_s}s). Tail of {log_path}:\n"
            + "\n".join(tail)
        )
    status = "skipped_verified_resume" if "[RESUME VERIFIED]" in log_path.read_text() else "done"
    return {"job_id": job["job_id"], "status": status, "wall_s": wall_s, "out_dir": str(out_dir)}


def run_job_batch(jobs: List[dict], workers: int, stage_title: str) -> List[dict]:
    if not jobs:
        return []
    print(f"\n================ STAGE: {stage_title} ({len(jobs)} jobs, workers={workers}) ================", flush=True)
    results = []
    if workers <= 1:
        for idx, j in enumerate(jobs, 1):
            print(f"[{stage_title} {idx}/{len(jobs)}] Starting {j['job_id']} ...", flush=True)
            r = _run_job_subprocess(j)
            print(f"[{stage_title} {idx}/{len(jobs)}] Finished {j['job_id']} -> {r['status']} ({r['wall_s']}s)", flush=True)
            results.append(r)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_run_job_subprocess, j): j for j in jobs}
            done_cnt = 0
            for fut in concurrent.futures.as_completed(fut_map):
                done_cnt += 1
                r = fut.result()
                print(f"[{stage_title} {done_cnt}/{len(jobs)}] Finished {r['job_id']} -> {r['status']} ({r['wall_s']}s)", flush=True)
                results.append(r)
    return results


def _mean_std(vals: List[float]) -> dict:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean)), 4),
        "n": len(clean),
    }


def aggregate_suite(out_dir: Path, onnx_cards: List[dict]) -> dict:
    """Aggregate all completed fold_result.json files into suite_summary.json & SUITE_REPORT.md."""
    exp_dirs = sorted([p for p in out_dir.iterdir() if p.is_dir() and p.name != "k230_onnx_exports"])
    summary_by_exp: Dict[str, dict] = {}
    suite_data_fp = None

    for ed in exp_dirs:
        fold_files = sorted(ed.glob("holdout_*/fold_result.json"))
        if not fold_files:
            continue
        folds = []
        temps = set()
        for path in fold_files:
            f = json.loads(path.read_text())
            if f.get("protocol_version") != EVAL_PROTOCOL_VERSION or not continuous.complete(f):
                raise ValueError(f"Incompatible or incomplete fold: {path}")
            cfg = ExperimentConfig(**f["config"])
            temp = float(f["test_temp_c"])
            if (cfg.exp_name != ed.name or temp in temps
                    or path.parent.name != f"holdout_{temp_to_tag(temp)}C"):
                raise ValueError(f"Misplaced or duplicate fold: {path}")
            temps.add(temp)
            if suite_data_fp is None:
                suite_data_fp = f["data_fingerprint"]
            if folds and f["config"] != folds[0]["config"]:
                raise ValueError(f"Different training configurations under {ed}")
            sig = build_protocol_signature(cfg, temp, suite_data_fp, f["members"], f["teacher_sha256"])
            folds.append(verify_existing_fold_result(path, sig))
        primary_br = folds[0]["config"]["thermal_branch"]

        per_fold_compact = {}
        maes_primary, maes_eat, maes_notemp, maes_spline, maes_oracle = [], [], [], [], []
        fars_2h, emb_fars_2h = [], []
        auc_arr6, auc_del05, auc_tm4, auc_morph_proto, auc_morph_dual = [], [], [], [], []

        for fr in folds:
            t_key = f"{fr['test_temp_c']:.1f}C"
            nf = fr["normal_eval_full"]
            st = fr["anomaly_stress_suite"]
            m_p = nf[primary_br]
            m_e = nf["eat_linear"]
            m_n = nf["no_temp"]
            m_s = nf["mlp_spline"]
            m_o = nf["species_oracle_ref"]

            maes_primary.append(m_p["mae_h"])
            maes_eat.append(m_e["mae_h"])
            maes_notemp.append(m_n["mae_h"])
            maes_spline.append(m_s["mae_h"])
            maes_oracle.append(m_o["mae_h"])
            fars_2h.append(m_p["frame_far_gt_2_0h_pct"])
            emb_fars_2h.append(m_p["embryo_far_consec3_gt_2_0h_pct"])

            a6 = st["arrest_6h"][primary_br].get("frame_auc_raw")
            d5 = st["delay_0.5x"][primary_br].get("frame_auc_raw")
            tm4 = st["temp_mismatch_plus4"][primary_br].get("frame_auc_raw")
            mp = st["morph_perturb_track2"][primary_br].get("frame_auc_proto_track2")
            md = st["morph_perturb_track2"][primary_br].get("frame_auc_dual_track")
            auc_arr6.append(a6)
            auc_del05.append(d5)
            auc_tm4.append(tm4)
            auc_morph_proto.append(mp)
            auc_morph_dual.append(md)

            per_fold_compact[t_key] = {
                "mae_primary_h": m_p["mae_h"],
                "bias_primary_h": m_p["signed_bias_h"],
                "mae_eat_h": m_e["mae_h"],
                "mae_no_temp_h": m_n["mae_h"],
                "mae_oracle_h": m_o["mae_h"],
                "frame_far_gt_2h_pct": m_p["frame_far_gt_2_0h_pct"],
                "arrest_6h_frame_auc": a6,
                "arrest_6h_emb_auc": st["arrest_6h"][primary_br].get("embryo_auc_raw"),
                "delay_0_5x_frame_auc": d5,
                "temp_mismatch_plus4_frame_auc": tm4,
                "morph_track2_proto_auc": mp,
                "morph_dual_auc": md,
                "alarm_audit": fr["continuous_alarm"]["status"],
                "continuous_test": fr["continuous_test"],
                "fold_wall_s": fr["fold_wall_s"],
            }

        summary_by_exp[ed.name] = {
            "n_folds": len(folds),
            "primary_thermal_branch": primary_br,
            "aggregate": {
                "mae_primary_h": _mean_std(maes_primary),
                "mae_eat_h": _mean_std(maes_eat),
                "mae_no_temp_h": _mean_std(maes_notemp),
                "mae_mlp_spline_h": _mean_std(maes_spline),
                "mae_oracle_ref_h": _mean_std(maes_oracle),
                "frame_far_gt_2h_pct": _mean_std(fars_2h),
                "embryo_far_consec3_2h_pct": _mean_std(emb_fars_2h),
                "arrest_6h_frame_auc": _mean_std(auc_arr6),
                "delay_0_5x_frame_auc": _mean_std(auc_del05),
                "temp_mismatch_plus4_frame_auc": _mean_std(auc_tm4),
                "morph_track2_proto_auc": _mean_std(auc_morph_proto),
                "morph_dual_auc": _mean_std(auc_morph_dual),
            },
            "per_fold": per_fold_compact,
        }

    suite_summary = {
        "out_dir": str(out_dir),
        "experiments": summary_by_exp,
        "onnx_exports": [
            {
                "id": c["id"],
                "cnn_mb": c["onnx_files"]["cnn_stage"]["size_mb"],
                "head_mb": c["onnx_files"]["gru_temp_head_stream"]["size_mb"],
                "max_overall_diff": c["numerical_parity"]["max_overall_diff"],
                "passed": c["numerical_parity"]["passed"],
            }
            for c in onnx_cards
        ],
    }
    (out_dir / "suite_summary.json").write_text(json.dumps(suite_summary, indent=2, ensure_ascii=False))

    # Write clean Markdown report
    lines = [
        "# PRO 6000 Multimodal Medaka Suite Summary",
        "",
        "| Experiment | Folds | MAE (Sharpe-Sch.) | MAE (EAT-Lin) | MAE (NoTemp) | FAR>2h | Arrest-6h AUC | Delay-0.5x AUC | Temp+4C AUC | Morph-T2 AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ename, info in summary_by_exp.items():
        ag = info["aggregate"]
        def fmt(d):
            return "-" if d["mean"] is None else f"{d['mean']:.3f} ± {d['std']:.3f}"
        lines.append(
            f"| `{ename}` | {info['n_folds']} | {fmt(ag['mae_primary_h'])} | {fmt(ag['mae_eat_h'])} | "
            f"{fmt(ag['mae_no_temp_h'])} | {fmt(ag['frame_far_gt_2h_pct'])} | {fmt(ag['arrest_6h_frame_auc'])} | "
            f"{fmt(ag['delay_0_5x_frame_auc'])} | {fmt(ag['temp_mismatch_plus4_frame_auc'])} | {fmt(ag['morph_track2_proto_auc'])} |"
        )
    lines.extend(["", "## Continuous alarms on held-out temperatures", "",
                  "FP counts normal trajectories. Simulated hits require the target channel "
                  "before any alarm in the paired control. The audit uses internal validation donors.",
                  "", "| Experiment | Fold | Audit | Normal FP | Scenario | Target hits | Within 6 h | Early | Ineligible |",
                  "|---|---|---|---|---|---|---|---|---|"])
    for name, info in summary_by_exp.items():
        for temp, fold in info["per_fold"].items():
            m = fold["continuous_test"]["locked"]
            for kind, counts in m["by_scenario"].items():
                lines.append(f"| {name} | {temp} | {fold['alarm_audit']} | {m['normal_fp']}/{m['normal_n']} "
                             f"| {kind} | {counts['target_paired']}/{counts['n']} | {counts['target_within_6h']} "
                             f"| {counts['early']} | {counts['ineligible']} |")
    if suite_summary["onnx_exports"]:
        lines.extend(["", "## K230 Split ONNX Exports", ""])
        for ox in suite_summary["onnx_exports"]:
            lines.append(
                f"- `{ox['id']}`: `cnn_stage.onnx` ({ox['cnn_mb']} MB), `gru_temp_head_stream.onnx` ({ox['head_mb']} MB), "
                f"ORT max_abs_diff=`{ox['max_overall_diff']:.2e}`, passed=`{ox['passed']}`"
            )
    (out_dir / "SUITE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[REPORT SAVED] {out_dir / 'suite_summary.json'} & {out_dir / 'SUITE_REPORT.md'}", flush=True)
    return suite_summary


def main():
    p = argparse.ArgumentParser(description="Orchestrate full PRO 6000 multimodal suite or M4 smoke test.")
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--mode", default="5fold", choices=["5fold", "10fold", "smoke"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--preload-ram", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--teacher-source", default="torchvision", choices=["torchvision", "timm"])
    p.add_argument(
        "--stages",
        default="all",
        help="Comma-separated stages: main_loto,ablations,teacher_distill,export_onnx,aggregate (or 'all')",
    )
    p.add_argument("--smoke-temp", type=float, default=26.0, help="Held-out temp for --mode smoke")
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_suite0 = time.perf_counter()

    if args.stages == "all":
        active_stages = {"main_loto", "ablations", "teacher_distill", "export_onnx", "aggregate"}
    else:
        active_stages = {s.strip() for s in args.stages.split(",") if s.strip()}

    extra_common: List[str] = ["--teacher-source", args.teacher_source]
    if args.mode == "10fold":
        main_temps = ALL_TEMPS
        ablation_temps = REP5_TEMPS
        teacher_temps = ALL_TEMPS
    elif args.mode == "5fold":
        main_temps = REP5_TEMPS
        ablation_temps = REP5_TEMPS
        teacher_temps = REP5_TEMPS
    else:  # smoke mode (1 fold x 1 epoch across every single component!)
        main_temps = [args.smoke_temp]
        ablation_temps = [args.smoke_temp]
        teacher_temps = [args.smoke_temp]
        extra_common.extend([
            "--cnn-epochs", "1",
            "--cnn-steps", "12",
            "--cnn-bs", "32",
            "--head-epochs", "25",
            "--head-steps", "12",
            "--head-seeds", "20261203",
            "--unfreeze-from", "6",
        ])

    def make_job(preset: str, t_c: float, teacher_fold_dir: Optional[Path] = None) -> dict:
        tag = f"holdout_{temp_to_tag(t_c)}C"
        return {
            "job_id": f"{preset}/{tag}",
            "cache_dir": str(args.cache_dir.resolve()),
            "out_dir": str(out_dir / preset / tag),
            "preset": preset,
            "test_temp": t_c,
            "device": args.device,
            "preload_ram": args.preload_ram,
            "force": args.force,
            "teacher_fold_dir": str(teacher_fold_dir) if teacher_fold_dir else None,
            "extra_args": list(extra_common),
        }

    # 1. Main LOTO (MobileNetV2 + Decoupled Causal LN-GRU + Sharpe-Schoolfield)
    if "main_loto" in active_stages:
        jobs = [make_job("ours_nonlinear_temp", t) for t in main_temps]
        run_job_batch(jobs, workers=args.workers, stage_title="1. MAIN LOTO (MobileNetV2)")

    # 2. Teacher (ConvNeXt-Tiny) -> Knowledge Distillation to Student (MobileNetV2)
    # Run immediately after Main LOTO so full 10-fold headline + KD results are secured first.
    if "teacher_distill" in active_stages:
        t_jobs = [make_job("teacher_convnext_tiny", t) for t in teacher_temps]
        run_job_batch(t_jobs, workers=args.workers, stage_title="2A. TEACHER (ConvNeXt-Tiny)")

        s_jobs = [
            make_job(
                "student_mobilenet_distilled",
                t,
                teacher_fold_dir=out_dir / "teacher_convnext_tiny" / f"holdout_{temp_to_tag(t)}C",
            )
            for t in teacher_temps
        ]
        run_job_batch(s_jobs, workers=args.workers, stage_title="2B. DISTILLED STUDENT (MobileNetV2)")

    # 3. Ablation Matrix (includes early_concat_shortcut counter-proof & no_anti_step_warp!)
    if "ablations" in active_stages:
        jobs = []
        for preset in ABLATION_EXPS:
            for t in ablation_temps:
                jobs.append(make_job(preset, t))
        run_job_batch(jobs, workers=args.workers, stage_title="3. ABLATION MATRIX")

    # 4. K230 Split ONNX Export & ORT Numerical Parity Check
    onnx_cards: List[dict] = []
    if "export_onnx" in active_stages:
        print("\n================ STAGE: 4. K230 SPLIT ONNX EXPORT ================", flush=True)
        main_exp_t = 26.0 if 26.0 in main_temps else main_temps[0]
        kd_exp_t = 26.0 if 26.0 in teacher_temps else teacher_temps[0]
        export_targets = [
            ("ours_nonlinear_temp", main_exp_t, "multimodal_mobilenet_v2_main"),
            ("student_mobilenet_distilled", kd_exp_t, "multimodal_mobilenet_v2_distilled"),
        ]
        for exp_name, t_c, mid in export_targets:
            fdir = out_dir / exp_name / f"holdout_{temp_to_tag(t_c)}C"
            if (fdir / "backbone_best.pt").exists() and (fdir / "head_best.pt").exists():
                card = export_k230_bundle(
                    fold_dir=fdir,
                    out_dir=out_dir / "k230_onnx_exports" / mid,
                    model_id=mid,
                    max_tol=1e-4,
                )
                onnx_cards.append(card)

    # 5. Aggregate Suite Summary & Report
    if "aggregate" in active_stages:
        aggregate_suite(out_dir, onnx_cards)

    print(f"\nALL_SUITE_STAGES_DONE in {time.perf_counter() - t_suite0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Run morphology LODO, official test and temperature LOTO in separate processes."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
A = HERE / "shape"
B = HERE / "tempo"
LIB = HERE
sys.path[:0] = [str(A), str(B), str(LIB)]
from config import ALL_TEMPS, REP5_TEMPS, temp_to_tag
from run_pro6000_suite import ABLATION_EXPS
from train_fold import (
    ARTIFACTS,
    EVAL_PROTOCOL_VERSION,
    check_finite_nested,
    fold_membership,
    sha256_path,
    validate_continuous_counts,
)
from dataset import MedakaMultimodalCache
from run_paired_fold import check_cache
from embryo.metrics import grouped_metrics
import continuous_calibration as ca
import paired_study
import track_a
from dual_summary import report

PROTOCOL = "dual_20261216_v0224_fov_audited"
SHARED_CNN_ABLATIONS = (
    "zscore_aug_no_earlysub",
    "no_anti_step_warp",
    "early_concat_shortcut",
    "single_frame_no_gru",
)
PRETRAINED_WEIGHT_FILES = (
    "mobilenet_v2-7ebf99e0.pth",
    "convnext_tiny-983f1562.pth",
    "resnet18-f37072fd.pth",
)
A_MODELS = {
    # mobile and student use matched 8-epoch / bs=64 / lr=1.5e-4 / patience=4 budget for clean KD attribution
    "mobile": ("mobilenet_v2", "zscore", 4, 120, 64),
    "teacher": ("convnext_tiny", "zscore", 4, 120, 64),
    "student": ("mobilenet_v2", "zscore", 4, 120, 64),
    "highpass": ("mobilenet_v2", "zscore_highpass", 4, 120, 128),
    "edge": ("mobilenet_v2", "edge", 4, 120, 128),
    "eight_frame": ("mobilenet_v2", "zscore", 8, 360, 64),
    "resnet": ("resnet18", "zscore", 4, 120, 128),
}


@dataclass(frozen=True)
class Job:
    key: str
    command: tuple
    files: tuple
    upstream: str = ""


def plan(out, a_cache, b_cache, core=False):
    jobs = []
    for fold in (*track_a.DATES, "official"):
        train, outer = track_a.dates(fold)
        for name, (arch, mode, frames, horizon, bs) in A_MODELS.items():
            if name not in ("mobile", "teacher", "student") and (core or fold != "official"):
                continue
            key = f"A/{fold}/{name}"
            dest = out / key
            dep = ""
            if name == "student":
                dep = f"A/{fold}/teacher"
                cmd = [A/"train_distill.py", "--shared-fold", "--teacher-ckpt", out/dep/"best.pt",
                       "--epochs", "8", "--batch-size", "64", "--lr-cnn", "1.5e-4", "--patience", "4"]
            else:
                epochs = 8 if name == "mobile" else 10
                cmd = [A/"train_v2.py", "--train-dates", *train, "--test-dates", *outer,
                       "--defer-test", "--selection-mode", "internal_val", "--arch", arch,
                       "--frames", frames, "--horizon", horizon, "--input-mode", mode,
                       "--batch-size", bs, "--epochs", epochs, "--patience", 4]
                if name == "mobile":
                    cmd.extend(["--lr-cnn", "1.5e-4"])
                elif name == "teacher":
                    cmd.extend(["--lr-cnn", "5e-5"])
            jobs.append(Job(key, tuple(map(str,[*cmd,"--out",dest])), ("summary.json","best.pt"),dep))
            cmd = [HERE/"dual_train.py","--score-a",fold,"--a-cache",a_cache,"--out",dest]
            jobs.append(Job(key+"/scores",tuple(map(str, cmd)),("heads.pt","metrics.json","predictions.csv"),key))
    for temp in ALL_TEMPS:
        tag = f"holdout_{temp_to_tag(temp)}C"
        presets = ["ours_nonlinear_temp","teacher_convnext_tiny","student_mobilenet_distilled"]
        if not core and temp in REP5_TEMPS:
            presets += ABLATION_EXPS
        for name in presets:
            key = f"B/{name}/{tag}"
            cmd = [B/"train_fold.py","--cache-dir",b_cache,"--out-dir",out/key,
                   "--preset",name,"--test-temp",temp,"--device","cuda"]
            dep = ""
            files = (*ARTIFACTS, "fold_result.json")
            if name in ("teacher_convnext_tiny","student_mobilenet_distilled"):
                cmd.append("--paired-study")
                if name == "student_mobilenet_distilled":
                    dep = f"B/teacher_convnext_tiny/{tag}"
                    cmd.extend(["--teacher-fold-dir",out/dep])
                    files += paired_study.FILES
            else:
                cmd.append("--reserve-audit")
                if name in SHARED_CNN_ABLATIONS:
                    dep = f"B/ours_nonlinear_temp/{tag}"
                    cmd.extend(["--backbone-fold-dir", out/dep])
            jobs.append(Job(key, tuple(map(str,cmd)), files, dep))
    return jobs


def preflight(a_cache, b_cache, core):
    a = track_a.preflight(a_cache, not core)
    cache = MedakaMultimodalCache(b_cache)
    check_cache(cache)
    if (cache.available_temps != sorted(ALL_TEMPS) or len(cache.tracks) != 461
            or len(cache.records) != 102704):
        raise ValueError("Expected the 10-temperature, 461-embryo, 102704-frame cache")
    if any(arr.dtype.name != "uint8" for arr in cache.arrays.values()):
        raise ValueError("Expected uint8 temperature images")
    b = {}
    for temp in ALL_TEMPS:
        tracks = cache.tracks_by_temp[temp]
        if [len(tracks),sum(len(t.hpf) for t in tracks)] != track_a.EXPECTED["temperature_counts"][str(temp)]:
            raise ValueError(f"Unexpected embryo or frame count at {temp} C")
        groups = cache.split_loto(temp, .2, 20261203)
        members = fold_membership(groups, temp)
        paired_study.selection_tracks(groups, temp, members)
        b[str(temp)] = members
    return {"A":a,"B":b}, sorted(cache.arrays)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def is_native_bf16_supported():
    import torch
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def pretrained_weights_sha256(hub_dir=None):
    """Hash external torchvision checkpoint weights to guarantee identical initialization on resume."""
    if hub_dir is None:
        try:
            import torch
            ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
        except Exception:
            ckpt_dir = Path.home() / ".cache/torch/hub/checkpoints"
    else:
        ckpt_dir = Path(hub_dir)
    out = {}
    for fname in PRETRAINED_WEIGHT_FILES:
        p = ckpt_dir / fname
        out[fname] = sha256_path(p) if p.is_file() else "missing"
    return out


def verify_pretrained_weights(hub_dir=None):
    """Verify all 3 external torchvision weights exist and match trusted SHA-256 digests in expected.json."""
    expected = track_a.EXPECTED.get("pretrained_weights_sha256")
    if not isinstance(expected, dict) or set(expected.keys()) != set(PRETRAINED_WEIGHT_FILES):
        raise RuntimeError("Missing authoritative pretrained_weights_sha256 manifest in expected.json")
    actual = pretrained_weights_sha256(hub_dir)
    bad = []
    for fname in PRETRAINED_WEIGHT_FILES:
        if actual.get(fname) != expected[fname]:
            bad.append(f"{fname}: got={actual.get(fname)} != expected={expected[fname]}")
    if bad:
        raise RuntimeError(f"Pretrained weight verification failed: {'; '.join(bad)}")
    return actual


def runtime_environment():
    """Capture software and hardware environment fingerprint for reproducible provenance."""
    import numpy as np
    info = {
        "python": platform.python_version(),
        "numpy": getattr(np, "__version__", "unknown"),
    }
    try:
        import torch
        info["torch"] = getattr(torch, "__version__", "unknown")
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["bf16_native"] = is_native_bf16_supported()
        info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["torch"] = "unavailable"
        info["cuda_version"] = None
        info["cuda_available"] = False
        info["bf16_native"] = False
        info["gpu_name"] = None
    try:
        import torchvision
        info["torchvision"] = getattr(torchvision, "__version__", "unknown")
    except Exception:
        info["torchvision"] = "unavailable"
    try:
        st = os.statvfs("/dev/shm")
        info["shm_gib"] = round((st.f_frsize * st.f_blocks) / (1024 ** 3), 2)
    except Exception:
        info["shm_gib"] = None
    return info


def software_env_signature(env_info: dict) -> dict:
    """Stable software versions bound into run_manifest.json across resume & summary."""
    return {k: env_info.get(k) for k in ("python", "numpy", "torch", "torchvision", "cuda_version")}


def fingerprint(a_cache, b_cache, arrays, jobs, audit, hub_dir=None):
    data = [a_cache / sub / name for sub in ("train_pixels","test_pixels")
            for name in ("pixels.npy","rows.json")]
    data += [b_cache / name for name in ["all_meta.csv",*arrays]]
    sources = [HERE/n for n in ("dual_train.py","track_a.py","dual_summary.py","sampling.json","expected.json")]
    sources += [A/n for n in ("train_v2.py","train_distill.py","phase_e_eval_all.py")]
    sources += [LIB/"embryo"/n for n in ("__init__.py","sampling.py","metrics.py")]
    sources += sorted(B.glob("*.py"))
    env_info = runtime_environment()
    return dict(version=PROTOCOL, protocol_b=EVAL_PROTOCOL_VERSION,
                source_sha256={str(p):sha256_path(p) for p in sources},
                data_sha256={str(p):sha256_path(p) for p in data},
                pretrained_weights_sha256=pretrained_weights_sha256(hub_dir),
                software_env=software_env_signature(env_info),
                split_sha256=digest(audit), jobs=[j.key for j in jobs],
                commands_sha256=digest([j.command for j in jobs]))


def artifacts(folder, job):
    return {n:sha256_path(folder/n) for n in job.files}


def _validate_track_a_predictions_csv(folder, metrics, expected_n, expected_targets_sha256, job_key):
    """Strictly verify metrics finiteness, target provenance digest, timing controls, seed selection, and CSV recomputation."""
    import numpy as np
    bad_vals = check_finite_nested(metrics, f"{job_key}.metrics")
    if bad_vals:
        raise RuntimeError(f"Non-finite values in metrics.json ({job_key}): {bad_vals[:5]}")
    if not (isinstance(expected_targets_sha256, str) and len(expected_targets_sha256) == 64):
        raise RuntimeError(f"Missing authoritative outer_targets_sha256 in audit: {job_key}")
    if metrics.get("dt_mode") != "fixed" or metrics.get("restrict_train_to_window_keys") is not True:
        raise RuntimeError(f"Invalid morphology evaluation mode (expected dt_mode='fixed' & window-matched keys): {job_key}")
    tc = metrics.get("timing_controls")
    if not isinstance(tc, dict) or not {"image_raw_dt", "dt_only_raw"}.issubset(tc.keys()):
        raise RuntimeError(f"Missing required timing_controls (image_raw_dt, dt_only_raw): {job_key}")
    for ctrl_name in ("image_raw_dt", "dt_only_raw"):
        ctrl_f1 = tc[ctrl_name].get("streaming", {}).get("track_balanced", {}).get("macro_f1")
        if not isinstance(ctrl_f1, (int, float)) or not math.isfinite(float(ctrl_f1)):
            raise RuntimeError(f"Invalid timing_controls.{ctrl_name} macro_f1: {job_key}")

    runs = metrics.get("runs")
    if not isinstance(runs, list) or [r.get("seed") for r in runs] != list(track_a.SEEDS):
        raise RuntimeError(f"Unexpected morphology seed runs: {job_key}")
    val_scores = []
    for r in runs:
        vf1 = r.get("validation_f1")
        if not isinstance(vf1, (int, float)) or not math.isfinite(float(vf1)):
            raise RuntimeError(f"Missing or non-finite validation_f1 in runs: {job_key}")
        val_scores.append(float(vf1))
    winner_idx = max(range(len(val_scores)), key=lambda i: val_scores[i])
    expected_seed = track_a.SEEDS[winner_idx]
    if metrics.get("selected_seed") != expected_seed:
        raise RuntimeError(f"selected_seed={metrics.get('selected_seed')} != argmax validation_f1 seed {expected_seed}: {job_key}")

    csv_path = folder / "predictions.csv"
    if not csv_path.is_file():
        raise RuntimeError(f"Missing predictions.csv: {job_key}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected_n:
        raise RuntimeError(f"predictions.csv row count {len(rows)} != expected {expected_n}: {job_key}")

    seed_cols = [f"seed_{s}_p" for s in track_a.SEEDS]
    required_cols = {"track_id", "experiment", "frame_index", "label", "selected_p", "ensemble_p", "four_frame_p", *seed_cols}
    if not rows or not required_cols.issubset(set(rows[0].keys())):
        raise RuntimeError(f"predictions.csv missing required columns ({sorted(required_cols)}): {job_key}")

    seen_keys = set()
    tracks = []
    labels = []
    csv_targets = []
    prob_arrays = {col: [] for col in ("selected_p", "ensemble_p", "four_frame_p", *seed_cols)}
    for r in rows:
        tid = (r["track_id"] or "").strip()
        exp = (r["experiment"] or "").strip()
        try:
            fidx = int(r["frame_index"])
            lbl = int(r["label"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid frame_index or label in predictions.csv: {job_key}") from exc
        key = (tid, fidx)
        if not tid or not exp or fidx < 0 or key in seen_keys or lbl not in (0, 1):
            raise RuntimeError(f"Duplicate/invalid key, experiment, frame_index, or label {key}/{exp}/{lbl} in predictions.csv: {job_key}")
        seen_keys.add(key)
        tracks.append(tid)
        labels.append(lbl)
        csv_targets.append({"track_id": tid, "experiment": exp, "frame_index": fidx, "label": lbl})
        for col in prob_arrays:
            try:
                pv = float(r[col])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Non-numeric probability in {col}: {job_key}") from exc
            if not math.isfinite(pv) or pv < 0.0 or pv > 1.0:
                raise RuntimeError(f"Out-of-range/non-finite probability {pv} in {col}: {job_key}")
            prob_arrays[col].append(pv)

    actual_targets_sha = track_a.outer_targets_digest(csv_targets)
    if actual_targets_sha != expected_targets_sha256:
        raise RuntimeError(
            f"predictions.csv (track_id, experiment, frame_index, label) digest {actual_targets_sha[:12]} "
            f"!= cached outer split {expected_targets_sha256[:12]}: {job_key}"
        )

    sel_arr = np.asarray(prob_arrays["selected_p"], dtype=np.float64)
    win_arr = np.asarray(prob_arrays[f"seed_{expected_seed}_p"], dtype=np.float64)
    if float(np.max(np.abs(sel_arr - win_arr))) > 1e-6:
        raise RuntimeError(f"selected_p does not match winner seed_{expected_seed}_p in predictions.csv: {job_key}")

    heads_path = folder / "heads.pt"
    if heads_path.is_file():
        import torch
        hd = torch.load(heads_path, map_location="cpu", weights_only=True)
        if hd.get("selected") != winner_idx or hd.get("dt_mode") != "fixed":
            raise RuntimeError(f"heads.pt metadata disagrees with metrics.json: {job_key}")

    y_arr = np.asarray(labels, dtype=np.int64)
    checks = [
        ("selected_p", metrics["streaming"]["track_balanced"]),
        ("ensemble_p", metrics["ensemble"]["track_balanced"]),
        ("four_frame_p", metrics["four_frame"]["track_balanced"]),
    ]
    for s, run_m in zip(track_a.SEEDS, runs):
        checks.append((f"seed_{s}_p", run_m["test"]["track_balanced"]))

    for col, reported in checks:
        recomp = grouped_metrics(y_arr, np.asarray(prob_arrays[col], dtype=np.float64), tracks)["track_balanced"]
        for metric_key in ("macro_f1", "nodal_recall", "normal_specificity"):
            rv = recomp.get(metric_key)
            pv = reported.get(metric_key)
            if (not isinstance(rv, (int, float)) or not isinstance(pv, (int, float))
                    or not math.isfinite(float(rv)) or not math.isfinite(float(pv))
                    or abs(float(rv) - float(pv)) > 1e-6):
                raise RuntimeError(
                    f"CSV recomputation mismatch on {col}.{metric_key}: "
                    f"recomputed={rv!r} vs reported={pv!r} ({job_key})"
                )


def validate(folder, job, audit):
    if job.key.startswith("A/"):
        _, fold, model, *scores = job.key.split("/")
        if not scores:
            actual = json.loads((folder/"summary.json").read_text())["split_tracks"]
            key = "official_8f" if model == "eight_frame" else fold
            if actual != audit["A"]["splits"][key]:
                raise RuntimeError(f"Unexpected morphology split: {job.key}")
        else:
            metrics = json.loads((folder/"metrics.json").read_text())
            n = audit["A"]["n_official"] if fold=="official" else audit["A"]["outer"][fold]
            if metrics.get("windows") != n or len(metrics.get("runs", [])) != len(track_a.SEEDS):
                raise RuntimeError(f"Missing morphology predictions: {job.key}")
            expected_sha = audit["A"].get("outer_targets_sha256", {}).get(fold)
            _validate_track_a_predictions_csv(folder, metrics, n, expected_sha, job.key)
    else:
        r = json.loads((folder/"fold_result.json").read_text())
        _, name, tag = job.key.split("/")
        bad_vals = check_finite_nested(r, job.key)
        if bad_vals:
            raise RuntimeError(f"Non-finite values in temperature fold ({job.key}): {bad_vals[:5]}")
        expected_members = audit["B"][str(float(r["test_temp_c"]))]
        if (r["exp_name"] != name or r["protocol_version"] != EVAL_PROTOCOL_VERSION
                or f"holdout_{temp_to_tag(r['test_temp_c'])}C" != tag
                or r["members"] != expected_members):
            raise RuntimeError(f"Unexpected temperature fold: {job.key}")
        if not ca.complete(r):
            raise RuntimeError(f"Incomplete continuous calibration or replay: {job.key}")
        alarm = r.get("continuous_alarm")
        if not isinstance(alarm, dict):
            raise RuntimeError(f"Missing continuous_alarm: {job.key}")
        fit_ids = alarm.get("fit_ids")
        audit_ids = alarm.get("audit_ids")
        if (not isinstance(fit_ids, list) or not isinstance(audit_ids, list)
                or sorted(fit_ids) != sorted(expected_members["selection"])
                or sorted(audit_ids) != sorted(expected_members["audit"])):
            raise RuntimeError(f"continuous_alarm fit_ids/audit_ids mismatch fixed split: {job.key}")
        expected_test_n = len(expected_members["test"])
        count_errs = []
        for mode in ("locked", "reference"):
            count_errs.extend(
                validate_continuous_counts(r.get("continuous_test", {}).get(mode), expected_test_n, f"{job.key}.{mode}")
            )
        count_errs.extend(
            validate_continuous_counts(alarm.get("audit"), len(expected_members["audit"]), f"{job.key}.audit")
        )
        if name == "student_mobilenet_distilled":
            if set(r.get("paired_summary", {})) != set(paired_study.ARMS):
                raise RuntimeError("Missing paired study")
            pr = json.loads((folder / "paired_results.json").read_text())
            bad_pr = check_finite_nested(pr, f"{job.key}.paired_results")
            if bad_pr:
                count_errs.append(f"non-finite paired_results: {bad_pr[:4]}")
            for arm in paired_study.ARMS:
                for mode in ("locked", "reference"):
                    count_errs.extend(
                        validate_continuous_counts(pr.get(arm, {}).get(mode), expected_test_n, f"{job.key}.paired.{arm}.{mode}")
                    )
        if count_errs:
            raise RuntimeError(f"Invalid temperature fold counts ({job.key}): {'; '.join(count_errs[:5])}")


def execute(out, jobs, fingerprint_id, audit, env, summary_only=False):
    done = {}
    for i, job in enumerate(jobs,1):
        folder = out/job.key
        stamp = folder/"completed.json"
        context = dict(key=job.key, run=fingerprint_id, upstream=done[job.upstream] if job.upstream else None)
        print(f"[{i}/{len(jobs)}] {job.key}",flush=True)
        if stamp.exists():
            record = json.loads(stamp.read_text())
            if record != dict(context, sha256=artifacts(folder,job)):
                raise RuntimeError(f"Changed artifacts or dependency: {folder}")
            validate(folder,job,audit)
            print("Verified completed task", flush=True)
        else:
            if summary_only:
                raise RuntimeError(f"Incomplete training: {job.key}")
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/"run.log").open("a") as log:
                log.write(f"\nStart {time.ctime()} {job.key}\n")
                log.flush()
                proc = subprocess.run([sys.executable,"-B","-u",*job.command],
                                      stdout=log,stderr=subprocess.STDOUT,env=env)
            if proc.returncode:
                raise RuntimeError(f"Training stopped at {job.key}. See {folder/'run.log'}")
            validate(folder,job,audit)
            record = dict(context, sha256=artifacts(folder,job))
            write(stamp, record)
        done[job.key] = digest(record)


def check_or_recover_init_dir(out: Path, audit: dict, summary_only: bool) -> bool:
    """
    Guard startup output directory initialization (P31):
      - Returns True if run_manifest.json already exists.
      - Allows clean recovery ONLY if run_manifest.json is absent, summary_only is False,
        splits.json is the sole non-lock entry in out, and stored splits.json == audit.
      - Refuses any other unrecognized files or mismatched partial splits.json.
    """
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        return True
    if summary_only:
        raise RuntimeError("Choose a fresh output directory or a matching run (missing run_manifest.json)")
    others = sorted(k.name for k in out.iterdir() if k.name != ".dual.lock")
    if not others:
        return False
    if others == ["splits.json"]:
        try:
            stored = json.loads((out / "splits.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError("Corrupted partial splits.json in output directory") from exc
        if stored != audit:
            raise RuntimeError("Partial splits.json does not match current partitions; choose a new output directory")
        print("[RECOVER] Verified sole partial splits.json matches current audit; completing initialization.", flush=True)
        return False
    raise RuntimeError(f"Choose a fresh output directory or a matching run (unexpected files: {others})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-cache", type=Path, default=HERE.parent / "data/shape")
    p.add_argument("--b-cache", type=Path, default=HERE.parent / "data/tempo")
    p.add_argument("--out", type=Path, default=HERE.parent / "runs/dual_v0224")
    p.add_argument("--core-only", action="store_true", help="Skip secondary ablations only")
    p.add_argument("--joint",type=Path,help="Optional verified paired embryo predictions CSV")
    group = p.add_mutually_exclusive_group()
    for name in ("dry-run","check-only","summary-only"):
        group.add_argument("--"+name,action="store_true")
    group.add_argument("--score-a", choices=(*track_a.DATES,"official"),help=argparse.SUPPRESS)
    args = p.parse_args()
    ac, bc, out = args.a_cache.resolve(), args.b_cache.resolve(), args.out.resolve()
    if args.score_a:
        import torch
        meta = json.loads((out/"summary.json").read_text())["split_tracks"]
        return track_a.evaluate(ac,out/"best.pt",out/"scores",args.score_a,meta,torch.device("cuda"))
    jobs = plan(out, ac, bc, args.core_only)
    if args.dry_run:
        for j in jobs:
            print(j.key, "<-", j.upstream or "start")
        print(len(jobs),"tasks")
        return
    import numpy as np
    if not hasattr(np, "trapezoid"):
        raise RuntimeError("Morphology metrics require NumPy 2.x")
    if not args.check_only and not args.summary_only:
        import torch
        if not torch.cuda.is_available() or not is_native_bf16_supported():
            raise RuntimeError("Full training needs a native BF16 CUDA device. Use --check-only for CPU validation.")
    audit, arrays = preflight(ac,bc,args.core_only)
    for t, ids in audit["B"].items():
        print("Temperature", t, {k:len(v) for k,v in ids.items()})
    print("Morphology",audit["A"]["outer"],"official",audit["A"]["n_official"])
    weights_verified = verify_pretrained_weights()
    print("Pretrained weights verified", weights_verified)
    print("Runtime env", runtime_environment())
    if args.check_only:
        return
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (out/".dual.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = out/"run_manifest.json"
        has_manifest = check_or_recover_init_dir(out, audit, args.summary_only)
        print("Checking source, data, and pretrained weight SHA-256",flush=True)
        meta = fingerprint(ac,bc,arrays,jobs,audit)
        if has_manifest and json.loads(path.read_text()) != meta:
            raise RuntimeError("Different inputs, weights, environment, code or run plan. Choose a new output directory.")
        if not has_manifest:
            write(out/"splits.json",audit)
            write(path,meta)
            write(out/"runtime_env.json", runtime_environment())
        if json.loads((out/"splits.json").read_text()) != audit:
            raise RuntimeError("Stored partitions changed")
        env = dict(os.environ,MEDAKA_A_CACHE=str(ac),MEDAKA_A_CONFIG=str(HERE/"sampling.json"),
                   PYTHONPATH=os.pathsep.join([str(LIB),str(A),str(B)]),PYTHONDONTWRITEBYTECODE="1")
        fp_id = digest(meta)
        execute(out,jobs,fp_id,audit,env,args.summary_only)
        report_path = report(out, jobs, args.joint, core_only=args.core_only,
                             manifest_fingerprint=fp_id, expected_task_count=len(jobs))
        print("Report:", report_path)


if __name__ == "__main__":
    main()

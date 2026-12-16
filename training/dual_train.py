"""Run morphology LODO, official test and temperature LOTO in separate processes."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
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
from train_fold import ARTIFACTS, EVAL_PROTOCOL_VERSION, fold_membership, sha256_path
from dataset import MedakaMultimodalCache
from run_paired_fold import check_cache
import paired_study
import track_a
from dual_summary import report

PROTOCOL = "dual_20261216_v1"
A_MODELS = {
    "mobile": ("mobilenet_v2","zscore",4,120,128),
    "teacher": ("convnext_tiny","zscore",4,120,64),
    "student": ("mobilenet_v2","zscore",4,120,64),
    "highpass": ("mobilenet_v2","zscore_highpass",4,120,128),
    "edge": ("mobilenet_v2","edge",4,120,128),
    "eight_frame": ("mobilenet_v2","zscore",8,360,64),
    "resnet": ("resnet18","zscore",4,120,128),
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
                       "--epochs","8","--batch-size","64"]
            else:
                cmd = [A/"train_v2.py","--train-dates",*train,"--test-dates",*outer,
                       "--defer-test","--selection-mode","internal_val","--arch",arch,
                       "--frames",frames,"--horizon",horizon,"--input-mode",mode,"--batch-size",bs,
                       "--epochs",6 if fold != "official" and name == "mobile" else 10]
                if name == "teacher":
                    cmd.extend(["--lr-cnn","5e-5"])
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
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    tmp.replace(path)


def fingerprint(a_cache, b_cache, arrays, jobs, audit):
    data = [a_cache / sub / name for sub in ("train_pixels","test_pixels")
            for name in ("pixels.npy","rows.json")]
    data += [b_cache / name for name in ["all_meta.csv",*arrays]]
    sources = [HERE/n for n in ("dual_train.py","track_a.py","dual_summary.py","sampling.json","expected.json")]
    sources += [A/n for n in ("train_v2.py","train_distill.py","phase_e_eval_all.py")]
    sources += [LIB/"embryo"/n for n in ("__init__.py","sampling.py","metrics.py")]
    sources += sorted(B.glob("*.py"))
    return dict(version=PROTOCOL, protocol_b=EVAL_PROTOCOL_VERSION,
                source_sha256={str(p):sha256_path(p) for p in sources},
                data_sha256={str(p):sha256_path(p) for p in data},
                split_sha256=digest(audit), jobs=[j.key for j in jobs],
                commands_sha256=digest([j.command for j in jobs]))


def artifacts(folder, job):
    return {n:sha256_path(folder/n) for n in job.files}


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
            if metrics["windows"] != n or len(metrics["runs"]) != len(track_a.SEEDS):
                raise RuntimeError(f"Missing morphology predictions: {job.key}")
    else:
        r = json.loads((folder/"fold_result.json").read_text())
        _, name, tag = job.key.split("/")
        if (r["exp_name"] != name or r["protocol_version"] != EVAL_PROTOCOL_VERSION
                or f"holdout_{temp_to_tag(r['test_temp_c'])}C" != tag
                or r["members"] != audit["B"][str(float(r["test_temp_c"]))]
                or r["continuous_test"]["locked"]["normal_n"] != len(r["members"]["test"])):
            raise RuntimeError(f"Unexpected temperature fold: {job.key}")
        if name == "student_mobilenet_distilled" and set(r["paired_summary"]) != set(paired_study.ARMS):
            raise RuntimeError("Missing paired study")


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a-cache", type=Path, default=HERE.parent / "data/shape")
    p.add_argument("--b-cache", type=Path, default=HERE.parent / "data/tempo")
    p.add_argument("--out", type=Path, default=Path("runs/dual_v0221"))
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
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Full training needs a BF16 CUDA device. Use --check-only for CPU validation.")
    audit, arrays = preflight(ac,bc,args.core_only)
    for t, ids in audit["B"].items():
        print("Temperature", t, {k:len(v) for k,v in ids.items()})
    print("Morphology",audit["A"]["outer"],"official",audit["A"]["n_official"])
    if args.check_only:
        return
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (out/".dual.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = out/"run_manifest.json"
        if not path.exists() and (args.summary_only or any(k.name!=".dual.lock" for k in out.iterdir())):
            raise RuntimeError("Choose a fresh output directory or a matching v0.221 run")
        print("Checking source and input SHA-256",flush=True)
        meta = fingerprint(ac,bc,arrays,jobs,audit)
        if path.exists() and json.loads(path.read_text()) != meta:
            raise RuntimeError("Different inputs, code or run plan. Choose a new output directory.")
        if not path.exists():
            write(out/"splits.json",audit)
            write(path,meta)
        if json.loads((out/"splits.json").read_text()) != audit:
            raise RuntimeError("Stored partitions changed")
        env = dict(os.environ,MEDAKA_A_CACHE=str(ac),MEDAKA_A_CONFIG=str(HERE/"sampling.json"),
                   PYTHONPATH=os.pathsep.join([str(LIB),str(A),str(B)]),PYTHONDONTWRITEBYTECODE="1")
        execute(out,jobs,digest(meta),audit,env,args.summary_only)
        report(out,jobs,args.joint)
        print("Report:",out/"双轨全量训练报告.md")


if __name__ == "__main__":
    main()

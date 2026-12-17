"""One frozen backbone, two temporal objectives and two prototype banks. No board export."""
import json
from copy import deepcopy

import numpy as np
import torch

import continuous_calibration as ca
from evaluation import predict_ensemble_sequence
from models import StagePrototypeBank
from stage_candidates import BalancedStageBank

ARMS = ("baseline", "prototype", "temporal", "combined")
FILES = ("paired_head.pt", "paired_lock.json", "paired_results.json", "PAIRED_REPORT.md")
SPEC = dict(version="paired_v1", progression_weight=.25, bias_weight=.15,
            progression_frames=[1, 5, 10], bias_frames=10, prototype="donor_equal_linear_loo_v1")


def enabled(cfg):
    return cfg.paired_study and cfg.exp_name != "teacher_convnext_tiny"


def selection_tracks(groups, held_out, members):
    train, val, test = groups
    rows = [
        dict(
            embryo_id=t.embryo_id,
            temp_c=t.temp_c,
            dataset_name=getattr(t, "dataset_name", ""),
            well_xy=getattr(t, "well_xy", ""),
        )
        for t in val
    ]
    fit, audit = ca.split_validation(rows, {t.temp_c for t in train}, held_out)
    members["selection"] = sorted(e["embryo_id"] for e in fit)
    members["audit"] = sorted(e["embryo_id"] for e in audit)
    sel_set = set(members["selection"])
    aud_set = set(members["audit"])
    if all(bool(getattr(t, "well_xy", "")) for t in (*train, *val, *test)):
        def _fovs(ts):
            return {f"{getattr(t, 'dataset_name', '')}/{t.well_xy}" for t in ts}
        tr_f = _fovs(train)
        sel_f = _fovs([t for t in val if t.embryo_id in sel_set])
        aud_f = _fovs([t for t in val if t.embryo_id in aud_set])
        te_f = _fovs(test)
        for a, b in ((tr_f, sel_f), (tr_f, aud_f), (sel_f, aud_f), (tr_f, te_f), (sel_f, te_f), (aud_f, te_f)):
            if a & b:
                raise ValueError(f"Shared microscope FOV well_xy across splits: {sorted(a & b)[:4]}")
    return [t for t in val if t.embryo_id in sel_set]


def save_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(folder, cfg, train, val, rates, held_out, branch, device, baseline, baseline_bank,
            baseline_states, stages, baseline_alarm, new_heads, new_stats, fingerprint):
    """Lock every arm before the fold reads any held-out image."""
    new_states = [predict_ensemble_sequence(new_heads, e["feat_in"], e["temp_c"],
                                             e["t_elapsed"], device)[2] for e in train]
    banks = dict(bin_width_h=cfg.proto_bin_width_h, max_stage_h=cfg.proto_max_stage_h)
    arms = {
        "baseline": (baseline, baseline_bank),
        "prototype": (baseline, BalancedStageBank(**banks).fit(baseline_states, stages)),
        "temporal": (new_heads, StagePrototypeBank(**banks).fit(new_states, stages)),
        "combined": (new_heads, BalancedStageBank(**banks).fit(new_states, stages)),
    }
    locks = {}
    for name, (heads, bank) in arms.items():
        alarm = baseline_alarm if name == "baseline" else ca.calibrate(
            val, sorted(rates), held_out, heads, branch, bank, device)
        if any(alarm[k] != baseline_alarm[k] for k in ("fit_ids", "audit_ids")):
            raise RuntimeError("Unpaired validation donors")
        locks[name] = dict(alarm=alarm, bank=bank.to_dict())
    torch.save(dict(protocol_fingerprint=fingerprint, loss=SPEC, seeds=cfg.head_seeds,
                    feat_dim=int(train[0]["feat_in"].shape[1]), config=cfg.to_dict(),
                    state_dicts=[{k: v.cpu() for k, v in h.state_dict().items()} for h in new_heads],
                    stats=new_stats), folder / "paired_head.pt")
    save_json(folder / "paired_lock.json", dict(protocol_fingerprint=fingerprint, arms=locks,
                                               spec=SPEC, clock=branch.to_dict(), test_temp_c=held_out))
    return arms, locks


def visual_metrics(test, heads, branch, device, ref_rate):
    """Donor-macro errors against both the fold clock and the reference rate after locking."""
    data = []
    for e in test:
        p = predict_ensemble_sequence(heads, e["feat_in"], e["temp_c"], e["t_elapsed"], device)[0]
        mask = e["t_hpf"] >= ca.SPEC["warmup_hpf"]
        env = branch.predict_stage(e["temp_c"], e["t_elapsed"], e["hpf_init"])
        ref = e["hpf_init"] + ref_rate * e["t_elapsed"]
        err = (p - ref)[mask]
        data.append([np.abs(err).mean(), np.abs((p - env)[mask]).mean(),
                     np.abs(np.diff(err)).mean(), np.quantile(np.abs(err), .9)])
    return dict(zip(("reference_mae_h", "clock_mae_h", "step_error_h", "p90_h"),
                    np.mean(data, axis=0).tolist()))


def evaluate(folder, prepared, test, held_out, branch, device, baseline_test, ref_rate):
    arms, locks = prepared
    results = {}
    for name, (heads, bank) in arms.items():
        alarm = locks[name]["alarm"]
        metrics = deepcopy(baseline_test) if name == "baseline" else ca.replay(
            test, held_out, alarm, heads, branch, bank, device)
        source = {"prototype": "baseline", "combined": "temporal"}.get(name)
        visual = (results[source]["visual"] if source else
                  visual_metrics(test, heads, branch, device, ref_rate))
        results[name] = dict(visual=visual, audit_status=alarm["status"], **metrics)
    for mode in ("reference", "locked"):
        for name, row in results.items():
            row[mode]["regressions_vs_baseline"] = ca.regressions(
                row[mode], results["baseline"][mode])
    save_json(folder / "paired_results.json", results)
    lines = [f"# 温度轨四组对照（留出 {held_out:g} ℃）", "",
             "四组共用图像主干、胚胎划分和温度曲线。阶段参照来自文献速率换算。"
             "目标通道配对检出要求变化后触发，且早于同一胚胎的正常对照。", "",
             "|组别|参照平均绝对差 h|时钟平均绝对差 h|逐步变化误差 h|固定规则误报|各自校准后误报|内部复核|",
             "|---|---:|---:|---:|---:|---:|---|"]
    for name, row in results.items():
        m, v, r = row["locked"], row["visual"], row["reference"]
        lines.append(f"|{name}|{v['reference_mae_h']:.4f}|{v['clock_mae_h']:.4f}|"
                     f"{v['step_error_h']:.4f}|{r['normal_fp']}/{r['normal_n']}|"
                     f"{m['normal_fp']}/{m['normal_n']}|{row['audit_status']}|")
    for mode, label in (("reference", "固定规则"), ("locked", "各自校准后")):
        lines += ["", f"## {label}", "", "|组别|模拟变化|配对检出|六小时内|提前报警|中位延迟 h|无效|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for name, row in results.items():
            for kind, m in row[mode]["by_scenario"].items():
                delay = m["median_target_delay_h"]
                delay_text = "—" if delay is None else f"{delay:.2f}"
                lines.append(f"|{name}|{kind}|{m['target_paired']}/{m['n']}|"
                             f"{m['target_within_6h']}|{m['early']}|{delay_text}|{m['ineligible']}|")
    (folder / "PAIRED_REPORT.md").write_text("\n".join(lines) + "\n")
    return {k: dict(audit_status=v["audit_status"], visual=v["visual"],
                    fixed_fp=v["reference"]["normal_fp"], locked_fp=v["locked"]["normal_fp"],
                    n=v["locked"]["normal_n"], regressions=v["locked"]["regressions_vs_baseline"])
            for k, v in results.items()}

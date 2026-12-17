"""Report per-trajectory alarms, morphology windows and genuinely paired observations separately."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from statistics import mean, median, pstdev


def _sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def joint_metrics(path, require_manifest: bool = False):
    if path is None:
        return None
    counts = Counter()
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            eid = r["morph_id"].strip()
            bits = [r[k] for k in ("abnormal", "morph_alert", "tempo_alert")]
            if (not eid or eid in seen or r["tempo_id"].strip() != eid
                    or not all(s in ("0", "1") for s in bits)):
                raise ValueError("Require unique paired embryo identifiers and binary labels/alerts")
            seen.add(eid)
            y, a, b = map(int, bits)
            counts["abnormal" if y else "normal"] += 1
            counts["both" if a and b else "morph_only" if a else "tempo_only" if b else "neither"] += 1
            counts["tp" if y else "fp"] += int(a or b)
    if not seen:
        raise ValueError("No paired observations")
    if counts["normal"] == 0 or counts["abnormal"] == 0:
        raise ValueError("Require both normal and abnormal paired embryos in joint CSV")
    csv_sha = _sha256_file(path)
    out = {k: counts[k] for k in ("normal", "abnormal", "tp", "fp", "both", "morph_only", "tempo_only", "neither")}
    out["joint_csv_path"] = str(path)
    out["joint_csv_sha256"] = csv_sha
    out["joint_row_count"] = len(seen)
    if require_manifest:
        mpath = path.with_suffix(path.suffix + ".manifest.json")
        if not mpath.is_file():
            raise ValueError(f"Missing companion joint provenance manifest: {mpath}")
        man = json.loads(mpath.read_text(encoding="utf-8"))
        for k in ("cohort_name", "truth_source"):
            if not isinstance(man.get(k), str) or not man[k].strip():
                raise ValueError(f"Joint manifest missing required field {k!r}")
        for k in ("morph_predictions_sha256", "tempo_predictions_sha256"):
            v = man.get(k)
            if not isinstance(v, str) or len(v) != 64:
                raise ValueError(f"Joint manifest missing 64-hex {k!r}")
        if man.get("joint_csv_sha256") != csv_sha:
            raise ValueError("Joint manifest joint_csv_sha256 does not match CSV")
        out["joint_manifest"] = man
    return out


def ratio(n, total):
    return f"{n}/{total} ({100*n/total:.1f}%)" if total else "—"


def _is_dev_26c(temp_c) -> bool:
    return abs(float(temp_c) - 26.0) < 1e-4


def _summarize_temperature_rows(rows_dict):
    """Aggregate temperature-track fold metrics with explicit completion vs audit-pass separation."""
    if not rows_dict:
        return None
    vals = list(rows_dict.values())
    fp = sum(v["metrics"]["normal_fp"] for v in vals)
    n = sum(v["metrics"]["normal_n"] for v in vals)
    passed = sum(v["audit_status"] == "audit_passed" for v in vals)
    review = sum(v["audit_status"] == "needs_review" for v in vals)
    return {
        "completed_folds": len(vals),
        "audit_passed_folds": passed,
        "needs_review_folds": review,
        "normal_fp": fp,
        "normal_n": n,
        "mae_h": mean(v["mae_h"] for v in vals),
    }


def _summarize_paired_subset(paired_subset):
    """Aggregate 4-arm paired student metrics across a subset of temperatures (all 10 or 9 excl 26C)."""
    stats = {}
    for arm in ("baseline", "prototype", "temporal", "combined"):
        stats[arm] = {}
        for mode in ("reference", "locked"):
            rows = [v[arm][mode] for v in paired_subset.values()]
            if not rows:
                continue
            fp = sum(x["normal_fp"] for x in rows)
            n = sum(x["normal_n"] for x in rows)
            mae = mean(v[arm]["visual"]["clock_mae_h"] for v in paired_subset.values())
            passed = sum(v[arm]["audit_status"] == "audit_passed" for v in paired_subset.values())
            review = sum(v[arm]["audit_status"] == "needs_review" for v in paired_subset.values())
            cases = {}
            delays_by_sc = defaultdict(list)
            sums_by_sc = defaultdict(Counter)
            for row in rows:
                for sc_name, count in row["by_scenario"].items():
                    for field in ("n", "target_paired", "target_within_6h", "early", "ineligible"):
                        sums_by_sc[sc_name][field] += count[field]
                    dly = count.get("median_target_delay_h")
                    if dly is not None:
                        delays_by_sc[sc_name].append(float(dly))
            for sc_name, c in sums_by_sc.items():
                cases[sc_name] = {
                    **dict(c),
                    "median_of_fold_medians_delay_h": (
                        round(float(median(delays_by_sc[sc_name])), 3) if delays_by_sc[sc_name] else None
                    ),
                }
            stats[arm][mode] = {
                "completed_folds": len(rows),
                "audit_passed_folds": passed,
                "needs_review_folds": review,
                "normal_fp": fp,
                "normal_n": n,
                "clock_mae_h": mae,
                "by_scenario": cases,
            }
    return stats


def report(root, jobs, joint, core_only=False, manifest_fingerprint=None, expected_task_count=None):
    a, b, paired = {}, {}, {}
    for j in jobs:
        d = root / j.key
        if j.key.endswith("/scores"):
            _, fold, model, _ = j.key.split("/")
            a.setdefault(model, {})[fold] = json.loads((d / "metrics.json").read_text())
        elif j.key.startswith("B/"):
            r = json.loads((d / "fold_result.json").read_text())
            t = r["test_temp_c"]
            b.setdefault(r["exp_name"], {})[t] = dict(
                metrics=r["continuous_test"]["locked"],
                audit_status=r["continuous_alarm"]["status"],
                mae_h=r["normal_eval_full"][r["config"]["thermal_branch"]]["mae_h"],
            )
            if r["exp_name"] == "student_mobilenet_distilled":
                paired[t] = json.loads((d / "paired_results.json").read_text())

    joint_result = joint_metrics(joint, require_manifest=True) if joint is not None else None
    run_mode = "core_only_54" if core_only else "full_92"
    exp_tasks = int(expected_task_count if expected_task_count is not None else len(jobs))
    title = "# 双轨核心精简训练报告（54 项，非全量 92 项）" if core_only else "# 双轨全量训练报告"
    lines = [
        title,
        "",
        f"- 运行模式：`{run_mode}` | 任务完成数：{len(jobs)}/{exp_tasks}"
        + (f" | 运行指纹：`{manifest_fingerprint[:16]}`" if manifest_fingerprint else ""),
        "- 验收口径：完成折数仅表示产物完整落盘；质量复核通过折数（`audit_passed`）与需复核折数（`needs_review`）分开统计，且不代表已获板端部署授权。",
        "",
        "## 形态分类",
        "",
        "各日期单独留出。official 使用独立官方测试缓存。主评估采用固定时间步（`dt_mode=fixed`）且与主干监督窗口键严格一致；表中各指标按轨迹等权。",
        "",
        "|模型|留出|窗口数|流式宏 F1|三头宏 F1|四帧宏 F1|流式正常特异度|流式异常召回|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    a_stats = {}
    timing_rows = []
    for model, folds in a.items():
        for fold, m in folds.items():
            s = m["streaming"]["track_balanced"]
            lines.append(
                f"|{model}|{fold}|{m['windows']}|{s['macro_f1']:.2%}|"
                f"{m['ensemble']['track_balanced']['macro_f1']:.2%}|"
                f"{m['four_frame']['track_balanced']['macro_f1']:.2%}|"
                f"{s['normal_specificity']:.2%}|{s['nodal_recall']:.2%}|"
            )
            tc = m.get("timing_controls")
            if isinstance(tc, dict) and "image_raw_dt" in tc and "dt_only_raw" in tc:
                raw_f1 = tc["image_raw_dt"]["streaming"]["track_balanced"]["macro_f1"]
                dt_f1 = tc["dt_only_raw"]["streaming"]["track_balanced"]["macro_f1"]
                timing_rows.append(f"|{model}|{fold}|{s['macro_f1']:.2%}|{raw_f1:.2%}|{dt_f1:.2%}|")
        vals = [m["streaming"]["track_balanced"]["macro_f1"] for k, m in folds.items() if k != "official"]
        if len(vals) == 3:
            a_stats[model] = dict(mean=mean(vals), sd=pstdev(vals))
    lines += ["", "三折流式宏 F1 的等权均值与总体标准差", ""]
    for k, v in a_stats.items():
        lines.append(f"- {k}　{v['mean']:.2%} ± {v['sd']:.2%}")
    if timing_rows:
        lines += [
            "",
            "### 形态轨采集时间对照（同划分同随机种子）",
            "",
            "|模型|留出|图像+固定时间（主表）|图像+原始时间|仅原始时间（零图像）|",
            "|---|---|---:|---:|---:|",
            *timing_rows,
        ]

    lines += [
        "",
        "## 温度发育轨",
        "",
        "按正常胚胎统计整轨误报；同时列出全温度口径与剔除 26 ℃ 开发折后的泛化口径。26 ℃ 留出折扣除了 26 ℃ 图像，但文献速率分支沿用既定 26 ℃ 归一化常数（0.842）。",
        "",
        "|模型|完成折数|复核通过|需复核|全折正常误报|全折 MAE h|剔除 26℃ 误报|剔除 26℃ MAE h|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    b_summary_all, b_summary_no26 = {}, {}
    for k, rows in b.items():
        s_all = _summarize_temperature_rows(rows)
        rows_no26 = {t: v for t, v in rows.items() if not _is_dev_26c(t)}
        s_no26 = _summarize_temperature_rows(rows_no26)
        b_summary_all[k] = s_all
        b_summary_no26[k] = s_no26
        no26_fp = ratio(s_no26["normal_fp"], s_no26["normal_n"]) if s_no26 else "—"
        no26_mae = f"{s_no26['mae_h']:.3f}" if s_no26 else "—"
        lines.append(
            f"|{k}|{s_all['completed_folds']}|{s_all['audit_passed_folds']}|{s_all['needs_review_folds']}|"
            f"{ratio(s_all['normal_fp'], s_all['normal_n'])}|{s_all['mae_h']:.3f}|{no26_fp}|{no26_mae}|"
        )

    paired_no26 = {t: v for t, v in paired.items() if not _is_dev_26c(t)}
    stats = _summarize_paired_subset(paired)
    stats_no26 = _summarize_paired_subset(paired_no26)

    lines += [
        "",
        "## 蒸馏学生四组对照",
        "",
        "固定规则与独立校准分开统计；并列给出全 10 折（461 条）与剔除 26 ℃ 后 9 折（414 条）泛化口径。检出要求目标通道在变化后、正常对照首次报警前触发。",
        "",
        "|组别|规则|完成折数|复核通过|需复核|全折正常误报|全折时钟 MAE h|剔除 26℃ 误报|剔除 26℃ MAE h|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for arm in ("baseline", "prototype", "temporal", "combined"):
        for mode, title_m in (("reference", "固定"), ("locked", "校准")):
            s_all = stats[arm].get(mode)
            s_no26 = stats_no26[arm].get(mode)
            if not s_all:
                continue
            no26_fp = ratio(s_no26["normal_fp"], s_no26["normal_n"]) if s_no26 else "—"
            no26_mae = f"{s_no26['clock_mae_h']:.3f}" if s_no26 else "—"
            lines.append(
                f"|{arm}|{title_m}|{s_all['completed_folds']}|{s_all['audit_passed_folds']}|"
                f"{s_all['needs_review_folds']}|{ratio(s_all['normal_fp'], s_all['normal_n'])}|"
                f"{s_all['clock_mae_h']:.3f}|{no26_fp}|{no26_mae}|"
            )
            for sc_name, m in s_all["by_scenario"].items():
                dly = m.get("median_of_fold_medians_delay_h")
                dly_s = "—" if dly is None else f"{dly:.2f}"
                details.append(
                    f"|{arm}|{title_m}|{sc_name}|{ratio(m['target_paired'], m['n'])}|"
                    f"{ratio(m['target_within_6h'], m['n'])}|{m['early']}|{dly_s}|{m['ineligible']}|"
                )
    lines += [
        "",
        "|组别|规则|模拟变化|目标通道配对检出|六小时内检出|提前报警|中位延迟 h|无法评估|",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *details,
        "",
        "每折的首次报警、配对检出延迟与复核警告见对应目录。多种模拟共享正常轨迹。26 ℃ 已用于开发分析。",
        "",
        "## 同一胚胎的双轨联合筛查",
        "",
    ]
    if joint_result is None:
        lines += ["缺少同一胚胎的配对预测与真实标签，联合误报率和检出率暂缺。"]
    else:
        j = joint_result
        lines += [
            f"配对文件：`{j['joint_csv_path']}`（行数 {j['joint_row_count']}，SHA-256 `{j['joint_csv_sha256']}`）。",
            f"任一轨触发时报警。正常误报 {ratio(j['fp'], j['normal'])}，异常检出 {ratio(j['tp'], j['abnormal'])}。",
            f"仅形态轨 {j['morph_only']}，仅温度轨 {j['tempo_only']}，两轨均报 {j['both']}，均未报 {j['neither']}。",
        ]

    result = dict(
        run_mode=run_mode,
        expected_task_count=exp_tasks,
        completed_task_count=len(jobs),
        manifest_fingerprint=manifest_fingerprint,
        morphology=a,
        lodo=a_stats,
        temperature=b,
        temperature_summary_all=b_summary_all,
        temperature_summary_excl_26C=b_summary_no26,
        paired_by_temperature=paired,
        paired_totals=stats,
        paired_totals_excl_26C=stats_no26,
        joint=joint_result,
    )
    (root / "dual_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    report_name = "双轨核心精简训练报告.md" if core_only else "双轨全量训练报告.md"
    report_path = root / report_name
    report_path.write_text("\n".join(lines) + "\n")
    return report_path

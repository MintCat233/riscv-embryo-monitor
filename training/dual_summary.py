"""Report per-trajectory alarms, morphology windows and genuinely paired observations separately."""
from collections import Counter, defaultdict
import csv
import json
from statistics import mean, pstdev


def joint_metrics(path):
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
    return {k:counts[k] for k in ("normal","abnormal","tp","fp","both","morph_only","tempo_only","neither")}


def ratio(n, total):
    return f"{n}/{total} ({100*n/total:.1f}%)" if total else "—"


def report(root, jobs, joint):
    a, b, paired = {}, {}, {}
    for j in jobs:
        d = root/j.key
        if j.key.endswith("/scores"):
            _, fold, model, _ = j.key.split("/")
            a.setdefault(model,{})[fold] = json.loads((d/"metrics.json").read_text())
        elif j.key.startswith("B/"):
            r = json.loads((d/"fold_result.json").read_text())
            t = r["test_temp_c"]
            b.setdefault(r["exp_name"], {})[t] = dict(
                metrics=r["continuous_test"]["locked"], audit_status=r["continuous_alarm"]["status"],
                mae_h=r["normal_eval_full"][r["config"]["thermal_branch"]]["mae_h"])
            if r["exp_name"] == "student_mobilenet_distilled":
                paired[t] = json.loads((d/"paired_results.json").read_text())
    joint_result = joint_metrics(joint)
    lines = ["# 双轨全量训练报告", "", "## 形态分类", "",
             "各日期单独留出。official 使用独立官方测试缓存。表中各指标按轨迹等权。", "",
             "|模型|留出|窗口数|流式宏 F1|三头宏 F1|四帧宏 F1|流式正常特异度|流式异常召回|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    a_stats = {}
    for model, folds in a.items():
        for fold, m in folds.items():
            s = m["streaming"]["track_balanced"]
            lines.append(f"|{model}|{fold}|{m['windows']}|{s['macro_f1']:.2%}|"
                         f"{m['ensemble']['track_balanced']['macro_f1']:.2%}|"
                         f"{m['four_frame']['track_balanced']['macro_f1']:.2%}|"
                         f"{s['normal_specificity']:.2%}|{s['nodal_recall']:.2%}|")
        vals = [m["streaming"]["track_balanced"]["macro_f1"] for k,m in folds.items() if k!="official"]
        if len(vals)==3:
            a_stats[model] = dict(mean=mean(vals), sd=pstdev(vals))
    lines += ["", "三折流式宏 F1 的等权均值与总体标准差", ""]
    for k,v in a_stats.items():
        lines.append(f"- {k}　{v['mean']:.2%} ± {v['sd']:.2%}")
    lines += ["", "## 温度发育轨", "", "按正常胚胎统计整轨误报。各组只使用内部校准规则。", "",
              "|模型|温度折数|正常整轨误报|各折平均绝对差 h|需复核折数|","|---|---:|---:|---:|---:|"]
    for k, rows in b.items():
        fp = sum(v["metrics"]["normal_fp"] for v in rows.values())
        n = sum(v["metrics"]["normal_n"] for v in rows.values())
        lines.append(f"|{k}|{len(rows)}|{ratio(fp,n)}|{mean(v['mae_h'] for v in rows.values()):.3f}|"
                     f"{sum(v['audit_status']=='needs_review' for v in rows.values())}|")
    lines += ["", "## 蒸馏学生四组对照", "", "固定规则与独立校准分开统计。检出要求目标通道在变化后、正常对照首次报警前触发。", "",
              "|组别|规则|正常误报|时钟平均绝对差 h|需复核折数|","|---|---|---:|---:|---:|"]
    details, stats = [], {}
    for arm in ("baseline","prototype","temporal","combined"):
        stats[arm] = {}
        for mode, title in (("reference","固定"),("locked","校准")):
            rows = [v[arm][mode] for v in paired.values()]
            fp, n = sum(x["normal_fp"] for x in rows), sum(x["normal_n"] for x in rows)
            mae = mean(v[arm]["visual"]["clock_mae_h"] for v in paired.values())
            warnings = sum(v[arm]["audit_status"]=="needs_review" for v in paired.values())
            lines.append(f"|{arm}|{title}|{ratio(fp,n)}|{mae:.3f}|{warnings}|")
            cases = defaultdict(Counter)
            for row in rows:
                for name, count in row["by_scenario"].items():
                    for field in ("n","target_paired","target_within_6h","early","ineligible"):
                        cases[name][field] += count[field]
            stats[arm][mode] = dict(normal_fp=fp,normal_n=n, by_scenario=cases)
            for k,m in cases.items():
                details.append(f"|{arm}|{title}|{k}|{ratio(m['target_paired'],m['n'])}|"
                               f"{ratio(m['target_within_6h'],m['n'])}|{m['early']}|{m['ineligible']}|")
    lines += ["", "|组别|规则|模拟变化|目标通道配对检出|六小时内检出|提前报警|无法评估|",
              "|---|---|---|---:|---:|---:|---:|", *details, "",
              "每折的首次报警、配对检出延迟与复核警告见对应目录。多种模拟共享正常轨迹。26 ℃ 已用于开发分析。", "",
              "## 同一胚胎的双轨联合筛查",""]
    if joint_result is None:
        lines += ["缺少同一胚胎的配对预测与真实标签，联合误报率和检出率暂缺。"]
    else:
        j=joint_result
        lines += [f"任一轨触发时报警。正常误报 {ratio(j['fp'],j['normal'])}，异常检出 {ratio(j['tp'],j['abnormal'])}。",
                  f"仅形态轨 {j['morph_only']}，仅温度轨 {j['tempo_only']}，两轨均报 {j['both']}，均未报 {j['neither']}。"]
    result = dict(morphology=a, lodo=a_stats, temperature=b, paired_by_temperature=paired,
                  paired_totals=stats, joint=joint_result)
    (root/"dual_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    (root/"双轨全量训练报告.md").write_text("\n".join(lines)+"\n")

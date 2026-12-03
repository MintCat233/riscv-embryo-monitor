"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  XCircle,
} from "lucide-react";
import type {
  BackendResult,
  ConversionReport,
  ModelSpec,
  PredictionRecord,
  ResultViewState,
  SampleItem,
} from "@/types/edge";
import { formatLabelName, formatPct } from "@/lib/format";

interface ResultsPanelProps {
  selectedSample: SampleItem | null;
  activeResult: PredictionRecord | null;
  resultState: ResultViewState;
  conversionReport: ConversionReport | undefined;
  modelSpec?: ModelSpec;
  latestBoardLog?: string | null;
  isBoardBackend?: boolean;
}

const STATE_LABEL: Record<ResultViewState, string> = {
  idle: "尚未运行",
  running: "计算中",
  complete: "已完成",
  history: "历史记录",
  failed: "运行失败",
};

function formatBackendTitle(item: BackendResult): string {
  if (item.backend === "k230_board") return "CanMV K230 实物推理";
  if (item.backend === "simulator") {
    return item.quant_type === "float32" ? "K230 浮点模拟" : "K230 KPU 量化模拟";
  }
  if (item.backend === "onnx") return "ONNX Runtime 导出模型";
  return "PyTorch 原模型";
}

export function ResultsPanel({
  selectedSample,
  activeResult,
  resultState,
  conversionReport,
  modelSpec,
  latestBoardLog,
  isBoardBackend,
}: ResultsPanelProps) {
  const [runningSec, setRunningSec] = useState(0);

  useEffect(() => {
    if (resultState !== "running") {
      setRunningSec(0);
      return;
    }
    const t0 = Date.now();
    const id = window.setInterval(() => {
      setRunningSec(Math.floor((Date.now() - t0) / 1000));
    }, 1000);
    return () => window.clearInterval(id);
  }, [resultState]);
  const targetFrame =
    selectedSample && selectedSample.frames.length > 0
      ? selectedSample.frames[selectedSample.frames.length - 1]
      : null;

  const referenceLabel = selectedSample
    ? formatLabelName(selectedSample.label)
    : activeResult
      ? formatLabelName(activeResult.label)
      : null;

  const isMultimodal =
    Boolean(modelSpec?.id?.toLowerCase().includes("multimodal")) ||
    Boolean(activeResult?.model?.toLowerCase().includes("multimodal")) ||
    Boolean(activeResult?.results?.some((r) => Boolean(r.multimodal)));

  const kmodelBytes =
    conversionReport?.kmodel_bytes ??
    modelSpec?.board_kmodel_bytes ??
    modelSpec?.kmodel_bytes ??
    undefined;

  return (
    <section className="min-w-0 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Header */}
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-[var(--green)]" />
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">
            推理结果
          </h2>
        </div>
        <span
          className={`rounded px-2 py-0.5 text-[11px] font-medium whitespace-nowrap ${
            resultState === "failed"
              ? "bg-[var(--danger-soft)] text-[var(--danger)]"
              : resultState === "complete"
                ? "bg-[var(--green-soft)] text-[var(--green)]"
                : resultState === "history"
                  ? "bg-[var(--amber-soft)] text-[var(--amber)]"
                  : "bg-[#f1f3f0] text-[var(--ink)]"
          }`}
        >
          {STATE_LABEL[resultState]}
        </span>
      </div>

      {/* Reference Annotation / Multimodal Physical Context */}
      {isMultimodal ? (
        selectedSample && (
          <div className="mb-3.5 rounded-lg border border-[var(--line)] bg-[#f4f6f2] p-3">
            <span className="block text-[11px] text-[var(--muted)]">
              多模态物理参照
              {targetFrame ? ` · 判定帧 LO${targetFrame.frame_index}` : ""}
            </span>
            <div className="mt-1.5 grid grid-cols-2 gap-2 text-xs">
              <div>
                <span className="block text-[10px] text-[var(--muted)]">
                  实测水温 / 培养时长
                </span>
                <strong className="font-mono text-sm font-semibold text-[var(--ink)]">
                  {(selectedSample.temp_c ?? 28.0).toFixed(1)}°C ·{" "}
                  {(selectedSample.relative_time_s / 3600).toFixed(1)} h
                </strong>
              </div>
              <div>
                <span className="block text-[10px] text-[var(--muted)]">
                  理论发育参考 (s_env)
                </span>
                <strong className="font-mono text-sm font-semibold text-[var(--green)]">
                  {selectedSample.expected_stage_h !== undefined
                    ? `${selectedSample.expected_stage_h.toFixed(1)} h`
                    : "运行后计算"}
                </strong>
              </div>
            </div>
            <small className="mt-1.5 block text-[10px] text-[var(--muted)]">
              {selectedSample.is_synthetic_arrest
                ? "反事实停滞演示样本：中后期图像冻结而时钟继续推进，预期 s_vis 明显落后于 s_env"
                : "点击左侧“开始推理”查看视觉发育进度 s_vis、水温预期 s_env 及偏差 Δs"}
            </small>
          </div>
        )
      ) : (
        referenceLabel && (
          <div className="mb-3.5 rounded-lg border border-[var(--line)] bg-[#f4f6f2] p-3">
            <span className="block text-[11px] text-[var(--muted)]">
              人工标注参照
              {targetFrame ? ` · 判定帧 ${targetFrame.frame_index}` : ""}
            </span>
            <strong
              className={`my-0.5 block text-lg font-semibold ${
                referenceLabel === "NODAL"
                  ? "text-[var(--amber)]"
                  : "text-[var(--ink)]"
              }`}
            >
              {referenceLabel}
            </strong>
            <small className="block text-[10px] text-[var(--muted)]">
              官方 matvey_relabel_json，含人工与时间规则重标注
            </small>
          </div>
        )
      )}

      {/* Result Cards */}
      {resultState === "running" ? (
        <div className="rounded-lg border border-dashed border-[var(--line-strong)] px-3 py-7 text-center text-xs text-[var(--muted)]">
          <div className="font-medium text-[var(--ink)]">
            {isBoardBackend
              ? `CanMV K230 实物推理中… 已耗时 ${runningSec}s`
              : `正在推理… 已耗时 ${runningSec}s`}
          </div>
          {isBoardBackend && latestBoardLog ? (
            <div className="mt-2 truncate rounded bg-[var(--surface-subtle)] px-2 py-1 font-mono text-[10px] text-[var(--green)]">
              最新板端进度：{latestBoardLog}
            </div>
          ) : null}
        </div>
      ) : activeResult && activeResult.results.length > 0 ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-1">
          {activeResult.results.map((item) => {
            const title = formatBackendTitle(item);
            const expected = formatLabelName(activeResult.label);
            const matched = item.predicted_class === expected;
            const isNodal = item.predicted_class === "NODAL";
            const mm = item.multimodal;
            const itemIsMultimodal = Boolean(mm) || isMultimodal;

            if (itemIsMultimodal) {
              const absZ = mm ? Math.abs(mm.z_score) : null;
              const tempoAlert = mm
                ? (absZ ?? 0) > 2.0
                : item.predicted_class === "NODAL";
              const verdictTitle = !tempoAlert
                ? "发育节律正常"
                : mm && mm.residual_h > 0
                  ? "发育超前 / 水温偏高预警"
                  : mm
                    ? "发育滞后 / 停育预警"
                    : "发育节律异常告警";
              const verdictColor = !tempoAlert
                ? "text-[var(--green)]"
                : mm && mm.residual_h > 0
                  ? "text-[var(--amber)]"
                  : "text-[var(--danger)]";
              const hasProto =
                mm?.proto_cos_dist !== undefined && mm?.proto_cos_dist !== null;
              const morphAlert =
                hasProto &&
                mm?.proto_p95 !== undefined &&
                mm?.proto_p95 !== null &&
                mm.proto_p95 > 0 &&
                (mm.proto_cos_dist as number) > mm.proto_p95;

              return (
                <article
                  key={`${activeResult.id}-${item.backend}`}
                  className="rounded-lg border border-[var(--line)] bg-white p-3.5"
                >
                  <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--muted)]">
                    <span className="font-medium text-[var(--ink)]">
                      {title}
                    </span>
                    <span className="tabular-nums">
                      {item.elapsed_seconds.toFixed(2)} s
                    </span>
                  </div>

                  {/* 1. 节律诊断结论 */}
                  <div
                    className={`mt-2.5 mb-2.5 text-lg font-semibold tracking-tight ${verdictColor}`}
                  >
                    {verdictTitle}
                  </div>

                  {mm ? (
                    <div className="space-y-2 text-xs">
                      {/* 2. 视觉发育进度 s_vis vs 水温预期进度 s_env */}
                      <div className="grid grid-cols-2 gap-2">
                        <div className="rounded-md bg-[var(--surface-subtle)] p-2 ring-1 ring-inset ring-[var(--line)]">
                          <div className="text-[10px] text-[var(--muted)]">
                            视觉发育进度 (s_vis)
                          </div>
                          <div className="font-mono text-base font-semibold text-[var(--ink)]">
                            {mm.stage_vis_h.toFixed(2)} h
                          </div>
                        </div>
                        <div className="rounded-md bg-[var(--surface-subtle)] p-2 ring-1 ring-inset ring-[var(--line)]">
                          <div className="text-[10px] text-[var(--muted)]">
                            水温预期 ({mm.temp_c.toFixed(1)}°C)
                          </div>
                          <div className="font-mono text-base font-semibold text-[var(--green)]">
                            {mm.stage_env_h.toFixed(2)} h
                          </div>
                        </div>
                      </div>

                      {/* 3. 进度偏差 Δs 与正常允许范围 ±σ */}
                      <div className="rounded-md bg-[var(--surface-subtle)] p-2 text-[11px] ring-1 ring-inset ring-[var(--line)]">
                        <div className="flex items-baseline justify-between">
                          <span className="text-[var(--muted)]">
                            进度偏差 (s_vis − s_env)
                          </span>
                          <span
                            className={`font-mono font-semibold ${
                              tempoAlert
                                ? "text-[var(--danger)]"
                                : "text-[var(--ink)]"
                            }`}
                          >
                            {mm.residual_h >= 0 ? "+" : ""}
                            {mm.residual_h.toFixed(2)} h
                          </span>
                        </div>
                        <div className="mt-1 text-[10px] text-[var(--muted)]">
                          正常允许 ±{mm.sigma_h.toFixed(2)} h · 偏离{" "}
                          <span className="font-mono text-[var(--ink)]">
                            {(absZ ?? 0).toFixed(2)}σ
                          </span>
                          （超过 2.0σ 触发告警）
                        </div>
                      </div>

                      {/* 4. 同阶段形态偏离（轨道 2 原型距离） */}
                      {hasProto && (
                        <div className="flex items-center justify-between rounded-md bg-[var(--surface-subtle)] px-2 py-1.5 text-[11px] ring-1 ring-inset ring-[var(--line)]">
                          <span className="text-[var(--muted)]">
                            同阶段形态偏离
                          </span>
                          <span className="flex items-center gap-1.5">
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                morphAlert
                                  ? "bg-[var(--amber-soft)] text-[var(--amber)]"
                                  : "bg-[var(--green-soft)] text-[var(--green)]"
                              }`}
                            >
                              {morphAlert ? "形态偏离预警" : "形态正常"}
                            </span>
                            <span className="font-mono text-[10px] text-[var(--muted)]">
                              {(mm.proto_cos_dist as number).toFixed(3)}
                              {mm.proto_p95
                                ? ` / ${mm.proto_p95.toFixed(3)}`
                                : ""}
                            </span>
                          </span>
                        </div>
                      )}

                      <div className="text-[10px] text-[var(--muted)]">
                        培养时长 {mm.t_elapsed_h.toFixed(1)} h · 非线性发育倍速{" "}
                        {mm.rate_sharpe.toFixed(3)}×
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {(
                        [
                          { key: "NORMAL" as const, label: "节律正常倾向" },
                          { key: "NODAL" as const, label: "节律异常告警倾向" },
                        ] as const
                      ).map(({ key, label }) => {
                        const score = item.scores[key];
                        return (
                          <div key={key}>
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-medium text-[var(--ink)]">
                                {label}
                              </span>
                              <span className="tabular-nums text-[var(--muted)]">
                                {formatPct(score)}
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#eef2ed]">
                              <div
                                className={`h-full rounded-full transition-all duration-300 ${
                                  key === "NODAL"
                                    ? "bg-[#b49b74]"
                                    : "bg-[#67907c]"
                                }`}
                                style={{
                                  width: `${Math.max(0, Math.min(100, score * 100))}%`,
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                      <p className="text-[10px] text-[var(--muted)]">
                        更新开发板 board_agent_wifi.py 后即可同步展示 s_vis / s_env 发育小时数明细。
                      </p>
                    </div>
                  )}

                  <div className="mt-3 border-t border-[var(--line)] pt-2 text-[10px] leading-relaxed text-[var(--muted)]">
                    <div>{item.execution}</div>
                    {item.board_infer_ms !== undefined &&
                      item.board_infer_ms !== null && (
                        <div>
                          板端预处理{" "}
                          {item.board_preprocess_ms !== undefined &&
                          item.board_preprocess_ms !== null
                            ? `${Math.round(item.board_preprocess_ms)} ms · `
                            : ""}
                          推理 {(item.board_infer_ms / 1000).toFixed(2)} s
                          {item.board_load_ms
                            ? ` · 加载 ${Math.round(item.board_load_ms)} ms`
                            : ""}
                        </div>
                      )}
                  </div>
                </article>
              );
            }

            return (
              <article
                key={`${activeResult.id}-${item.backend}`}
                className="rounded-lg border border-[var(--line)] bg-white p-3.5"
              >
                <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--muted)]">
                  <span className="font-medium text-[var(--ink)]">{title}</span>
                  <span className="tabular-nums">
                    {item.elapsed_seconds.toFixed(2)} s
                  </span>
                </div>

                <div
                  className={`mt-2.5 mb-1.5 text-2xl font-semibold tracking-tight ${
                    isNodal ? "text-[var(--amber)]" : "text-[var(--green)]"
                  }`}
                >
                  {item.predicted_class}
                </div>

                <div
                  className={`mb-2.5 inline-flex items-center gap-1 text-[11px] font-medium ${
                    matched ? "text-[var(--green)]" : "text-[var(--danger)]"
                  }`}
                >
                  {matched ? (
                    <CheckCircle2 className="h-3.5 w-3.5" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5" />
                  )}
                  <span>{matched ? "与人工标注一致" : "与人工标注不一致"}</span>
                </div>

                {(["NORMAL", "NODAL"] as const).map((cls) => {
                  const score = item.scores[cls];
                  return (
                    <div key={cls} className="mt-2">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-medium text-[var(--ink)]">
                          {cls}
                        </span>
                        <span className="tabular-nums text-[var(--muted)]">
                          {formatPct(score)}
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#eef2ed]">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            cls === "NODAL" ? "bg-[#b49b74]" : "bg-[#67907c]"
                          }`}
                          style={{
                            width: `${Math.max(0, Math.min(100, score * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}

                <div className="mt-3 border-t border-[var(--line)] pt-2 text-[10px] leading-relaxed text-[var(--muted)]">
                  <div>{item.execution}</div>
                  {item.simulator_seconds !== undefined && (
                    <div>模拟计算 {item.simulator_seconds.toFixed(2)} s</div>
                  )}
                  {item.board_infer_ms !== undefined &&
                    item.board_infer_ms !== null && (
                      <div>
                        板端预处理{" "}
                        {item.board_preprocess_ms !== undefined &&
                        item.board_preprocess_ms !== null
                          ? `${Math.round(item.board_preprocess_ms)} ms · `
                          : ""}
                        推理 {(item.board_infer_ms / 1000).toFixed(2)} s
                        {item.board_load_ms
                          ? ` · 加载 ${Math.round(item.board_load_ms)} ms`
                          : ""}
                      </div>
                    )}
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="rounded-lg border border-dashed border-[var(--line)] px-3 py-9 text-center text-xs text-[var(--muted)]">
          尚未运行
        </div>
      )}

      {/* Backend Score Difference */}
      {!isMultimodal &&
        activeResult?.absolute_nodal_score_difference !== undefined && (
        <div className="mt-3 rounded-md bg-[#edf4ef] px-3 py-2 text-[11px] font-medium text-[var(--green)]">
          双后端 NODAL 分数差：
          {(activeResult.absolute_nodal_score_difference * 100).toFixed(4)}{" "}
          个百分点
        </div>
      )}

      {/* Conversion & Execution Info */}
      <details className="group mt-4 border-t border-[var(--line)] pt-3 text-[11px] text-[var(--muted)]">
        <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[var(--ink)]">
          <span>转换核对与执行信息</span>
          <ChevronDown className="h-3.5 w-3.5 text-[var(--muted)] transition-transform group-open:rotate-180" />
        </summary>

        <div className="mt-2.5 space-y-2 leading-relaxed">
          {conversionReport ? (
            <>
              <p className="text-[var(--ink)]">
                {conversionReport.quant_type === "float32"
                  ? "浮点 · RISC-V CPU / StackVM 路径"
                  : `量化 · KPU + CPU/VM · 激活 ${conversionReport.quant_type} / 权重 ${conversionReport.w_quant_type ?? "—"}`}
              </p>
              <p>
                {conversionReport.validation_samples !== undefined ? (
                  <>
                    {conversionReport.validation_samples} 个开发验证时点 ·
                    分类一致率{" "}
                    {conversionReport.class_agreement !== undefined
                      ? formatPct(conversionReport.class_agreement)
                      : "—"}
                    <br />
                    最大分数差{" "}
                    {conversionReport.max_abs_score_error !== undefined
                      ? `${(conversionReport.max_abs_score_error * 100).toFixed(4)} 个百分点`
                      : "—"}
                    <br />
                  </>
                ) : null}
                模型体积{" "}
                {kmodelBytes !== undefined
                  ? `${(kmodelBytes / 1048576).toFixed(2)} MiB`
                  : "—"}
              </p>
              {modelSpec?.notes && <p>{modelSpec.notes}</p>}
              {conversionReport.quality_gate &&
                !conversionReport.quality_gate.passed && (
                  <p className="flex items-center gap-1.5 rounded bg-[var(--amber-soft)] px-2 py-1 text-[var(--amber)]">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                    <span>量化精度未达预设门槛。</span>
                  </p>
                )}
            </>
          ) : modelSpec ? (
            <>
              <p className="text-[var(--ink)]">
                {modelSpec.title}（
                {modelSpec.input_contract === "single"
                  ? "单帧输入契约"
                  : "4 帧因果输入契约"}
                ）
              </p>
              <p>
                来源：
                {modelSpec.source === "k230_board"
                  ? "CanMV K230 开发板实时上报"
                  : modelSpec.source === "registry"
                    ? "本地动态注册目录"
                    : "保留基准模型"}
                {kmodelBytes !== undefined
                  ? ` · 体积 ${(kmodelBytes / 1048576).toFixed(2)} MiB`
                  : ""}
                {modelSpec.quant_type ? ` · 精度 ${modelSpec.quant_type}` : ""}
              </p>
              {modelSpec.notes && <p>{modelSpec.notes}</p>}
            </>
          ) : (
            <p>转换报告待核对</p>
          )}
        </div>
      </details>
    </section>
  );
}

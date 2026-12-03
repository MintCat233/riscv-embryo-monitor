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
import { formatLabelName, formatPct, sanitizeUiText } from "@/lib/format";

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
  idle: "未运行",
  running: "运行中",
  complete: "已完成",
  history: "历史记录",
  failed: "运行失败",
};

function formatBackendTitle(item: BackendResult): string {
  if (item.backend === "k230_board") return "CanMV K230 实物推理";
  if (item.backend === "simulator") {
    return item.quant_type === "float32" ? "K230 浮点模拟" : "K230 KPU 量化模拟";
  }
  if (item.backend === "onnx") return "ONNX Runtime 模型";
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
    <section className="min-w-0 rounded-[12px] border-[0.5px] border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Header */}
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 shrink-0 text-[var(--green)]" />
          <h2 className="text-[14px] font-semibold text-[var(--ink)]">
            推理结果
          </h2>
        </div>
        <span
          className={`rounded-[4px] px-2 py-0.5 text-[12px] font-medium whitespace-nowrap ${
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

      {/* Reference Context */}
      {isMultimodal ? (
        selectedSample && (
          <div className="mb-3.5 rounded-[8px] border-[0.5px] border-[var(--line)] bg-[#f4f6f2] p-3">
            <div className="mb-2 flex items-center justify-between gap-2 text-[12px] text-[var(--muted)]">
              <span>多模态物理参照</span>
              {targetFrame ? (
                <span className="tabular-nums">判定帧 LO{targetFrame.frame_index}</span>
              ) : null}
            </div>
            <div className="grid grid-cols-2 gap-3 text-[12px]">
              <div>
                <span className="block text-[var(--muted)]">水温 / 培养时长</span>
                <strong className="mt-0.5 block font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                  {(selectedSample.temp_c ?? 28.0).toFixed(1)}°C /{" "}
                  {(selectedSample.relative_time_s / 3600).toFixed(1)} h
                </strong>
              </div>
              <div>
                <span className="block text-[var(--muted)]">理论发育 s_env</span>
                <strong className="mt-0.5 block font-mono text-[14px] font-semibold tabular-nums text-[var(--green)]">
                  {selectedSample.expected_stage_h !== undefined
                    ? `${selectedSample.expected_stage_h.toFixed(1)} h`
                    : "待计算"}
                </strong>
              </div>
            </div>
            {selectedSample.is_synthetic_arrest ? (
              <div className="mt-2 text-[12px] text-[var(--amber)]">
                反事实停滞对照样本
              </div>
            ) : null}
          </div>
        )
      ) : (
        referenceLabel && (
          <div className="mb-3.5 flex items-center justify-between gap-3 rounded-[8px] border-[0.5px] border-[var(--line)] bg-[#f4f6f2] px-3 py-2.5">
            <div>
              <span className="block text-[12px] text-[var(--muted)]">
                参考标注
                {targetFrame ? `（#${targetFrame.frame_index}）` : ""}
              </span>
            </div>
            <strong
              className={`text-[14px] font-semibold ${
                referenceLabel === "NODAL"
                  ? "text-[var(--amber)]"
                  : "text-[var(--ink)]"
              }`}
            >
              {referenceLabel}
            </strong>
          </div>
        )
      )}

      {/* Result Cards */}
      {resultState === "running" ? (
        <div className="rounded-[8px] border-[0.5px] border-dashed border-[var(--line-strong)] px-3 py-7 text-center text-[12px] text-[var(--muted)]">
          <div className="font-medium tabular-nums text-[var(--ink)]">
            {isBoardBackend
              ? `K230 实物推理中（已耗时 ${runningSec}s）`
              : `推理中（已耗时 ${runningSec}s）`}
          </div>
          {isBoardBackend && latestBoardLog ? (
            <div className="mt-2 truncate rounded-[6px] bg-[var(--surface-subtle)] px-2.5 py-1 font-mono text-[12px] text-[var(--green)]">
              {latestBoardLog}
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
                  ? "发育超前预警"
                  : mm
                    ? "发育滞后 / 停育预警"
                    : "发育节律异常";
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
                  className="rounded-[8px] border-[0.5px] border-[var(--line)] bg-white p-3.5"
                >
                  <div className="flex items-center justify-between gap-2 text-[12px] text-[var(--muted)]">
                    <span className="font-medium text-[var(--ink)]">
                      {title}
                    </span>
                    <span className="tabular-nums">
                      {item.elapsed_seconds.toFixed(2)} s
                    </span>
                  </div>

                  {/* Primary Verdict */}
                  <div
                    className={`mt-2 mb-3 text-[20px] font-semibold tracking-tight ${verdictColor}`}
                  >
                    {verdictTitle}
                  </div>

                  {mm ? (
                    <div className="space-y-2 text-[12px]">
                      {/* s_vis vs s_env */}
                      <div className="grid grid-cols-2 gap-2">
                        <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-2.5">
                          <div className="text-[var(--muted)]">
                            视觉进度 s_vis
                          </div>
                          <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                            {mm.stage_vis_h.toFixed(2)} h
                          </div>
                        </div>
                        <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-2.5">
                          <div className="text-[var(--muted)]">
                            水温预期 s_env
                          </div>
                          <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--green)]">
                            {mm.stage_env_h.toFixed(2)} h
                          </div>
                        </div>
                      </div>

                      {/* Residual & Sigma */}
                      <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-2.5">
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="text-[var(--muted)]">
                            进度偏差 Δs
                          </span>
                          <span
                            className={`font-mono text-[14px] font-semibold tabular-nums ${
                              tempoAlert
                                ? "text-[var(--danger)]"
                                : "text-[var(--ink)]"
                            }`}
                          >
                            {mm.residual_h >= 0 ? "+" : ""}
                            {mm.residual_h.toFixed(2)} h
                          </span>
                        </div>
                        <div className="mt-1 flex items-center justify-between gap-2 text-[var(--muted)]">
                          <span className="tabular-nums">
                            容差 ±{mm.sigma_h.toFixed(2)} h
                          </span>
                          <span className="font-mono tabular-nums text-[var(--ink)]">
                            {(absZ ?? 0).toFixed(2)}σ（阈值 2.0σ）
                          </span>
                        </div>
                      </div>

                      {/* Morph Distance */}
                      {hasProto && (
                        <div className="flex items-center justify-between gap-2 rounded-[6px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] px-2.5 py-2">
                          <span className="text-[var(--muted)]">形态偏离</span>
                          <span className="flex items-center gap-2">
                            <span
                              className={`rounded-[4px] px-1.5 py-0.5 font-medium ${
                                morphAlert
                                  ? "bg-[var(--amber-soft)] text-[var(--amber)]"
                                  : "bg-[var(--green-soft)] text-[var(--green)]"
                              }`}
                            >
                              {morphAlert ? "偏离预警" : "正常"}
                            </span>
                            <span className="font-mono tabular-nums text-[var(--muted)]">
                              {(mm.proto_cos_dist as number).toFixed(3)}
                              {mm.proto_p95
                                ? ` / ${mm.proto_p95.toFixed(3)}`
                                : ""}
                            </span>
                          </span>
                        </div>
                      )}

                      <div className="flex items-center justify-between gap-2 text-[var(--muted)] tabular-nums">
                        <span>水温 {mm.temp_c.toFixed(1)}°C</span>
                        <span>培养 {mm.t_elapsed_h.toFixed(1)} h</span>
                        <span>倍速 {mm.rate_sharpe.toFixed(2)}×</span>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-2 text-[12px]">
                      {(
                        [
                          { key: "NORMAL" as const, label: "节律正常倾向" },
                          { key: "NODAL" as const, label: "节律异常倾向" },
                        ] as const
                      ).map(({ key, label }) => {
                        const score = item.scores[key];
                        return (
                          <div key={key}>
                            <div className="flex items-center justify-between">
                              <span className="font-medium text-[var(--ink)]">
                                {label}
                              </span>
                              <span className="tabular-nums text-[var(--muted)]">
                                {formatPct(score)}
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#eef2ed]">
                              <div
                                className={`h-full rounded-full ${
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
                      <p className="text-[var(--muted)]">
                        当前板端仅返回概率，未回传小时数明细。
                      </p>
                    </div>
                  )}

                  <div className="mt-3 border-t-[0.5px] border-[var(--line)] pt-2 text-[12px] text-[var(--muted)]">
                    <div>{sanitizeUiText(item.execution)}</div>
                    {item.board_infer_ms !== undefined &&
                      item.board_infer_ms !== null && (
                        <div className="mt-0.5 tabular-nums">
                          {item.board_preprocess_ms !== undefined &&
                          item.board_preprocess_ms !== null
                            ? `预处理 ${Math.round(item.board_preprocess_ms)} ms / `
                            : ""}
                          推理 {(item.board_infer_ms / 1000).toFixed(2)} s
                          {item.board_load_ms
                            ? ` / 加载 ${Math.round(item.board_load_ms)} ms`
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
                className="rounded-[8px] border-[0.5px] border-[var(--line)] bg-white p-3.5"
              >
                <div className="flex items-center justify-between gap-2 text-[12px] text-[var(--muted)]">
                  <span className="font-medium text-[var(--ink)]">{title}</span>
                  <span className="tabular-nums">
                    {item.elapsed_seconds.toFixed(2)} s
                  </span>
                </div>

                <div
                  className={`mt-2 mb-1.5 text-[20px] font-semibold tracking-tight ${
                    isNodal ? "text-[var(--amber)]" : "text-[var(--green)]"
                  }`}
                >
                  {item.predicted_class}
                </div>

                <div
                  className={`mb-2.5 inline-flex items-center gap-1.5 text-[12px] font-medium ${
                    matched ? "text-[var(--green)]" : "text-[var(--danger)]"
                  }`}
                >
                  {matched ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <XCircle className="h-3.5 w-3.5 shrink-0" />
                  )}
                  <span>{matched ? "与参考标注一致" : "与参考标注不一致"}</span>
                </div>

                {(["NORMAL", "NODAL"] as const).map((cls) => {
                  const score = item.scores[cls];
                  return (
                    <div key={cls} className="mt-2">
                      <div className="flex items-center justify-between text-[12px]">
                        <span className="font-medium text-[var(--ink)]">
                          {cls}
                        </span>
                        <span className="tabular-nums text-[var(--muted)]">
                          {formatPct(score)}
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#eef2ed]">
                        <div
                          className={`h-full rounded-full ${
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

                <div className="mt-3 border-t-[0.5px] border-[var(--line)] pt-2 text-[12px] text-[var(--muted)]">
                  <div>{sanitizeUiText(item.execution)}</div>
                  {item.simulator_seconds !== undefined && (
                    <div className="mt-0.5 tabular-nums">
                      模拟计算 {item.simulator_seconds.toFixed(2)} s
                    </div>
                  )}
                  {item.board_infer_ms !== undefined &&
                    item.board_infer_ms !== null && (
                      <div className="mt-0.5 tabular-nums">
                        {item.board_preprocess_ms !== undefined &&
                        item.board_preprocess_ms !== null
                          ? `预处理 ${Math.round(item.board_preprocess_ms)} ms / `
                          : ""}
                        推理 {(item.board_infer_ms / 1000).toFixed(2)} s
                        {item.board_load_ms
                          ? ` / 加载 ${Math.round(item.board_load_ms)} ms`
                          : ""}
                      </div>
                    )}
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <div className="rounded-[8px] border-[0.5px] border-dashed border-[var(--line)] px-3 py-9 text-center text-[12px] text-[var(--muted)]">
          未运行
        </div>
      )}

      {/* Backend Score Difference */}
      {!isMultimodal &&
        activeResult?.absolute_nodal_score_difference !== undefined && (
          <div className="mt-3 rounded-[6px] bg-[#edf4ef] px-3 py-2 text-[12px] font-medium tabular-nums text-[var(--green)]">
            双后端 NODAL 概率差：
            {(activeResult.absolute_nodal_score_difference * 100).toFixed(4)} 个百分点
          </div>
        )}

      {/* Conversion & Execution Info */}
      <details className="group mt-4 border-t-[0.5px] border-[var(--line)] pt-3 text-[12px] text-[var(--muted)]">
        <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[var(--ink)]">
          <span>模型部署信息</span>
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--muted)] group-open:rotate-180" />
        </summary>

        <div className="mt-2.5 space-y-1.5 leading-relaxed">
          {conversionReport ? (
            <>
              <p className="text-[var(--ink)]">
                {conversionReport.quant_type === "float32"
                  ? "FP32 / RISC-V CPU + StackVM"
                  : `量化部署（激活 ${conversionReport.quant_type}，权重 ${conversionReport.w_quant_type ?? "—"}）`}
              </p>
              <p className="tabular-nums">
                {conversionReport.validation_samples !== undefined ? (
                  <>
                    验证样本 {conversionReport.validation_samples} 个，一致率{" "}
                    {conversionReport.class_agreement !== undefined
                      ? formatPct(conversionReport.class_agreement)
                      : "—"}
                    ，最大差值{" "}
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
              {modelSpec?.notes && <p>{sanitizeUiText(modelSpec.notes)}</p>}
              {conversionReport.quality_gate &&
                !conversionReport.quality_gate.passed && (
                  <p className="flex items-center gap-1.5 rounded-[4px] bg-[var(--amber-soft)] px-2 py-1 text-[var(--amber)]">
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                    <span>量化精度未达预设阈值</span>
                  </p>
                )}
            </>
          ) : modelSpec ? (
            <>
              <p className="text-[var(--ink)]">
                {sanitizeUiText(modelSpec.title)}（
                {modelSpec.input_contract === "single" ? "单帧输入" : "4 帧窗口"}
                ）
              </p>
              <p className="tabular-nums">
                来源：
                {modelSpec.source === "k230_board"
                  ? "K230 板端上报"
                  : modelSpec.source === "registry"
                    ? "本地注册目录"
                    : "基准模型"}
                {kmodelBytes !== undefined
                  ? `，体积 ${(kmodelBytes / 1048576).toFixed(2)} MiB`
                  : ""}
                {modelSpec.quant_type ? `，精度 ${modelSpec.quant_type}` : ""}
              </p>
              {modelSpec.notes && <p>{sanitizeUiText(modelSpec.notes)}</p>}
            </>
          ) : (
            <p>暂无转换报告</p>
          )}
        </div>
      </details>
    </section>
  );
}

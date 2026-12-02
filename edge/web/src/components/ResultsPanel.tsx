"use client";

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
}: ResultsPanelProps) {
  const targetFrame =
    selectedSample && selectedSample.frames.length > 0
      ? selectedSample.frames[selectedSample.frames.length - 1]
      : null;

  const referenceLabel = selectedSample
    ? formatLabelName(selectedSample.label)
    : activeResult
      ? formatLabelName(activeResult.label)
      : null;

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

      {/* Reference Annotation */}
      {referenceLabel && (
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
      )}

      {/* Result Cards */}
      {resultState === "running" ? (
        <div className="rounded-lg border border-dashed border-[var(--line-strong)] px-3 py-9 text-center text-xs text-[var(--muted)]">
          正在推理…
        </div>
      ) : activeResult && activeResult.results.length > 0 ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-1">
          {activeResult.results.map((item) => {
            const title = formatBackendTitle(item);
            const expected = formatLabelName(activeResult.label);
            const matched = item.predicted_class === expected;
            const isNodal = item.predicted_class === "NODAL";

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
      {activeResult?.absolute_nodal_score_difference !== undefined && (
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

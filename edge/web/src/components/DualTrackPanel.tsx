"use client";

import { useEffect, useState } from "react";
import { Activity, Cpu, Layers, Play, ShieldCheck, Thermometer } from "lucide-react";
import type {
  BoardInfo,
  DiagnosisQuadrant,
  DualTrackAnalyzeResult,
  DualTrackBackend,
  DualTrackInfo,
  SampleItem,
} from "@/types/edge";

interface DualTrackPanelProps {
  info: DualTrackInfo | null;
  boardInfo: BoardInfo | null;
  latestBoardLog?: string | null;
  selectedSample: SampleItem | null;
  result: DualTrackAnalyzeResult | null;
  loading: boolean;
  error: string | null;
  onRun: (tempC: number, backend: DualTrackBackend) => void;
}

const TEMP_PRESETS = [21, 26, 28, 31, 36];

const QUADRANTS: Array<{
  key: DiagnosisQuadrant;
  title: string;
  desc: string;
  tone: "green" | "amber" | "danger";
}> = [
  {
    key: "healthy",
    title: "正常健康发育",
    desc: "表型正常 · 节律正常",
    tone: "green",
  },
  {
    key: "latent_morph_defect",
    title: "隐性形态畸形预警",
    desc: "轨道A检出Nodal · 节律未停",
    tone: "amber",
  },
  {
    key: "tempo_or_thermal_alert",
    title: "早期停育 / 控温异常",
    desc: "外形尚未溃解 · 轨道B滞后",
    tone: "amber",
  },
  {
    key: "compound_high_risk",
    title: "高危复合异常（双轨共证）",
    desc: "Nodal畸形 + 发育阶段滞后",
    tone: "danger",
  },
];

export function DualTrackPanel({
  info,
  boardInfo,
  latestBoardLog,
  selectedSample,
  result,
  loading,
  error,
  onRun,
}: DualTrackPanelProps) {
  const [tempC, setTempC] = useState<number>(info?.default_temp_c ?? 28.0);
  const [dtBackend, setDtBackend] = useState<DualTrackBackend>("pytorch");
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  const boardOnline = Boolean(boardInfo?.online);
  const boardModels = boardInfo?.models ?? [];
  const boardHasDual =
    boardOnline &&
    boardModels.some((m) => !m.toLowerCase().includes("multimodal") && m !== "single") &&
    boardModels.some((m) => m.toLowerCase().includes("multimodal"));

  useEffect(() => {
    if (selectedSample?.temp_c !== undefined) {
      setTempC(selectedSample.temp_c);
    } else if (info?.default_temp_c) {
      setTempC(info.default_temp_c);
    }
  }, [selectedSample?.temp_c, info?.default_temp_c]);

  useEffect(() => {
    if (boardHasDual) {
      setDtBackend("k230_board");
    } else if (!boardOnline && dtBackend === "k230_board") {
      setDtBackend("pytorch");
    }
  }, [boardHasDual, boardOnline, dtBackend]);

  useEffect(() => {
    if (!loading) {
      setElapsedSec(0);
      return;
    }
    const t0 = Date.now();
    const id = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - t0) / 1000));
    }, 1000);
    return () => window.clearInterval(id);
  }, [loading]);

  const localAvailable = Boolean(info?.available);
  const backendReady = dtBackend === "k230_board" ? boardHasDual : localAvailable;
  const canRun = backendReady && Boolean(selectedSample) && !loading;

  return (
    <section className="mt-5 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Header & Controls */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[var(--green)]" />
            <h2 className="text-[15px] font-semibold text-[var(--ink)]">
              双轨协同诊断工作区
            </h2>
          </div>
          {result?.execution_label ? (
            <span
              className={`rounded-md px-2.5 py-0.5 text-[11px] font-medium ${
                result.execution_backend === "k230_board"
                  ? "bg-[var(--green-soft)] text-[var(--green)]"
                  : "bg-[#f1f3f0] text-[var(--muted)]"
              }`}
            >
              {result.execution_backend === "k230_board"
                ? `实测来源：${result.execution_label}`
                : `计算来源：${result.execution_label}`}
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-white px-2 py-1 text-xs">
            <Cpu className="h-3.5 w-3.5 text-[var(--green)]" />
            <select
              aria-label="双轨执行设备"
              value={dtBackend}
              disabled={loading}
              onChange={(e) => setDtBackend(e.target.value as DualTrackBackend)}
              className="bg-transparent text-xs text-[var(--ink)] outline-none disabled:opacity-50"
            >
              <option value="k230_board" disabled={!boardHasDual}>
                {boardHasDual
                  ? "CanMV K230 实物开发板（真实双轨）"
                  : boardOnline
                    ? "CanMV K230（板端缺少双轨模型）"
                    : "CanMV K230 实物开发板（离线）"}
              </option>
              <option value="pytorch" disabled={!localAvailable}>
                本机 CPU · PyTorch（快速预览）
              </option>
            </select>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-xs">
            <Thermometer className="h-3.5 w-3.5 text-[var(--green)]" />
            <span className="text-[var(--muted)]">模拟水温</span>
            <input
              type="range"
              min={18}
              max={36}
              step={0.5}
              value={tempC}
              disabled={!backendReady || loading}
              onChange={(e) => setTempC(Number(e.target.value))}
              className="h-1.5 w-24 accent-[var(--green)]"
              aria-label="模拟培养水温"
            />
            <span className="w-12 text-right font-mono font-semibold text-[var(--ink)]">
              {tempC.toFixed(1)}°C
            </span>
            <div className="hidden items-center gap-1 sm:flex">
              {TEMP_PRESETS.map((t) => (
                <button
                  key={t}
                  type="button"
                  disabled={!backendReady || loading}
                  onClick={() => setTempC(t)}
                  className={`rounded px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                    Math.abs(tempC - t) < 0.01
                      ? "bg-[var(--green)] text-white"
                      : "bg-white text-[var(--muted)] ring-1 ring-inset ring-[var(--line)] hover:text-[var(--ink)]"
                  }`}
                >
                  {t}°
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            disabled={!canRun}
            onClick={() => onRun(tempC, dtBackend)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--green)] px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-[var(--green-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Play className="h-3.5 w-3.5" />
            <span>
              {loading
                ? `双轨计算中 (${elapsedSec}s)…`
                : dtBackend === "k230_board"
                  ? "在 K230 运行双轨"
                  : "本机快速运行双轨"}
            </span>
          </button>
        </div>
      </div>

      {loading && dtBackend === "k230_board" ? (
        <div className="mb-3 rounded-lg border border-[#b8d5c6] bg-[var(--green-soft)] px-3 py-2 text-xs text-[var(--green)]">
          <div className="font-medium">
            K230 实物板端正在依次执行轨道 A 与轨道 B（已耗时 {elapsedSec}s，每完成 1 帧自动汇报进度）…
          </div>
          {latestBoardLog ? (
            <div className="mt-0.5 truncate font-mono text-[11px] opacity-85">
              最新板端进度：{latestBoardLog}
            </div>
          ) : null}
        </div>
      ) : null}

      {error ? (
        <div className="mb-3 rounded-lg border border-[#e7c4bd] bg-[var(--danger-soft)] px-3 py-2 text-xs text-[var(--danger)]">
          {error}
        </div>
      ) : null}

      {/* Main 3-Column Dual-Track View */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Track A Card */}
        <div className="rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-2 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4 text-[var(--green)]" />
              <h3 className="text-xs font-semibold text-[var(--ink)]">
                轨道 A · 去捷径蒸馏表型轨
              </h3>
            </div>
            <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-[var(--muted)] ring-1 ring-inset ring-[var(--line)]">
              v2_mobilenet_distilled
            </span>
          </div>

          {result ? (
            <div className="space-y-2.5 text-xs">
              <div className="flex items-baseline justify-between">
                <span className="text-[var(--muted)]">表型判定</span>
                <span
                  className={`rounded-md px-2 py-0.5 font-semibold ${
                    result.track_a.predicted_class === "NODAL"
                      ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                      : "bg-[var(--green-soft)] text-[var(--green)]"
                  }`}
                >
                  {result.track_a.predicted_class}（
                  {(
                    result.track_a.scores[result.track_a.predicted_class] * 100
                  ).toFixed(2)}
                  %）
                </span>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-[var(--muted)]">
                  <span>NORMAL {(result.track_a.scores.NORMAL * 100).toFixed(1)}%</span>
                  <span>NODAL {(result.track_a.scores.NODAL * 100).toFixed(1)}%</span>
                </div>
                <div className="flex h-2 overflow-hidden rounded-full bg-[#e4eae6]">
                  <div
                    className="bg-[var(--green)] transition-all"
                    style={{ width: `${result.track_a.scores.NORMAL * 100}%` }}
                  />
                  <div
                    className="bg-[var(--danger)] transition-all"
                    style={{ width: `${result.track_a.scores.NODAL * 100}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1.5 rounded-md bg-white p-2 text-[11px] ring-1 ring-inset ring-[var(--line)]">
                <div>
                  <div className="text-[var(--muted)]">校准 Logits</div>
                  <div className="font-mono text-[var(--ink)]">
                    [{result.track_a.logits[0].toFixed(2)},{" "}
                    {result.track_a.logits[1].toFixed(2)}]
                  </div>
                </div>
                <div>
                  <div className="text-[var(--muted)]">官方参考标注</div>
                  <div className="font-medium text-[var(--ink)]">
                    {result.reference_label ?? "未标注"}
                    {result.reference_label
                      ? result.reference_label === result.track_a.predicted_class
                        ? " ✓"
                        : " ✗"
                      : ""}
                  </div>
                </div>
              </div>

              <div className="text-[11px] text-[var(--muted)]">
                早帧基线：{result.track_a.matched_well_baseline ?? "零基线回退"} ·{" "}
                {result.frames_used} 帧流式
              </div>
            </div>
          ) : (
            <div className="space-y-1.5 text-xs text-[var(--muted)]">
              <p>
                官方 17,029 窗独立测试宏 F1{" "}
                <strong className="text-[var(--ink)]">
                  {info?.track_a.official_test_macro_f1_pct ?? "—"}%
                </strong>
                ，A 排难例 210423/A001 命中{" "}
                <strong className="text-[var(--ink)]">
                  {info?.track_a.a001_challenge_hits ?? "—"}
                </strong>
                。
              </p>
              <p className="text-[11px]">
                点击右上角“运行双轨协同互证”，实时在当前选中胚胎上与多模态轨道联合验证。
              </p>
            </div>
          )}
        </div>

        {/* Track B Card */}
        <div className="rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-2 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Activity className="h-4 w-4 text-[var(--green)]" />
              <h3 className="text-xs font-semibold text-[var(--ink)]">
                轨道 B · 10 温度多模态时钟轨
              </h3>
            </div>
            <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-[var(--muted)] ring-1 ring-inset ring-[var(--line)]">
              Sharpe-Schoolfield
            </span>
          </div>

          {result ? (
            (() => {
              const tb = result.track_b;
              const absZ = Math.abs(tb.z_score);
              const tempoAlert = absZ > 2.0;
              const tempoVerdict = !tempoAlert
                ? {
                    label: "发育节律正常",
                    cls: "bg-[var(--green-soft)] text-[var(--green)]",
                  }
                : tb.residual_h < 0
                  ? {
                      label: "发育滞后 / 停育预警",
                      cls: "bg-[var(--danger-soft)] text-[var(--danger)]",
                    }
                  : {
                      label: "发育超前 / 水温偏高预警",
                      cls: "bg-[var(--amber-soft)] text-[var(--amber)]",
                    };
              const morphAlert =
                tb.proto_p95 > 0 && tb.proto_cos_dist > tb.proto_p95;

              return (
                <div className="space-y-2.5 text-xs">
                  {/* 1. 节律诊断结论 */}
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-[var(--muted)]">节律判定</span>
                    <span
                      className={`rounded-md px-2 py-0.5 font-semibold ${tempoVerdict.cls}`}
                    >
                      {tempoVerdict.label}
                    </span>
                  </div>

                  {/* 2. 视觉发育进度 s_vis vs 水温预期进度 s_env */}
                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-md bg-white p-2 ring-1 ring-inset ring-[var(--line)]">
                      <div className="text-[10px] text-[var(--muted)]">
                        视觉发育进度 (s_vis)
                      </div>
                      <div className="font-mono text-base font-semibold text-[var(--ink)]">
                        {tb.stage_vis_h.toFixed(2)} h
                      </div>
                    </div>
                    <div className="rounded-md bg-white p-2 ring-1 ring-inset ring-[var(--line)]">
                      <div className="text-[10px] text-[var(--muted)]">
                        水温预期进度 ({tb.temp_c.toFixed(1)}°C)
                      </div>
                      <div className="font-mono text-base font-semibold text-[var(--green)]">
                        {tb.s_env_sharpe_h.toFixed(2)} h
                      </div>
                    </div>
                  </div>

                  {/* 3. 进度偏差 Δs 与正常允许范围 ±σ */}
                  <div className="rounded-md bg-white p-2 text-[11px] ring-1 ring-inset ring-[var(--line)]">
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
                        {tb.residual_h >= 0 ? "+" : ""}
                        {tb.residual_h.toFixed(2)} h
                      </span>
                    </div>
                    <div className="mt-1 text-[10px] text-[var(--muted)]">
                      正常允许范围 ±{tb.sigma_h.toFixed(2)} h · 偏离{" "}
                      <span className="font-mono text-[var(--ink)]">
                        {absZ.toFixed(2)}σ
                      </span>
                      （超过 2.0σ 触发告警）
                    </div>
                  </div>

                  {/* 4. 同阶段形态偏离（轨道 2 原型距离） */}
                  <div className="flex items-center justify-between rounded-md bg-white px-2 py-1.5 text-[11px] ring-1 ring-inset ring-[var(--line)]">
                    <span className="text-[var(--muted)]">同阶段形态偏离</span>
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
                        {tb.proto_cos_dist.toFixed(3)} / {tb.proto_p95.toFixed(3)}
                      </span>
                    </span>
                  </div>

                  {/* 5. 辅助参考小字 */}
                  <div className="text-[10px] leading-relaxed text-[var(--muted)]">
                    非线性发育倍速 {tb.rate_sharpe.toFixed(3)}× · 线性积温参考{" "}
                    {tb.s_env_eat_h.toFixed(1)} h · 培养时长{" "}
                    {tb.t_elapsed_h.toFixed(1)} h
                  </div>
                </div>
              );
            })()
          ) : (
            <div className="space-y-1.5 text-xs text-[var(--muted)]">
              <p>
                KonDATA 10 温度留一（LOTO）MAE{" "}
                <strong className="text-[var(--ink)]">
                  {info?.track_b.loto_10fold_mae_h ?? "—"} h
                </strong>
                （线性积温 {info?.track_b.loto_eat_mae_h ?? "—"} h，无温度{" "}
                {info?.track_b.loto_notemp_mae_h ?? "—"} h）。
              </p>
              <p className="text-[11px]">
                停滞 6h 检出 AUC{" "}
                <strong className="text-[var(--ink)]">
                  {info?.track_b.arrest_6h_auc ?? "—"}
                </strong>
                （早期拼接捷径反证组仅{" "}
                <strong className="text-[var(--danger)]">
                  {info?.track_b.shortcut_counterproof_arrest_auc ?? "—"}
                </strong>
                ）。
              </p>
            </div>
          )}
        </div>

        {/* 2x2 Matrix & Cross-Dataset Evidence Card */}
        <div className="rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold text-[var(--ink)]">
              2×2 综合孵化诊断矩阵
            </h3>
            {result ? (
              <span className="font-mono text-[10px] text-[var(--muted)]">
                {result.total_ms.toFixed(0)} ms
              </span>
            ) : null}
          </div>

          <div className="mb-2.5 grid grid-cols-2 gap-1.5">
            {QUADRANTS.map((q) => {
              const active = result?.diagnosis.quadrant === q.key;
              const activeClass =
                q.tone === "green"
                  ? "border-[var(--green)] bg-[var(--green-soft)] text-[var(--green)]"
                  : q.tone === "amber"
                    ? "border-[var(--amber)] bg-[var(--amber-soft)] text-[var(--amber)]"
                    : "border-[var(--danger)] bg-[var(--danger-soft)] text-[var(--danger)]";
              return (
                <div
                  key={q.key}
                  className={`rounded-md border px-2 py-1.5 text-[11px] transition-all ${
                    active
                      ? `${activeClass} font-semibold shadow-xs`
                      : "border-[var(--line)] bg-white text-[var(--muted)] opacity-70"
                  }`}
                >
                  <div className="leading-tight">{q.title}</div>
                  <div className="mt-0.5 text-[10px] opacity-85">{q.desc}</div>
                </div>
              );
            })}
          </div>

          {result ? (
            <div className="rounded-md bg-white p-2 text-[11px] leading-relaxed text-[var(--ink)] ring-1 ring-inset ring-[var(--line)]">
              <div className="font-semibold">{result.diagnosis.title}</div>
              <div className="mt-0.5 text-[var(--muted)]">
                {result.diagnosis.action}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}

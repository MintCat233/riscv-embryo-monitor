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
import { sanitizeUiText } from "@/lib/format";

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

const TEMP_PRESETS = [21, 26, 28, 31];

const QUADRANTS: Array<{
  key: DiagnosisQuadrant;
  title: string;
  desc: string;
  tone: "green" | "amber" | "danger";
}> = [
  {
    key: "healthy",
    title: "未触发报警",
    desc: "两轨均未报警",
    tone: "green",
  },
  {
    key: "latent_morph_defect",
    title: "隐性形态异常",
    desc: "轨道 A 检出 Nodal，轨道 B 未报警",
    tone: "amber",
  },
  {
    key: "tempo_or_thermal_alert",
    title: "节律或控温异常",
    desc: "表型正常，轨道 B 偏离",
    tone: "amber",
  },
  {
    key: "compound_high_risk",
    title: "复合高危异常",
    desc: "形态与节律均报警",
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
    boardModels.some(
      (m) => !m.toLowerCase().includes("multimodal") && m !== "single"
    ) &&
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
    <section className="mt-5 rounded-[12px] border-[0.5px] border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Header & Controls */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 shrink-0 text-[var(--green)]" />
            <h2 className="text-[14px] font-semibold text-[var(--ink)]">
              双轨协同诊断
            </h2>
          </div>
          {result?.execution_label ? (
            <span
              className={`rounded-[4px] px-2 py-0.5 text-[12px] font-medium ${
                result.execution_backend === "k230_board"
                  ? "bg-[var(--green-soft)] text-[var(--green)]"
                  : "bg-[#f1f3f0] text-[var(--muted)]"
              }`}
            >
              {sanitizeUiText(result.execution_label)}
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex h-9 items-center gap-1.5 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 text-[12px]">
            <Cpu className="h-3.5 w-3.5 shrink-0 text-[var(--green)]" />
            <select
              aria-label="双轨执行设备"
              value={dtBackend}
              disabled={loading}
              onChange={(e) => setDtBackend(e.target.value as DualTrackBackend)}
              className="bg-transparent text-[12px] text-[var(--ink)] outline-none disabled:opacity-50"
            >
              <option value="k230_board" disabled={!boardHasDual}>
                {boardHasDual
                  ? "CanMV K230 实物开发板"
                  : boardOnline
                    ? "CanMV K230（缺少双轨模型）"
                    : "CanMV K230（离线）"}
              </option>
              <option value="pytorch" disabled={!localAvailable}>
                本机 CPU PyTorch
              </option>
            </select>
          </div>

          <div className="flex h-9 items-center gap-2 rounded-[6px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] px-2.5 text-[12px]">
            <Thermometer className="h-3.5 w-3.5 shrink-0 text-[var(--green)]" />
            <span className="text-[var(--muted)]">水温</span>
            <input
              type="range"
              min={18}
              max={36}
              step={0.5}
              value={tempC}
              disabled={!backendReady || loading}
              onChange={(e) => setTempC(Number(e.target.value))}
              className="h-1.5 w-20 accent-[var(--green)]"
              aria-label="培养水温"
            />
            <span className="w-12 text-right font-mono font-semibold tabular-nums text-[var(--ink)]">
              {tempC.toFixed(1)}°C
            </span>
            <div className="hidden items-center gap-1 sm:flex">
              {TEMP_PRESETS.map((t) => (
                <button
                  key={t}
                  type="button"
                  disabled={!backendReady || loading}
                  onClick={() => setTempC(t)}
                  className={`h-6 rounded-[4px] px-1.5 text-[12px] font-medium tabular-nums transition-colors duration-[250ms] ease-out ${
                    Math.abs(tempC - t) < 0.01
                      ? "bg-[var(--green)] text-white"
                      : "border-[0.5px] border-[var(--line)] bg-white text-[var(--muted)] hover:text-[var(--ink)]"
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
            className="inline-flex h-9 items-center gap-1.5 rounded-[6px] bg-[var(--green)] px-3.5 text-[12px] font-medium text-white transition-colors duration-[250ms] ease-out hover:bg-[var(--green-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Play className="h-3.5 w-3.5 shrink-0" />
            <span>
              {loading
                ? `运行中（${elapsedSec}s）`
                : dtBackend === "k230_board"
                  ? "K230 运行双轨"
                  : "运行双轨"}
            </span>
          </button>
        </div>
      </div>

      {loading && dtBackend === "k230_board" ? (
        <div className="mb-3 rounded-[8px] border-[0.5px] border-[#b8d5c6] bg-[var(--green-soft)] px-3 py-2 text-[12px] text-[var(--green)]">
          <div className="font-medium tabular-nums">
            K230 实物板端依次执行轨道 A 与轨道 B（已耗时 {elapsedSec}s）
          </div>
          {latestBoardLog ? (
            <div className="mt-0.5 truncate font-mono opacity-85">
              {latestBoardLog}
            </div>
          ) : null}
        </div>
      ) : null}

      {error ? (
        <div className="mb-3 rounded-[8px] border-[0.5px] border-[#e7c4bd] bg-[var(--danger-soft)] px-3 py-2 text-[12px] text-[var(--danger)]">
          {error}
        </div>
      ) : null}

      {/* Main 3-Column Dual-Track View */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* Track A Card */}
        <div className="rounded-[8px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4 shrink-0 text-[var(--green)]" />
              <h3 className="text-[14px] font-semibold text-[var(--ink)]">
                轨道 A 表型轨
              </h3>
            </div>
            <span className="rounded-[4px] border-[0.5px] border-[var(--line)] bg-white px-2 py-0.5 font-mono text-[12px] text-[var(--muted)]">
              去捷径蒸馏
            </span>
          </div>

          {result && result.diagnosis.morph_alert === null ? (
            <div>缺少匹配的形态基线，本次仅评估节律。</div>
          ) : result ? (
            <div className="space-y-2.5 text-[12px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[var(--muted)]">表型判定</span>
                <span
                  className={`rounded-[4px] px-2 py-0.5 font-semibold tabular-nums ${
                    result.track_a.predicted_class === "NODAL"
                      ? "bg-[var(--danger-soft)] text-[var(--danger)]"
                      : "bg-[var(--green-soft)] text-[var(--green)]"
                  }`}
                >
                  {result.track_a.predicted_class}{" "}
                  {(
                    result.track_a.scores[result.track_a.predicted_class] * 100
                  ).toFixed(2)}
                  %
                </span>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between tabular-nums text-[var(--muted)]">
                  <span>
                    NORMAL {(result.track_a.scores.NORMAL * 100).toFixed(1)}%
                  </span>
                  <span>
                    NODAL {(result.track_a.scores.NODAL * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex h-2 overflow-hidden rounded-full bg-[#e4eae6]">
                  <div
                    className="bg-[var(--green)]"
                    style={{ width: `${result.track_a.scores.NORMAL * 100}%` }}
                  />
                  <div
                    className="bg-[var(--danger)]"
                    style={{ width: `${result.track_a.scores.NODAL * 100}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                <div>
                  <div className="text-[var(--muted)]">校准 Logits</div>
                  <div className="mt-0.5 font-mono tabular-nums text-[var(--ink)]">
                    [{result.track_a.logits[0].toFixed(2)},{" "}
                    {result.track_a.logits[1].toFixed(2)}]
                  </div>
                </div>
                <div>
                  <div className="text-[var(--muted)]">参考标注</div>
                  <div className="mt-0.5 font-medium text-[var(--ink)]">
                    {result.reference_label ?? "未标注"}
                    {result.reference_label
                      ? result.reference_label === result.track_a.predicted_class
                        ? " ✓"
                        : " ✗"
                      : ""}
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 text-[var(--muted)]">
                <span className="truncate">
                  基线：{result.track_a.matched_well_baseline ?? "零基线"}
                </span>
                <span className="shrink-0 tabular-nums">
                  {result.frames_used} 帧流式
                </span>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-2 text-[12px]">
              <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                <div className="text-[var(--muted)]">独立测试宏 F1</div>
                <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                  {info?.track_a.official_test_macro_f1_pct ?? "—"}%
                </div>
              </div>
              <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                <div className="text-[var(--muted)]">A 排挑战命中</div>
                <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                  {info?.track_a.a001_challenge_hits ?? "—"}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Track B Card */}
        <div className="rounded-[8px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Activity className="h-4 w-4 shrink-0 text-[var(--green)]" />
              <h3 className="text-[14px] font-semibold text-[var(--ink)]">
                轨道 B 发育时钟轨
              </h3>
            </div>
            <span className="rounded-[4px] border-[0.5px] border-[var(--line)] bg-white px-2 py-0.5 font-mono text-[12px] text-[var(--muted)]">
              10 温度多模态
            </span>
          </div>

          {result && result.diagnosis.tempo_alert === null ? (
            <div>节律不可评估。{result.diagnosis.action}</div>
          ) : result ? (
            (() => {
              const tb = result.track_b;
              const absZ = Math.abs(tb.z_score);
              const tempoAlert = result.diagnosis.tempo_alert;
              const tempoVerdict = tempoAlert
                ? { label: "序列预警", cls: "bg-[var(--danger-soft)] text-[var(--danger)]" }
                : { label: tb.eligible_frames < 3 ? "有效帧不足" : "本窗口未报警",
                    cls: "bg-[var(--green-soft)] text-[var(--green)]" };
              const morphAlert = tb.proto_cos_dist != null && tb.proto_p95 != null &&
                tb.proto_p95 > 0 && tb.proto_cos_dist > tb.proto_p95;

              return (
                <div className="space-y-2.5 text-[12px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[var(--muted)]">节律判定</span>
                    <span
                      className={`rounded-[4px] px-2 py-0.5 font-semibold ${tempoVerdict.cls}`}
                    >
                      {tempoVerdict.label}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                      <div className="text-[var(--muted)]">视觉进度 s_vis</div>
                      <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                        {tb.stage_vis_h.toFixed(2)} h
                      </div>
                    </div>
                    <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                      <div className="text-[var(--muted)]">
                        水温预期 s_env
                      </div>
                      <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--green)]">
                        {(tb.stage_env_h ?? tb.s_env_sharpe_h).toFixed(2)} h
                      </div>
                    </div>
                  </div>

                  <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-[var(--muted)]">进度偏差 Δs</span>
                      <span
                        className={`font-mono text-[14px] font-semibold tabular-nums ${
                          tempoAlert
                            ? "text-[var(--danger)]"
                            : "text-[var(--ink)]"
                        }`}
                      >
                        {tb.residual_h >= 0 ? "+" : ""}
                        {tb.residual_h.toFixed(2)} h
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between gap-2 text-[var(--muted)] tabular-nums">
                      <span>容差 ±{tb.sigma_h.toFixed(2)} h</span>
                      <span className="font-mono text-[var(--ink)]">
                        {absZ.toFixed(2)}σ（末帧）
                      </span>
                    </div>
                  </div>

                  {tb.prototype_enabled && tb.proto_cos_dist != null && tb.proto_p95 != null ? (
                  <div className="flex items-center justify-between gap-2 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 py-2">
                    <span className="text-[var(--muted)]">形态偏离</span>
                    <span className="flex items-center gap-2">
                      <span
                        className={`rounded-[4px] px-1.5 py-0.5 font-medium ${
                          morphAlert
                            ? "bg-[var(--amber-soft)] text-[var(--amber)]"
                            : "bg-[var(--green-soft)] text-[var(--green)]"
                        }`}
                      >
                        {morphAlert ? "末帧越界" : "末帧未越界"}
                      </span>
                      <span className="font-mono tabular-nums text-[var(--muted)]">
                        {tb.proto_cos_dist.toFixed(3)} / {tb.proto_p95.toFixed(3)}
                      </span>
                    </span>
                  </div> ) : <div>仅筛查节律，未评估阶段原型</div>}

                  <div className="flex items-center justify-between gap-2 tabular-nums text-[var(--muted)]">
                    <span>倍速 {(tb.reference_rate ?? tb.rate_sharpe).toFixed(2)}×</span>
                    <span>线性参考 {tb.s_env_eat_h.toFixed(1)} h</span>
                    <span>培养 {tb.t_elapsed_h.toFixed(1)} h</span>
                  </div>
                </div>
              );
            })()
          ) : (
            <div className="grid grid-cols-2 gap-2 text-[12px]">
              <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                <div className="text-[var(--muted)]">10 温度留一 MAE</div>
                <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                  {info?.track_b.loto_10fold_mae_h ?? "—"} h
                </div>
              </div>
              <div className="rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5">
                <div className="text-[var(--muted)]">停滞 6h 检出 AUC</div>
                <div className="mt-0.5 font-mono text-[14px] font-semibold tabular-nums text-[var(--ink)]">
                  {info?.track_b.arrest_6h_auc ?? "—"}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* 2x2 Matrix Card */}
        <div className="rounded-[8px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-4">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h3 className="text-[14px] font-semibold text-[var(--ink)]">
              2×2 综合诊断矩阵
            </h3>
            {result ? (
              <span className="font-mono text-[12px] tabular-nums text-[var(--muted)]">
                {result.total_ms.toFixed(0)} ms
              </span>
            ) : null}
          </div>

          <div className="grid grid-cols-2 gap-2">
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
                  className={`rounded-[6px] border-[0.5px] px-2.5 py-2 text-[12px] ${
                    active
                      ? `${activeClass} font-semibold shadow-xs`
                      : "border-[var(--line)] bg-white text-[var(--muted)] opacity-75"
                  }`}
                >
                  <div className="leading-snug">{q.title}</div>
                  <div className="mt-0.5 font-normal opacity-85">{q.desc}</div>
                </div>
              );
            })}
          </div>

          {result ? (
            <div className="mt-2.5 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white p-2.5 text-[12px] leading-relaxed text-[var(--ink)]">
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

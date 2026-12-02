"use client";

import { Cpu, FlaskConical, Loader2, Play, Server } from "lucide-react";
import type { BackendKey, DatasetMeta, ModelKey, SampleItem } from "@/types/edge";
import { formatTrackCompact, formatTrackDot } from "@/lib/format";

interface ControlSidebarProps {
  tracks: string[];
  selectedTrack: string;
  onSelectTrack: (trackId: string) => void;
  selectedSample: SampleItem | null;
  dataset: DatasetMeta | null;
  availableModels: ModelKey[];
  model: ModelKey;
  onSelectModel: (model: ModelKey) => void;
  backend: BackendKey;
  onSelectBackend: (backend: BackendKey) => void;
  hasSimulatorReport: boolean;
  remoteHost?: string;
  running: boolean;
  canRun: boolean;
  onRun: () => void;
  statusMessage: string;
  statusError: boolean;
}

export function ControlSidebar({
  tracks,
  selectedTrack,
  onSelectTrack,
  selectedSample,
  dataset,
  availableModels,
  model,
  onSelectModel,
  backend,
  onSelectBackend,
  hasSimulatorReport,
  remoteHost,
  running,
  canRun,
  onRun,
  statusMessage,
  statusError,
}: ControlSidebarProps) {
  const datasetText =
    dataset?.purpose === "official_test_demo_only"
      ? "EmbryoNet 官方青鳉测试集 · 演示子集"
      : "开发验证集";

  return (
    <aside className="rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Sample Section */}
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-[var(--green)]" />
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">
            观察样本
          </h2>
        </div>
        <span className="rounded bg-[#f1f3f0] px-2 py-0.5 text-[11px] font-medium text-[var(--ink)]">
          {tracks.length} 个体
        </span>
      </div>

      <label
        htmlFor="track-select"
        className="mb-1.5 block text-xs font-medium text-[var(--muted)]"
      >
        胚胎个体
      </label>
      <select
        id="track-select"
        value={selectedTrack}
        disabled={running || tracks.length === 0}
        onChange={(e) => onSelectTrack(e.target.value)}
        className="w-full rounded-md border border-[var(--line)] bg-white px-2.5 py-2 text-xs text-[var(--ink)] transition-colors hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {tracks.map((trackId, index) => (
          <option key={trackId} value={trackId}>
            {String(index + 1).padStart(2, "0")} · {formatTrackCompact(trackId)}
          </option>
        ))}
      </select>

      <div className="mt-3 space-y-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-2.5 text-[11px]">
        <div className="break-all font-medium text-[var(--ink)]">
          {selectedSample
            ? `${selectedSample.experiment} / ${formatTrackDot(selectedSample.track_id)}`
            : "未选择样本"}
        </div>
        <div className="text-[var(--muted)]">{datasetText}</div>
      </div>

      <hr className="my-5 border-0 border-t border-[var(--line)]" />

      {/* Inference Settings */}
      <div className="mb-4 flex items-center gap-2">
        <Cpu className="h-4 w-4 text-[var(--green)]" />
        <h2 className="text-[15px] font-semibold text-[var(--ink)]">
          推理设置
        </h2>
      </div>

      <label
        htmlFor="model-select"
        className="mb-1.5 block text-xs font-medium text-[var(--muted)]"
      >
        模型
      </label>
      <select
        id="model-select"
        value={model}
        disabled={running}
        onChange={(e) => onSelectModel(e.target.value as ModelKey)}
        className="w-full rounded-md border border-[var(--line)] bg-white px-2.5 py-2 text-xs text-[var(--ink)] transition-colors hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {(availableModels.length > 0 ? availableModels : (["gru_dt", "single"] as ModelKey[])).map(
          (m) => (
            <option key={m} value={m}>
              {m === "gru_dt"
                ? "多帧 · MobileNetV2 + Δt-GRU"
                : "单帧 · MobileNetV2 + 时间"}
            </option>
          )
        )}
      </select>

      <label
        htmlFor="backend-select"
        className="mb-1.5 mt-4 block text-xs font-medium text-[var(--muted)]"
      >
        执行方式
      </label>
      <select
        id="backend-select"
        value={backend}
        disabled={running}
        onChange={(e) => onSelectBackend(e.target.value as BackendKey)}
        className="w-full rounded-md border border-[var(--line)] bg-white px-2.5 py-2 text-xs text-[var(--ink)] transition-colors hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        <option value="compare">原模型与模拟器对比</option>
        <option value="simulator">Windows · K230 模拟器</option>
        <option value="pytorch">Mac · PyTorch 原模型</option>
      </select>

      {!hasSimulatorReport && backend !== "pytorch" && (
        <p className="mt-2 rounded bg-[var(--amber-soft)] px-2.5 py-1.5 text-[11px] text-[var(--amber)]">
          当前模型缺少已核验的模拟器产物，请切换为 Mac · PyTorch 原模型。
        </p>
      )}

      {remoteHost && backend !== "pytorch" && (
        <div className="mt-2.5 flex items-center gap-1.5 text-[11px] text-[var(--muted)]">
          <Server className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">远程主机：{remoteHost}</span>
        </div>
      )}

      <button
        type="button"
        disabled={running || !canRun}
        onClick={onRun}
        className="mt-5 flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--green)] px-4 py-2.5 text-sm font-medium text-white shadow-xs transition-colors hover:bg-[var(--green-hover)] disabled:cursor-default disabled:opacity-45"
      >
        {running ? (
          <>
            <Loader2 className="h-4 w-4 animate-spin" />
            <span>推理中…</span>
          </>
        ) : (
          <>
            <Play className="h-4 w-4 fill-current" />
            <span>开始推理</span>
          </>
        )}
      </button>

      <div
        role="status"
        aria-live="polite"
        className={`mt-3 min-h-[38px] rounded-md px-2.5 py-2 text-[11px] leading-relaxed break-words ${
          statusError
            ? "bg-[var(--danger-soft)] text-[var(--danger)]"
            : statusMessage
              ? "bg-[var(--surface-subtle)] text-[var(--muted)]"
              : "text-[var(--muted)]"
        }`}
      >
        {statusMessage || "\u00A0"}
      </div>
    </aside>
  );
}

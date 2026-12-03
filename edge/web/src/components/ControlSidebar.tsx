"use client";

import {
  Cpu,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
  Server,
  Wifi,
} from "lucide-react";
import type {
  BackendKey,
  BoardInfo,
  DatasetMeta,
  ModelKey,
  ModelSpec,
  SampleItem,
} from "@/types/edge";
import { formatTrackDot, getTrackProfile } from "@/lib/format";

interface ControlSidebarProps {
  tracks: string[];
  selectedTrack: string;
  onSelectTrack: (trackId: string) => void;
  selectedSample: SampleItem | null;
  dataset: DatasetMeta | null;
  availableModels: ModelKey[];
  modelSpecs: Record<string, ModelSpec>;
  model: ModelKey;
  onSelectModel: (model: ModelKey) => void;
  onReloadModels: () => void;
  reloadingModels: boolean;
  backend: BackendKey;
  onSelectBackend: (backend: BackendKey) => void;
  boardInfo: BoardInfo | null;
  remoteHost?: string;
  running: boolean;
  canRun: boolean;
  onRun: () => void;
  statusMessage: string;
  statusError: boolean;
}

const BACKEND_LABELS: Record<BackendKey, string> = {
  compare_board: "参考模型与 K230 实物对比",
  k230_board: "CanMV · K230 实物开发板",
  pytorch: "Mac · PyTorch 原模型",
  onnx: "Mac · ONNX Runtime",
  compare: "参考模型与 Windows 模拟对比",
  simulator: "Windows · K230 模拟器",
};

const BACKEND_ORDER: BackendKey[] = [
  "compare_board",
  "k230_board",
  "pytorch",
  "onnx",
  "compare",
  "simulator",
];

export function ControlSidebar({
  tracks,
  selectedTrack,
  onSelectTrack,
  selectedSample,
  dataset,
  availableModels,
  modelSpecs,
  model,
  onSelectModel,
  onReloadModels,
  reloadingModels,
  backend,
  onSelectBackend,
  boardInfo,
  remoteHost,
  running,
  canRun,
  onRun,
  statusMessage,
  statusError,
}: ControlSidebarProps) {
  const datasetText =
    selectedSample?.dataset_kind === "multimodal"
      ? "KonDATA 10.48606/100 多温度青鳉实拍样本"
      : dataset?.purpose === "official_test_demo_only"
        ? "EmbryoNet 官方青鳉测试集 · 演示子集"
        : "开发验证集";

  const currentSpec = modelSpecs[model];
  const supportedSet = new Set<BackendKey>(
    currentSpec?.supported_backends ?? ["pytorch", "compare", "simulator"]
  );
  const backendOptions = BACKEND_ORDER.filter((key) => supportedSet.has(key));
  const boardOnline = Boolean(boardInfo?.online);
  const needsBoard = backend === "k230_board" || backend === "compare_board";
  const needsRemote = backend === "simulator" || backend === "compare";

  return (
    <aside className="rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Sample Section */}
      <div className="mb-4 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-[var(--green)]" />
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">样本</h2>
        </div>
        <span className="rounded bg-[#f1f3f0] px-2 py-0.5 text-[11px] font-medium text-[var(--muted)]">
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
        {tracks.map((trackId, index) => {
          const profile = getTrackProfile(trackId);
          return (
            <option key={trackId} value={trackId}>
              {String(index + 1).padStart(2, "0")} · {profile.optionLabel}
            </option>
          );
        })}
      </select>

      {(() => {
        const activeProfile = selectedTrack
          ? getTrackProfile(selectedTrack)
          : null;
        const badgeToneClass =
          activeProfile?.tone === "danger"
            ? "bg-[var(--danger-soft)] text-[var(--danger)]"
            : activeProfile?.tone === "amber"
              ? "bg-[var(--amber-soft)] text-[var(--amber)]"
              : activeProfile?.tone === "green"
                ? "bg-[var(--green-soft)] text-[var(--green)]"
                : "bg-[#f1f3f0] text-[var(--muted)]";
        return (
          <div className="mt-3 space-y-2 rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-2.5 text-[11px]">
            {activeProfile && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold ${badgeToneClass}`}
                >
                  {activeProfile.badge}
                </span>
              </div>
            )}
            <div className="font-medium text-[var(--ink)]">
              {activeProfile
                ? activeProfile.positionText
                : selectedSample
                  ? `${selectedSample.experiment} / ${formatTrackDot(selectedSample.track_id)}`
                  : "未选择样本"}
            </div>
            {activeProfile && (
              <p className="leading-relaxed text-[var(--ink)]/85">
                {activeProfile.note}
              </p>
            )}
            <div className="border-t border-[var(--line)] pt-1.5 text-[10px] text-[var(--muted)]">
              {datasetText}
            </div>
          </div>
        );
      })()}

      <hr className="my-5 border-0 border-t border-[var(--line)]" />

      {/* Inference Settings */}
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-[var(--green)]" />
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">
            推理设置
          </h2>
        </div>
        <button
          type="button"
          disabled={running || reloadingModels}
          onClick={onReloadModels}
          title="重新扫描本地 registry/ 与已同步的 K230 板端模型"
          className="inline-flex items-center gap-1 rounded border border-[var(--line)] bg-white px-2 py-1 text-[11px] font-medium text-[var(--green)] transition-colors hover:bg-[var(--green-soft)] disabled:opacity-50"
        >
          <RefreshCw
            className={`h-3 w-3 ${reloadingModels ? "animate-spin" : ""}`}
          />
          <span>刷新模型</span>
        </button>
      </div>

      {/* Live K230 Status Pill */}
      <div
        className={`mb-3.5 flex items-center justify-between gap-2 rounded-md border px-2.5 py-1.5 text-[11px] ${
          boardOnline
            ? "border-[#b8d5c6] bg-[var(--green-soft)] text-[var(--green)]"
            : "border-[var(--line)] bg-[var(--surface-subtle)] text-[var(--muted)]"
        }`}
      >
        <span className="inline-flex items-center gap-1.5 font-medium">
          <Wifi className="h-3.5 w-3.5 shrink-0" />
          <span>{boardOnline ? "K230 实物在线" : "K230 离线"}</span>
        </span>
        <span className="truncate text-[10px]">
          {boardOnline
            ? `${boardInfo?.models.length ?? 0} 模型${boardInfo?.ip ? ` · ${boardInfo.ip}` : ""}`
            : "待连接"}
        </span>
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
        onChange={(e) => onSelectModel(e.target.value)}
        className="w-full rounded-md border border-[var(--line)] bg-white px-2.5 py-2 text-xs text-[var(--ink)] transition-colors hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {(availableModels.length > 0 ? availableModels : ["gru_dt", "single"]).map(
          (m) => {
            const spec = modelSpecs[m];
            const baseTitle =
              spec?.title ||
              (m === "gru_dt"
                ? "多帧 · MobileNetV2 + Δt-GRU"
                : m === "single"
                  ? "单帧 · MobileNetV2 + 时间"
                  : m);
            const suffix =
              spec?.on_board && spec.source !== "k230_board"
                ? " · [板端已就绪]"
                : "";
            return (
              <option key={m} value={m}>
                {baseTitle}
                {suffix}
              </option>
            );
          }
        )}
      </select>

      {currentSpec && (
        <div className="mt-1.5 text-[10px] leading-relaxed text-[var(--muted)]">
          {currentSpec.input_contract === "single"
            ? "单帧 + 采集时间"
            : "4 帧因果窗口"}
          {" · "}
          {currentSpec.source === "k230_board"
            ? "K230 板端上报"
            : currentSpec.source === "registry"
              ? "动态注册模型"
              : "保留基准模型"}
          {currentSpec.quant_type
            ? ` · ${currentSpec.quant_type === "float32" ? "浮点" : `量化 (${currentSpec.quant_type})`}`
            : ""}
        </div>
      )}

      <label
        htmlFor="backend-select"
        className="mb-1.5 mt-4 block text-xs font-medium text-[var(--muted)]"
      >
        执行方式
      </label>
      <select
        id="backend-select"
        value={backend}
        disabled={running || backendOptions.length === 0}
        onChange={(e) => onSelectBackend(e.target.value as BackendKey)}
        className="w-full rounded-md border border-[var(--line)] bg-white px-2.5 py-2 text-xs text-[var(--ink)] transition-colors hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {(backendOptions.length > 0
          ? backendOptions
          : (["pytorch"] as BackendKey[])
        ).map((key) => (
          <option key={key} value={key}>
            {BACKEND_LABELS[key]}
          </option>
        ))}
      </select>

      {needsBoard && !boardOnline && (
        <p className="mt-2 rounded bg-[var(--amber-soft)] px-2.5 py-1.5 text-[11px] text-[var(--amber)]">
          CanMV K230 当前离线，请先在开发板启动上报脚本，或切换为本地 PyTorch / ONNX 推理。
        </p>
      )}

      {needsRemote && !remoteHost && (
        <p className="mt-2 rounded bg-[var(--amber-soft)] px-2.5 py-1.5 text-[11px] text-[var(--amber)]">
          当前未配置 Windows 模拟器主机，请切换为本地推理或 K230 实物开发板。
        </p>
      )}

      {needsRemote && remoteHost && (
        <div className="mt-2.5 flex items-center gap-1.5 text-[11px] text-[var(--muted)]">
          <Server className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">Windows 模拟主机：{remoteHost}</span>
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

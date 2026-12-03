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
import {
  formatTrackSlash,
  getTrackProfile,
  sanitizeUiText,
} from "@/lib/format";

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
  compare_board: "参考模型与 K230 对比",
  k230_board: "CanMV K230 实物开发板",
  pytorch: "本机 PyTorch 原模型",
  onnx: "本机 ONNX Runtime",
  compare: "参考模型与模拟器对比",
  simulator: "Windows K230 模拟器",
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
      ? "KonDATA 多温度青鳉实拍样本"
      : dataset?.purpose === "official_test_demo_only"
        ? "EmbryoNet 官方青鳉测试子集"
        : "开发验证集";

  const currentSpec = modelSpecs[model];
  const supportedSet = new Set<BackendKey>(
    currentSpec?.supported_backends ?? ["pytorch", "compare", "simulator"]
  );
  const backendOptions = BACKEND_ORDER.filter((key) => supportedSet.has(key));
  const boardOnline = Boolean(boardInfo?.online);
  const needsBoard = backend === "k230_board" || backend === "compare_board";
  const needsRemote = backend === "simulator" || backend === "compare";

  const activeProfile = selectedTrack ? getTrackProfile(selectedTrack) : null;
  const badgeToneClass =
    activeProfile?.tone === "danger"
      ? "bg-[var(--danger-soft)] text-[var(--danger)]"
      : activeProfile?.tone === "amber"
        ? "bg-[var(--amber-soft)] text-[var(--amber)]"
        : activeProfile?.tone === "green"
          ? "bg-[var(--green-soft)] text-[var(--green)]"
          : "bg-[#f1f3f0] text-[var(--muted)]";

  return (
    <aside className="rounded-[12px] border-[0.5px] border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Sample Section */}
      <div className="mb-3.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 shrink-0 text-[var(--green)]" />
          <h2 className="text-[14px] font-semibold text-[var(--ink)]">样本</h2>
        </div>
        <span className="rounded-[4px] bg-[#f1f3f0] px-2 py-0.5 text-[12px] font-medium tabular-nums text-[var(--muted)]">
          {tracks.length} 个体
        </span>
      </div>

      <label
        htmlFor="track-select"
        className="mb-1.5 block text-[12px] font-medium text-[var(--muted)]"
      >
        胚胎个体
      </label>
      <select
        id="track-select"
        value={selectedTrack}
        disabled={running || tracks.length === 0}
        onChange={(e) => onSelectTrack(e.target.value)}
        className="h-9 w-full rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 text-[12px] text-[var(--ink)] transition-colors duration-[250ms] ease-out hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {tracks.map((trackId, index) => {
          const profile = getTrackProfile(trackId);
          return (
            <option key={trackId} value={trackId}>
              {String(index + 1).padStart(2, "0")} {profile.optionLabel}
            </option>
          );
        })}
      </select>

      <div className="mt-3 space-y-2 rounded-[8px] border-[0.5px] border-[var(--line)] bg-[var(--surface-subtle)] p-3 text-[12px]">
        {activeProfile && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span
              className={`inline-block rounded-[4px] px-2 py-0.5 text-[12px] font-medium ${badgeToneClass}`}
            >
              {activeProfile.badge}
            </span>
          </div>
        )}
        <div className="font-medium text-[var(--ink)]">
          {activeProfile
            ? activeProfile.positionText
            : selectedSample
              ? `${selectedSample.experiment} / ${formatTrackSlash(selectedSample.track_id)}`
              : "未选择样本"}
        </div>
        {activeProfile && (
          <p className="leading-relaxed text-[var(--ink)]/85">
            {activeProfile.note}
          </p>
        )}
        <div className="border-t-[0.5px] border-[var(--line)] pt-2 text-[12px] text-[var(--muted)]">
          {datasetText}
        </div>
      </div>

      <hr className="my-5 border-0 border-t-[0.5px] border-[var(--line)]" />

      {/* Inference Settings */}
      <div className="mb-3.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 shrink-0 text-[var(--green)]" />
          <h2 className="text-[14px] font-semibold text-[var(--ink)]">
            推理设置
          </h2>
        </div>
        <button
          type="button"
          disabled={running || reloadingModels}
          onClick={onReloadModels}
          title="重新扫描本地与板端模型"
          className="inline-flex h-7 items-center gap-1 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2 text-[12px] font-medium text-[var(--green)] transition-colors duration-[250ms] ease-out hover:bg-[var(--green-soft)] disabled:opacity-50"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 shrink-0 ${reloadingModels ? "animate-spin" : ""}`}
          />
          <span>刷新</span>
        </button>
      </div>

      <label
        htmlFor="model-select"
        className="mb-1.5 block text-[12px] font-medium text-[var(--muted)]"
      >
        模型
      </label>
      <select
        id="model-select"
        value={model}
        disabled={running}
        onChange={(e) => onSelectModel(e.target.value)}
        className="h-9 w-full rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 text-[12px] text-[var(--ink)] transition-colors duration-[250ms] ease-out hover:border-[var(--line-strong)] disabled:opacity-50"
      >
        {(availableModels.length > 0 ? availableModels : ["gru_dt", "single"]).map(
          (m) => {
            const spec = modelSpecs[m];
            const baseTitle = spec?.title
              ? sanitizeUiText(spec.title)
              : m === "gru_dt"
                ? "多帧 MobileNetV2 + Δt-GRU"
                : m === "single"
                  ? "单帧 MobileNetV2 + 时间"
                  : sanitizeUiText(m);
            const suffix =
              spec?.on_board && spec.source !== "k230_board"
                ? "（板端就绪）"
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
        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[12px] text-[var(--muted)]">
          <span>
            {currentSpec.input_contract === "single"
              ? "单帧输入"
              : "4 帧因果窗口"}
          </span>
          <span>
            {currentSpec.source === "k230_board"
              ? "板端上报"
              : currentSpec.source === "registry"
                ? "注册目录"
                : "基准模型"}
          </span>
          {currentSpec.quant_type ? (
            <span>
              {currentSpec.quant_type === "float32"
                ? "FP32"
                : currentSpec.quant_type}
            </span>
          ) : null}
        </div>
      )}

      <div className="mb-1.5 mt-4 flex items-center justify-between gap-2">
        <label
          htmlFor="backend-select"
          className="text-[12px] font-medium text-[var(--muted)]"
        >
          执行方式
        </label>
        <span
          className={`inline-flex items-center gap-1 text-[12px] font-medium ${
            boardOnline ? "text-[var(--green)]" : "text-[var(--muted)]"
          }`}
        >
          <Wifi className="h-3.5 w-3.5 shrink-0" />
          <span>
            {boardOnline
              ? `K230 在线（${boardInfo?.models.length ?? 0} 模型）`
              : "K230 离线"}
          </span>
        </span>
      </div>
      <select
        id="backend-select"
        value={backend}
        disabled={running || backendOptions.length === 0}
        onChange={(e) => onSelectBackend(e.target.value as BackendKey)}
        className="h-9 w-full rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 text-[12px] text-[var(--ink)] transition-colors duration-[250ms] ease-out hover:border-[var(--line-strong)] disabled:opacity-50"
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
        <p className="mt-2 rounded-[6px] bg-[var(--amber-soft)] px-2.5 py-1.5 text-[12px] text-[var(--amber)]">
          K230 当前离线，请先启动板端代理或切换为本地推理。
        </p>
      )}

      {needsRemote && !remoteHost && (
        <p className="mt-2 rounded-[6px] bg-[var(--amber-soft)] px-2.5 py-1.5 text-[12px] text-[var(--amber)]">
          未配置模拟器主机，请切换为本地推理或 K230 开发板。
        </p>
      )}

      {needsRemote && remoteHost && (
        <div className="mt-2 flex items-center gap-1.5 text-[12px] text-[var(--muted)]">
          <Server className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">模拟主机：{remoteHost}</span>
        </div>
      )}

      <button
        type="button"
        disabled={running || !canRun}
        onClick={onRun}
        className="mt-5 flex h-10 w-full items-center justify-center gap-2 rounded-[8px] bg-[var(--green)] px-4 text-[14px] font-medium text-white shadow-xs transition-colors duration-[250ms] ease-out hover:bg-[var(--green-hover)] disabled:cursor-default disabled:opacity-45"
      >
        {running ? (
          <>
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            <span>推理中…</span>
          </>
        ) : (
          <>
            <Play className="h-4 w-4 shrink-0 fill-current" />
            <span>开始推理</span>
          </>
        )}
      </button>

      {statusMessage ? (
        <div
          role="status"
          aria-live="polite"
          className={`mt-3 rounded-[6px] px-2.5 py-2 text-[12px] leading-relaxed break-words ${
            statusError
              ? "bg-[var(--danger-soft)] text-[var(--danger)]"
              : "bg-[var(--surface-subtle)] text-[var(--muted)]"
          }`}
        >
          {statusMessage}
        </div>
      ) : null}
    </aside>
  );
}

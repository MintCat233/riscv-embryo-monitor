import type {
  FrameInfo,
  InputContract,
  ModelKey,
  ModelSpec,
  PredictedClass,
  SampleItem,
} from "@/types/edge";

export function formatHours(seconds: number): string {
  return `${(seconds / 3600).toFixed(2)} h`;
}

export function formatPct(probability: number): string {
  return `${(probability * 100).toFixed(2)}%`;
}

export function getModelContract(
  model: ModelKey,
  specs?: Record<string, ModelSpec>
): InputContract {
  const spec = specs?.[model];
  if (spec) return spec.input_contract;
  return model === "single" || model.startsWith("single") ? "single" : "gru_dt";
}

export function formatModelShort(
  model: string,
  modelTitle?: string,
  specs?: Record<string, ModelSpec>
): string {
  if (model === "single") return "单帧";
  if (model === "gru_dt") return "多帧 Δt-GRU";
  return modelTitle || specs?.[model]?.title || model;
}

export function formatModelFull(
  model: ModelKey,
  specs?: Record<string, ModelSpec>
): string {
  const spec = specs?.[model];
  if (spec?.title) return spec.title;
  if (model === "single") return "单帧 · MobileNetV2 + 时间";
  if (model === "gru_dt") return "多帧 · MobileNetV2 + Δt-GRU";
  return model;
}

export function formatLabelName(label: number): PredictedClass {
  return label === 1 ? "NODAL" : "NORMAL";
}

export function formatTrackSlash(trackId: string): string {
  return trackId.split("/").slice(-2).join(" / ");
}

export function formatTrackDot(trackId: string): string {
  return trackId.split("/").slice(-2).join(" · ");
}

export function formatTrackCompact(trackId: string): string {
  return trackId.split("/").slice(-2).join("/");
}

export function getFrameKey(frame: FrameInfo): string {
  return `${frame.image_entry ?? frame.path}/${frame.frame_index}`;
}

export function getFrameImageUrl(sampleId: string, index: number): string {
  return `/api/image/${encodeURIComponent(sampleId)}/${index}`;
}

export function supportsModel(
  sample: SampleItem,
  model: ModelKey,
  specs?: Record<string, ModelSpec>
): boolean {
  const contract = getModelContract(model, specs);
  const allowed = sample.available_models ?? ["single", "gru_dt"];
  return allowed.includes(contract);
}

export function formatLocalTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN");
}

export function formatDeltaMinutes(deltaSeconds: number): string {
  const mins = Math.round(deltaSeconds / 60);
  if (mins >= 60) {
    const h = Math.floor(mins / 60);
    const m = mins % 60;
    return m === 0 ? `${h}h` : `${h}h ${m}m`;
  }
  return `${mins}m`;
}

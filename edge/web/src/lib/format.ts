import type { FrameInfo, ModelKey, PredictedClass, SampleItem } from "@/types/edge";

export function formatHours(seconds: number): string {
  return `${(seconds / 3600).toFixed(2)} h`;
}

export function formatPct(probability: number): string {
  return `${(probability * 100).toFixed(2)}%`;
}

export function formatModelShort(model: string): string {
  return model === "single" ? "单帧" : "多帧 Δt-GRU";
}

export function formatModelFull(model: ModelKey): string {
  return model === "single"
    ? "单帧 · MobileNetV2 + 时间"
    : "多帧 · MobileNetV2 + Δt-GRU";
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

export function supportsModel(sample: SampleItem, model: ModelKey): boolean {
  const allowed = sample.available_models ?? ["single", "gru_dt"];
  return allowed.includes(model);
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

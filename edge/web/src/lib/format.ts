import type {
  FrameInfo,
  InputContract,
  ModelKey,
  ModelSpec,
  PredictedClass,
  SampleItem,
} from "@/types/edge";

export function sanitizeUiText(text: string): string {
  return text.replace(/\s*·\s*/g, " / ");
}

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
  if (model === "single") return "单帧模型";
  if (model === "gru_dt") return "多帧 Δt-GRU";
  return sanitizeUiText(modelTitle || specs?.[model]?.title || model);
}

export function formatModelFull(
  model: ModelKey,
  specs?: Record<string, ModelSpec>
): string {
  const spec = specs?.[model];
  if (spec?.title) return sanitizeUiText(spec.title);
  if (model === "single") return "单帧 MobileNetV2 + 时间";
  if (model === "gru_dt") return "多帧 MobileNetV2 + Δt-GRU";
  return sanitizeUiText(model);
}

export function formatLabelName(label: number): PredictedClass {
  return label === 1 ? "NODAL" : "NORMAL";
}

export function formatTrackSlash(trackId: string): string {
  return trackId.split("/").slice(-2).join(" / ");
}

export function formatTrackCompact(trackId: string): string {
  return trackId.split("/").slice(-2).join("/");
}

export interface TrackProfile {
  /** Concise dropdown label distinguishing batch, well, embryo index, and role */
  optionLabel: string;
  /** Short badge text shown below dropdown */
  badge: string;
  /** Visual tone for the badge */
  tone: "danger" | "amber" | "green" | "neutral";
  /** Human-readable well and embryo position */
  positionText: string;
  /** Concise domain description of this embryo sample */
  note: string;
}

const KNOWN_TRACK_PROFILES: Record<string, TrackProfile> = {
  "Nodal/210423_Nodal_40_20_10_5uM/A001/1": {
    optionLabel: "210423 A001 #1  Nodal 挑战样本",
    badge: "A 排挑战组",
    tone: "danger",
    positionText: "210423 批次 / A001 孔 第 1 枚胚胎",
    note: "A 排 Nodal 畸形挑战样本，旧版模型易受孔位光照偏移影响而误判，适合对照去捷径模型。",
  },
  "Nodal/210423_Nodal_40_20_10_5uM/A001/2": {
    optionLabel: "210423 A001 #2  Nodal 挑战样本",
    badge: "A 排挑战组",
    tone: "danger",
    positionText: "210423 批次 / A001 孔 第 2 枚胚胎",
    note: "与 A001 #1 同孔的另一枚 Nodal 畸形挑战样本，用于复测同孔不同个体的判定一致性。",
  },
  "Nodal/210519_Nodal_7andHalfuM/C001/1": {
    optionLabel: "210519 C001 #1  Nodal 常规样本",
    badge: "常规 C 排 Nodal",
    tone: "amber",
    positionText: "210519 批次 / C001 孔 第 1 枚胚胎",
    note: "7.5 μM 药物诱导的常规 C 排 Nodal 畸形样本，可作为标准畸形检出对照。",
  },
  "Nodal/210519_Nodal_7andHalfuM/C001/10": {
    optionLabel: "210519 C001 #10  Nodal 常规样本",
    badge: "常规 C 排 Nodal",
    tone: "amber",
    positionText: "210519 批次 / C001 孔 第 10 枚胚胎",
    note: "与 C001 #1 同孔的第 10 枚常规 Nodal 畸形样本，用于观察同孔不同个体的形态演化。",
  },
  "Normal/210519_Normal/A001/1": {
    optionLabel: "210519 A001 #1  Normal 正常样本",
    badge: "正常对照组",
    tone: "green",
    positionText: "210519 批次 / A001 孔 第 1 枚胚胎",
    note: "常规 A 排健康发育青鳉胚胎，形态完整，用于验证正常样本无误报。",
  },
  "Normal/210519_Normal/A001/10": {
    optionLabel: "210519 A001 #10  Normal 正常样本",
    badge: "正常对照组",
    tone: "green",
    positionText: "210519 批次 / A001 孔 第 10 枚胚胎",
    note: "与 A001 #1 同孔的第 10 枚健康胚胎，用于复测正常群体的输出稳定性。",
  },
  "KonDATA_21C/21_0_230725_Medaka/E001": {
    optionLabel: "21.0°C E001  低温慢发育",
    badge: "21.0°C 实拍正常",
    tone: "green",
    positionText: "KonDATA 21.0°C / E001 胚胎（倍速 0.43×）",
    note: "低温培养的正常青鳉胚胎，发育速率低于常温一半，结合水温后 s_vis 与 s_env 保持一致。",
  },
  "KonDATA_26C/26_0_230721_Medaka/E001": {
    optionLabel: "26.0°C E001  常温基准",
    badge: "26.0°C 实拍正常",
    tone: "green",
    positionText: "KonDATA 26.0°C / E001 胚胎（倍速 1.00×）",
    note: "常温基准培养的正常青鳉胚胎，等效发育进度与实际培养时长同步。",
  },
  "KonDATA_31C/31_0_230724_Medaka/E001": {
    optionLabel: "31.0°C E001  高温加速",
    badge: "31.0°C 实拍正常",
    tone: "amber",
    positionText: "KonDATA 31.0°C / E001 胚胎（倍速 1.41×）",
    note: "高温培养的正常青鳉胚胎，发育速率加快，用于验证非线性温敏模型的进度对账。",
  },
  "KonDATA_26C_Arrest6h/26_0_230721_Medaka/E002_arrest6h": {
    optionLabel: "26.0°C E002  停滞异常对照",
    badge: "26.0°C 停滞对照",
    tone: "danger",
    positionText: "KonDATA 26.0°C / E002 胚胎（反事实停滞）",
    note: "发育至约 12 h 后画面冻结而培养时长持续累加，用于验证 s_vis 落后于 s_env 的滞后预警。",
  },
};

export function getTrackProfile(trackId: string): TrackProfile {
  if (KNOWN_TRACK_PROFILES[trackId]) {
    return KNOWN_TRACK_PROFILES[trackId];
  }
  const parts = trackId.split("/").filter(Boolean);
  const cls = parts[0] ?? "";
  const exp = parts[1] ?? "";
  const well = parts[parts.length - 2] ?? "";
  const embryoNo = parts[parts.length - 1] ?? "";
  const batch = exp.split("_")[0] || exp;
  const isNodal = cls.toLowerCase().includes("nodal");
  const isNormal = cls.toLowerCase().includes("normal");
  return {
    optionLabel: `${batch ? `${batch} ` : ""}${well} #${embryoNo}${cls ? `  ${cls}` : ""}`,
    badge: isNodal ? "Nodal 样本" : isNormal ? "Normal 样本" : "测试样本",
    tone: isNodal ? "amber" : isNormal ? "green" : "neutral",
    positionText: `${batch ? `${batch} 批次 / ` : ""}${well} 孔 第 ${embryoNo} 枚胚胎`,
    note: `来自 ${exp || "测试批次"}，${well} 孔内第 ${embryoNo} 枚独立胚胎个体。`,
  };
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

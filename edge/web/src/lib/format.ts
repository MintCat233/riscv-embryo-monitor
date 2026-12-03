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

export interface TrackProfile {
  /** Concise dropdown label distinguishing batch, well, embryo index, and role */
  optionLabel: string;
  /** Short badge text shown below dropdown */
  badge: string;
  /** Visual tone for the badge */
  tone: "danger" | "amber" | "green" | "neutral";
  /** Human-readable well & individual embryo meaning (e.g. A001 孔 · 第 1 号胚胎) */
  positionText: string;
  /** Plain-language explanation of this embryo's characteristics */
  note: string;
}

const KNOWN_TRACK_PROFILES: Record<string, TrackProfile> = {
  "Nodal/210423_Nodal_40_20_10_5uM/A001/1": {
    optionLabel: "210423 A001 #1｜Nodal 难例（曾常错）",
    badge: "A 排挑战难例 · 旧模型常错",
    tone: "danger",
    positionText: "210423 批次 · A001 孔第 1 号胚胎（共拍到同孔多枚）",
    note: "位于 A 排的 Nodal 畸形胚胎（挑战组）。历史评测中旧版 gru_dt 因排位光照捷径曾在此组高频误判为 NORMAL，可用于对比新旧模型表现。",
  },
  "Nodal/210423_Nodal_40_20_10_5uM/A001/2": {
    optionLabel: "210423 A001 #2｜Nodal 难例（同孔第2枚）",
    badge: "A 排挑战难例 · 同孔复测",
    tone: "danger",
    positionText: "210423 批次 · A001 孔第 2 号胚胎（与 #1 同孔不同个体）",
    note: "与 A001/#1 处于同一孔位（A001）内的第 2 枚 Nodal 畸形胚胎，同样位于 A 排挑战组，用于复测同孔不同个体的识别稳定性。",
  },
  "Nodal/210519_Nodal_7andHalfuM/C001/1": {
    optionLabel: "210519 C001 #1｜Nodal 常规畸形",
    badge: "常规 C 排 · Nodal 畸形",
    tone: "amber",
    positionText: "210519 批次 · C001 孔第 1 号胚胎",
    note: "常规 C 排 Nodal 畸形样本（7.5 μM 药物诱导），光照排位与训练集一致，新旧模型均可稳定检出，适合作为常规畸形演示对照。",
  },
  "Nodal/210519_Nodal_7andHalfuM/C001/10": {
    optionLabel: "210519 C001 #10｜Nodal 常规畸形（同孔第10枚）",
    badge: "常规 C 排 · Nodal 畸形",
    tone: "amber",
    positionText: "210519 批次 · C001 孔第 10 号胚胎（与 #1 同孔）",
    note: "与 C001/#1 同属 210519 批次 C001 孔的第 10 枚 Nodal 畸形胚胎，用于补充展示同孔不同个体的畸形演化过程。",
  },
  "Normal/210519_Normal/A001/1": {
    optionLabel: "210519 A001 #1｜Normal 正常健康",
    badge: "常规 A 排 · 正常健康胚胎",
    tone: "green",
    positionText: "210519 批次 · A001 孔第 1 号胚胎",
    note: "标准健康发育的青鳉胚胎（位于常规 A 排），形态完整无 Nodal 缺陷，用于验证模型在健康胚胎上不误报。",
  },
  "Normal/210519_Normal/A001/10": {
    optionLabel: "210519 A001 #10｜Normal 正常健康（同孔第10枚）",
    badge: "常规 A 排 · 正常健康胚胎",
    tone: "green",
    positionText: "210519 批次 · A001 孔第 10 号胚胎（与 #1 同孔）",
    note: "与正常 A001/#1 同一孔位的第 10 枚健康发育胚胎，用于复测模型对正常群体输出的稳定性。",
  },
  "KonDATA_21C/21_0_230725_Medaka/E001": {
    optionLabel: "21.0°C E001｜低温慢发育（实拍正常）",
    badge: "21.0°C 低温 · 实拍健康胚胎",
    tone: "green",
    positionText: "KonDATA 21.0°C 批次 · E001 胚胎（发育倍速 0.43×）",
    note: "21.0°C 低温培养的真实健康青鳉胚胎，发育速度不到常温一半。纯视觉容易误判偏慢，多模态结合水温后 s_vis 与 s_env 一致。",
  },
  "KonDATA_26C/26_0_230721_Medaka/E001": {
    optionLabel: "26.0°C E001｜常温基准（实拍正常）",
    badge: "26.0°C 常温 · 标准基准胚胎",
    tone: "green",
    positionText: "KonDATA 26.0°C 批次 · E001 胚胎（发育倍速 1.00×）",
    note: "26.0°C 标准常温培养的真实健康青鳉胚胎，等效发育阶段与实际培养时长基本同步。",
  },
  "KonDATA_31C/31_0_230724_Medaka/E001": {
    optionLabel: "31.0°C E001｜高温加速（实拍正常）",
    badge: "31.0°C 高温 · 实拍健康胚胎",
    tone: "amber",
    positionText: "KonDATA 31.0°C 批次 · E001 胚胎（发育倍速 1.41×）",
    note: "31.0°C 高温培养的真实健康青鳉胚胎，发育节奏明显加快，用于验证非线性温敏曲线在高温区的进度对账能力。",
  },
  "KonDATA_26C_Arrest6h/26_0_230721_Medaka/E002_arrest6h": {
    optionLabel: "26.0°C E002｜停滞异常对照（反事实演示）",
    badge: "26.0°C · 模拟停滞异常对照",
    tone: "danger",
    positionText: "KonDATA 26.0°C · E002 胚胎（中后期画面定格，时钟继续走）",
    note: "基于真实 26.0°C E002 胚胎构造的停滞压力演示样本：发育至约 12 h 后画面定格而培养时长继续增长，用于展示 s_vis 明显落后于 s_env 并触发滞后预警。",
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
    optionLabel: `${batch ? `${batch} ` : ""}${well} #${embryoNo}${cls ? `｜${cls}` : ""}`,
    badge: isNodal ? "Nodal 畸形样本" : isNormal ? "Normal 正常样本" : "测试样本",
    tone: isNodal ? "amber" : isNormal ? "green" : "neutral",
    positionText: `${batch ? `${batch} 批次 · ` : ""}${well} 孔第 ${embryoNo} 号胚胎`,
    note: `来自 ${exp || "测试批次"}，斜杠后的 #${embryoNo} 表示同一孔位（${well}）内拍摄到的第 ${embryoNo} 枚独立胚胎个体。`,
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

export type ModelKey = "gru_dt" | "single";
export type BackendKey = "compare" | "simulator" | "pytorch";
export type PredictedClass = "NORMAL" | "NODAL";

export interface FrameInfo {
  path: string;
  sha256: string;
  relative_time_s: number;
  frame_index: number;
  image_entry?: string;
}

export interface SampleItem {
  id: string;
  split: string;
  track_id: string;
  experiment: string;
  label: number;
  relative_time_s: number;
  frames: FrameInfo[];
  available_models?: ModelKey[];
}

export interface DatasetMeta {
  source?: string | null;
  source_doi?: string | null;
  annotation_source?: string | null;
  label_definition?: string | null;
  purpose?: string | null;
}

export interface QualityGate {
  passed: boolean;
}

export interface ConversionReport {
  quant_type: string;
  w_quant_type?: string;
  validation_samples?: number;
  class_agreement?: number;
  max_abs_score_error?: number;
  kmodel_bytes?: number;
  execution_scope?: string | null;
  quality_gate?: QualityGate;
  checkpoint_sha256: string;
  onnx_sha256: string;
  kmodel_sha256: string;
  complete: boolean;
}

export interface ConfigResponse {
  token: string;
  samples: SampleItem[];
  dataset: DatasetMeta;
  reports: Partial<Record<ModelKey, ConversionReport>>;
  remote_host: string;
  quantized_reports?: Record<string, unknown>;
  models: ModelKey[];
}

export interface BackendResult {
  backend: "pytorch" | "simulator";
  logits: [number, number];
  scores: {
    NORMAL: number;
    NODAL: number;
  };
  predicted_class: PredictedClass;
  elapsed_seconds: number;
  execution: string;
  execution_scope?: string | null;
  quant_type?: string | null;
  simulator_seconds?: number;
  kmodel_sha256?: string;
}

export interface PredictionRecord {
  id: string;
  created: string;
  sample_id: string;
  track_id: string;
  relative_time_s: number;
  model: ModelKey;
  checkpoint_sha256: string;
  selected_frames: FrameInfo[];
  label: number;
  split: string;
  annotation_source?: string;
  label_definition?: string;
  catalog_sha256?: string;
  time_definition?: string;
  time_normalization?: string | null;
  sequence_metadata?: unknown;
  preprocess?: unknown;
  input_window_s?: [number, number];
  score_interpretation?: string;
  elapsed_seconds: number;
  results: BackendResult[];
  absolute_nodal_score_difference?: number;
  note?: string;
}

export interface JobStatus {
  id: string;
  state: "queued" | "running" | "complete" | "failed";
  result?: PredictionRecord;
  error?: string;
}

export interface TimelineFrame extends FrameInfo {
  key: string;
  url: string;
}

export type ResultViewState = "idle" | "running" | "complete" | "history" | "failed";

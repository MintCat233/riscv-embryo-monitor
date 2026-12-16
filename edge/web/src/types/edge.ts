export type ModelKey = string;
export type InputContract = "single" | "gru_dt";
export type BackendKey =
  | "compare_board"
  | "k230_board"
  | "pytorch"
  | "onnx"
  | "compare"
  | "simulator";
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
  dataset_kind?: "phenotype" | "multimodal";
  track_id: string;
  experiment: string;
  label: number;
  relative_time_s: number;
  frames: FrameInfo[];
  available_models?: InputContract[];
  temp_c?: number;
  rate_true?: number;
  expected_stage_h?: number;
  is_synthetic_arrest?: boolean;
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
  checkpoint_sha256?: string;
  onnx_sha256?: string;
  kmodel_sha256: string;
  complete: boolean;
}

export interface ModelSpec {
  id: string;
  title: string;
  source: "builtin" | "registry" | "k230_board";
  input_contract: InputContract;
  directory?: string | null;
  checkpoint_path?: string | null;
  checkpoint_sha256?: string | null;
  onnx_path?: string | null;
  onnx_sha256?: string | null;
  kmodel_path?: string | null;
  kmodel_sha256?: string | null;
  kmodel_bytes?: number | null;
  quant_type?: string | null;
  w_quant_type?: string | null;
  remote_dir?: string | null;
  supported_backends: BackendKey[];
  on_board?: boolean;
  board_kmodel_bytes?: number | null;
  board_kmodel_sha256?: string | null;
  board_quant_type?: string | null;
  notes?: string;
}

export interface BoardInfo {
  online: boolean;
  board_name?: string;
  firmware?: string;
  nncase?: string;
  transport?: string;
  ip?: string;
  gc_free_bytes?: number | null;
  last_seen?: number | null;
  models: string[];
}

export interface BoardLogEntry {
  seq: number;
  ts: string;
  level: string;
  request_id?: string | null;
  line: string;
}

export interface BoardStatusSnapshot {
  board: BoardInfo;
  logs: BoardLogEntry[];
  latest_seq: number;
  models: ModelKey[];
  model_specs: Record<string, ModelSpec>;
}

export interface ReloadModelsResponse {
  models: ModelKey[];
  model_specs: Record<string, ModelSpec>;
  reports: Record<string, ConversionReport>;
}

export interface ConfigResponse {
  token: string;
  samples: SampleItem[];
  dataset: DatasetMeta;
  reports: Record<string, ConversionReport>;
  remote_host: string;
  quantized_reports?: Record<string, unknown>;
  models: ModelKey[];
  model_specs?: Record<string, ModelSpec>;
  registry_dir?: string;
  board?: BoardInfo;
}

export interface MultimodalBoardPayload {
  temp_c: number;
  t_elapsed_h: number;
  rate_sharpe: number;
  reference_rate?: number;
  stage_vis_h: number;
  stage_aux_h: number;
  stage_env_h: number;
  residual_h: number;
  sigma_h: number;
  z_score: number;
  alert_triggered?: boolean;
  prototype_enabled?: boolean;
  eligible_frames?: number;
  proto_cos_dist?: number | null;
  proto_p95?: number | null;
}

export interface BackendResult {
  backend: "pytorch" | "onnx" | "simulator" | "k230_board";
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
  board_infer_ms?: number | null;
  board_preprocess_ms?: number | null;
  board_load_ms?: number | null;
  gc_free_bytes?: number | null;
  multimodal?: MultimodalBoardPayload | null;
}

export interface PredictionRecord {
  id: string;
  created: string;
  sample_id: string;
  track_id: string;
  relative_time_s: number;
  model: ModelKey;
  model_title?: string;
  input_contract?: InputContract;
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

export interface DualTrackInfo {
  available: boolean;
  loaded: boolean;
  default_temp_c: number;
  temp_range_c: [number, number];
  track_a: {
    id: string;
    title: string;
    official_test_macro_f1_pct: number;
    a001_challenge_hits: string;
    demo_102_windows_acc: string;
    k230_total_mb: number;
  };
  track_b: {
    id: string;
    title: string;
    loto_10fold_mae_h: number;
    loto_eat_mae_h: number;
    loto_notemp_mae_h: number;
    arrest_6h_auc: number;
    delay_05x_auc: number;
    shortcut_counterproof_arrest_auc: number;
    k230_total_mb: number;
  };
  cross_dataset_evidence: {
    zero_shot_normal_stage_h: string;
    zero_shot_nodal_stage_h: string;
    zero_shot_stage_lag_h: number;
    summary: string;
  };
}

export type DiagnosisQuadrant =
  | "morph_only" | "tempo_only" | "insufficient"
  | "healthy"
  | "latent_morph_defect"
  | "tempo_or_thermal_alert"
  | "compound_high_risk";

export type DualTrackBackend = "k230_board" | "pytorch";

export interface DualTrackAnalyzeResult {
  sample_id: string;
  track_id: string;
  frames_used: number;
  reference_label: PredictedClass | null;
  total_ms: number;
  execution_backend?: DualTrackBackend;
  execution_label?: string;
  track_a: {
    model_id: string;
    predicted_class: PredictedClass;
    scores: {
      NORMAL: number;
      NODAL: number;
    };
    logits: [number, number];
    matched_well_baseline: string | null;
    is_a001_challenge: boolean;
    head_ms: number;
  };
  track_b: {
    model_id: string;
    temp_c: number;
    t_elapsed_h: number;
    stage_vis_h: number;
    stage_aux_h: number;
    s_env_sharpe_h: number;
    stage_env_h?: number;
    reference_rate?: number;
    s_env_eat_h: number;
    s_env_notemp_h: number;
    rate_sharpe: number;
    rate_eat: number;
    residual_h: number;
    sigma_h: number;
    z_score: number;
    prototype_enabled: boolean;
    eligible_frames: number;
    proto_cos_dist: number | null;
    proto_p95: number | null;
    matched_well_baseline: string | null;
    head_ms: number;
  };
  diagnosis: {
    quadrant: DiagnosisQuadrant;
    morph_alert: boolean | null;
    tempo_alert: boolean | null;
    title: string;
    action: string;
  };
}

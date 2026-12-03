import type {
  BackendKey,
  BoardStatusSnapshot,
  ConfigResponse,
  DualTrackAnalyzeResult,
  DualTrackInfo,
  JobStatus,
  ModelKey,
  PredictionRecord,
  ReloadModelsResponse,
} from "@/types/edge";

async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  token?: string
): Promise<T> {
  const headers = new Headers(options.headers);
  if (!headers.has("Content-Type") && options.body !== undefined) {
    headers.set("Content-Type", "application/json");
  }
  if (token) {
    headers.set("X-Session-Token", token);
  }

  const response = await fetch(path, {
    ...options,
    headers,
    cache: "no-store",
  });

  if (!response.ok) {
    let detail: unknown = response.statusText;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      if (payload && payload.detail !== undefined) {
        detail = payload.detail;
      }
    } catch {
      // Fallback to statusText when response is not JSON.
    }
    const message =
      typeof detail === "string" ? detail : JSON.stringify(detail);
    throw new Error(message || `请求失败 (${response.status})`);
  }

  return (await response.json()) as T;
}

export function fetchConfig(): Promise<ConfigResponse> {
  return apiRequest<ConfigResponse>("/api/config");
}

export function reloadModels(token: string): Promise<ReloadModelsResponse> {
  return apiRequest<ReloadModelsResponse>(
    "/api/models/reload",
    { method: "POST" },
    token
  );
}

export function fetchBoardStatus(since = 0): Promise<BoardStatusSnapshot> {
  return apiRequest<BoardStatusSnapshot>(
    `/api/board/status?since=${encodeURIComponent(String(since))}`
  );
}

export function clearBoardLogs(token: string): Promise<{ cleared: boolean }> {
  return apiRequest<{ cleared: boolean }>(
    "/api/board/logs/clear",
    { method: "POST" },
    token
  );
}

export function fetchHistory(): Promise<PredictionRecord[]> {
  return apiRequest<PredictionRecord[]>("/api/history");
}

export function submitPrediction(
  payload: { sample_id: string; model: ModelKey; backend: BackendKey },
  token: string
): Promise<{ id: string; state: "queued" }> {
  return apiRequest<{ id: string; state: "queued" }>(
    "/api/predict",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    token
  );
}

export function fetchJob(jobId: string): Promise<JobStatus> {
  return apiRequest<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function savePredictionNote(
  predictionId: string,
  note: string,
  token: string
): Promise<{ saved: boolean }> {
  return apiRequest<{ saved: boolean }>(
    `/api/history/${encodeURIComponent(predictionId)}/note`,
    {
      method: "PUT",
      body: JSON.stringify({ note }),
    },
    token
  );
}

export function fetchDualTrackInfo(): Promise<DualTrackInfo> {
  return apiRequest<DualTrackInfo>("/api/dual_track/info");
}

export function analyzeDualTrack(
  payload: { sample_id: string; temp_c: number; backend: "k230_board" | "pytorch" },
  token: string
): Promise<DualTrackAnalyzeResult> {
  return apiRequest<DualTrackAnalyzeResult>(
    "/api/dual_track/analyze",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    token
  );
}

"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Microscope } from "lucide-react";
import {
  fetchConfig,
  fetchHistory,
  fetchJob,
  savePredictionNote,
  submitPrediction,
} from "@/lib/api";
import {
  formatLocalTime,
  formatModelFull,
  getFrameImageUrl,
  getFrameKey,
  supportsModel,
} from "@/lib/format";
import type {
  BackendKey,
  ConfigResponse,
  ModelKey,
  PredictionRecord,
  ResultViewState,
  TimelineFrame,
} from "@/types/edge";
import { ControlSidebar } from "./ControlSidebar";
import { HistoryPanel } from "./HistoryPanel";
import { ObservationPanel } from "./ObservationPanel";
import { ResultsPanel } from "./ResultsPanel";

export function EmbryoWorkspace() {
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [selectedTrack, setSelectedTrack] = useState<string>("");
  const [model, setModel] = useState<ModelKey>("gru_dt");
  const [backend, setBackend] = useState<BackendKey>("compare");
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [scrollResetKey, setScrollResetKey] = useState<string>("init");

  const [running, setRunning] = useState(false);
  const [statusMessage, setStatusMessage] = useState("正在加载…");
  const [statusError, setStatusError] = useState(false);

  const [resultState, setResultState] = useState<ResultViewState>("idle");
  const [activeResult, setActiveResult] = useState<PredictionRecord | null>(null);
  const [history, setHistory] = useState<PredictionRecord[]>([]);

  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const tracks = useMemo(() => {
    if (!config) return [];
    return Array.from(new Set(config.samples.map((s) => s.track_id)));
  }, [config]);

  const availableSamples = useMemo(() => {
    if (!config || !selectedTrack) return [];
    return config.samples
      .filter((s) => s.track_id === selectedTrack && supportsModel(s, model))
      .sort((a, b) => a.relative_time_s - b.relative_time_s);
  }, [config, selectedTrack, model]);

  const selectedSample = useMemo(() => {
    if (!config || !selectedSampleId) return null;
    return config.samples.find((s) => s.id === selectedSampleId) ?? null;
  }, [config, selectedSampleId]);

  const timelineFrames = useMemo<TimelineFrame[]>(() => {
    if (!config || !selectedTrack) return [];
    const seen = new Map<string, TimelineFrame>();
    for (const sample of config.samples) {
      if (sample.track_id !== selectedTrack) continue;
      sample.frames.forEach((frame, index) => {
        const key = getFrameKey(frame);
        if (!seen.has(key)) {
          seen.set(key, {
            ...frame,
            key,
            url: getFrameImageUrl(sample.id, index),
          });
        }
      });
    }
    return Array.from(seen.values()).sort(
      (a, b) => a.relative_time_s - b.relative_time_s
    );
  }, [config, selectedTrack]);

  const refreshHistoryList = useCallback(async () => {
    const rows = await fetchHistory();
    if (mountedRef.current) {
      setHistory(rows);
    }
  }, []);

  const applyTrackAndModelSelection = useCallback(
    (
      nextConfig: ConfigResponse,
      nextTrack: string,
      nextModel: ModelKey,
      resetScroll = true
    ) => {
      const matching = nextConfig.samples
        .filter((s) => s.track_id === nextTrack && supportsModel(s, nextModel))
        .sort((a, b) => a.relative_time_s - b.relative_time_s);
      const firstId = matching[0]?.id ?? null;

      setSelectedTrack(nextTrack);
      setModel(nextModel);
      setSelectedSampleId(firstId);
      setActiveResult(null);
      setResultState("idle");

      if (resetScroll) {
        setScrollResetKey(`${nextTrack}::${nextModel}::${Date.now()}`);
      }

      if (matching.length === 0) {
        setStatusMessage("该个体没有符合此模型要求的图像。");
        setStatusError(true);
      } else {
        setStatusMessage("");
        setStatusError(false);
      }
    },
    []
  );

  // Boot: load config + history
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const cfg = await fetchConfig();
        if (cancelled) return;
        setConfig(cfg);

        const defaultModel: ModelKey = cfg.models.includes("gru_dt")
          ? "gru_dt"
          : (cfg.models[0] ?? "single");
        const initialTrack = cfg.samples[0]?.track_id ?? "";

        if (!cfg.reports[defaultModel] || !cfg.remote_host) {
          setBackend("pytorch");
        }

        applyTrackAndModelSelection(cfg, initialTrack, defaultModel, true);

        const rows = await fetchHistory();
        if (!cancelled) {
          setHistory(rows);
        }
      } catch (err) {
        if (!cancelled) {
          setStatusMessage(
            err instanceof Error ? err.message : "加载配置失败，请检查后端服务。"
          );
          setStatusError(true);
        }
      }
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, [applyTrackAndModelSelection]);

  const handleTrackChange = (nextTrack: string) => {
    if (!config || running) return;
    applyTrackAndModelSelection(config, nextTrack, model, true);
  };

  const handleModelChange = (nextModel: ModelKey) => {
    if (!config || running) return;
    applyTrackAndModelSelection(config, selectedTrack, nextModel, true);
  };

  const handleSelectSample = (sampleId: string) => {
    if (running) return;
    setSelectedSampleId(sampleId);
    setActiveResult(null);
    setResultState("idle");
    setStatusMessage("");
    setStatusError(false);
  };

  const handleRun = async () => {
    if (!config || !selectedSampleId || running) return;
    setRunning(true);
    setResultState("running");
    setActiveResult(null);
    setStatusMessage("正在推理，请稍候。");
    setStatusError(false);

    try {
      const job = await submitPrediction(
        { sample_id: selectedSampleId, model, backend },
        config.token
      );

      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 700));
        if (!mountedRef.current) return;
        const jobState = await fetchJob(job.id);
        if (!mountedRef.current) return;

        if (jobState.state === "failed") {
          throw new Error(jobState.error || "推理失败");
        }
        if (jobState.state === "complete" && jobState.result) {
          setActiveResult(jobState.result);
          setResultState("complete");
          setStatusMessage(
            `已保存 · 共 ${jobState.result.elapsed_seconds.toFixed(2)} 秒`
          );
          setStatusError(false);
          await refreshHistoryList();
          break;
        }
      }
    } catch (err) {
      if (mountedRef.current) {
        setStatusMessage(err instanceof Error ? err.message : "运行失败");
        setStatusError(true);
        setResultState("failed");
      }
    } finally {
      if (mountedRef.current) {
        setRunning(false);
      }
    }
  };

  const handleSaveNote = async (predictionId: string, note: string) => {
    if (!config) return;
    try {
      await savePredictionNote(predictionId, note, config.token);
      setHistory((prev) =>
        prev.map((row) => (row.id === predictionId ? { ...row, note } : row))
      );
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "备注保存失败");
      setStatusError(true);
      throw err;
    }
  };

  const handleViewRecord = (row: PredictionRecord) => {
    if (running || !config) return;
    const exists = config.samples.some((s) => s.id === row.sample_id);
    if (!exists) {
      setStatusMessage("该记录不在当前样本清单中，请导出查看。");
      setStatusError(true);
      return;
    }
    setSelectedTrack(row.track_id);
    setModel(row.model);
    setSelectedSampleId(row.sample_id);
    setBackend(row.results.length === 2 ? "compare" : row.results[0].backend);
    setActiveResult(row);
    setResultState("history");
    setStatusMessage(`载入 ${formatLocalTime(row.created)} 的记录。`);
    setStatusError(false);
  };

  const hasSimulatorReport = Boolean(config?.reports?.[model]);
  const canRun = Boolean(
    config &&
      selectedSample &&
      (backend === "pytorch" || hasSimulatorReport)
  );

  return (
    <main className="mx-auto max-w-[1660px] px-4 py-6 sm:px-[3%] sm:py-8">
      {/* Compact Header */}
      <header className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--line)] bg-[var(--surface)] px-5 py-3.5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--green-soft)] text-[var(--green)]">
            <Microscope className="h-4 w-4" />
          </div>
          <div>
            <h1 className="text-[15px] font-semibold tracking-tight text-[var(--ink)]">
              青鳉胚胎时序质量评估工作台
            </h1>
            <p className="text-[11px] text-[var(--muted)]">
              RISC-V K230 边缘推理与 PyTorch 原模型真实对照 · 本地离线运行
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="rounded-md bg-[var(--green-soft)] px-2.5 py-1 font-medium text-[var(--green)]">
            {formatModelFull(model)}
          </span>
          {config && (
            <span className="rounded-md bg-[#f1f3f0] px-2.5 py-1 text-[var(--muted)]">
              {config.samples.length} 个观察时点
            </span>
          )}
        </div>
      </header>

      {/* Main 3-Column Workspace */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-[240px_minmax(340px,1fr)] xl:grid-cols-[245px_minmax(380px,1fr)_350px]">
        <ControlSidebar
          tracks={tracks}
          selectedTrack={selectedTrack}
          onSelectTrack={handleTrackChange}
          selectedSample={selectedSample}
          dataset={config?.dataset ?? null}
          availableModels={config?.models ?? ["gru_dt", "single"]}
          model={model}
          onSelectModel={handleModelChange}
          backend={backend}
          onSelectBackend={setBackend}
          hasSimulatorReport={hasSimulatorReport}
          remoteHost={config?.remote_host}
          running={running}
          canRun={canRun}
          onRun={handleRun}
          statusMessage={statusMessage}
          statusError={statusError}
        />

        <ObservationPanel
          model={model}
          selectedSample={selectedSample}
          availableSamples={availableSamples}
          timelineFrames={timelineFrames}
          running={running}
          scrollResetKey={scrollResetKey}
          onSelectSample={handleSelectSample}
        />

        <div className="lg:col-span-2 xl:col-span-1">
          <ResultsPanel
            selectedSample={selectedSample}
            activeResult={activeResult}
            resultState={resultState}
            conversionReport={config?.reports?.[model]}
          />
        </div>
      </div>

      {/* Persisted History Table */}
      <HistoryPanel
        records={history}
        running={running}
        onSaveNote={handleSaveNote}
        onViewRecord={handleViewRecord}
      />
    </main>
  );
}

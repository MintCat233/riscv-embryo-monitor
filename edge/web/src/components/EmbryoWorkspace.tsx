"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Microscope } from "lucide-react";
import {
  analyzeDualTrack,
  clearBoardLogs,
  fetchBoardStatus,
  fetchConfig,
  fetchDualTrackInfo,
  fetchHistory,
  fetchJob,
  reloadModels,
  savePredictionNote,
  submitPrediction,
} from "@/lib/api";
import {
  formatLocalTime,
  getFrameImageUrl,
  getFrameKey,
  getModelContract,
  supportsModel,
} from "@/lib/format";
import type {
  BackendKey,
  BoardInfo,
  BoardLogEntry,
  ConfigResponse,
  DualTrackAnalyzeResult,
  DualTrackBackend,
  DualTrackInfo,
  ModelKey,
  ModelSpec,
  PredictionRecord,
  ResultViewState,
  SampleItem,
  TimelineFrame,
} from "@/types/edge";
import { BoardConsolePanel } from "./BoardConsolePanel";
import { ControlSidebar } from "./ControlSidebar";
import { DualTrackPanel } from "./DualTrackPanel";
import { HistoryPanel } from "./HistoryPanel";
import { ObservationPanel } from "./ObservationPanel";
import { ResultsPanel } from "./ResultsPanel";

function getDatasetSamplesForModel(
  samples: SampleItem[],
  modelKey: ModelKey
): SampleItem[] {
  const isMultimodal = modelKey.toLowerCase().includes("multimodal");
  const filtered = samples.filter((s) =>
    isMultimodal ? s.dataset_kind === "multimodal" : s.dataset_kind !== "multimodal"
  );
  return filtered.length > 0 ? filtered : samples;
}

function pickPreferredBackend(
  spec: ModelSpec | undefined,
  boardOnline: boolean,
  remoteHost: string,
  current?: BackendKey
): BackendKey {
  const supported = spec?.supported_backends ?? ["pytorch"];
  if (
    current &&
    supported.includes(current) &&
    !(
      (current === "k230_board" || current === "compare_board") &&
      !boardOnline
    ) &&
    !((current === "simulator" || current === "compare") && !remoteHost)
  ) {
    return current;
  }
  if (boardOnline) {
    if (supported.includes("compare_board")) return "compare_board";
    if (supported.includes("k230_board")) return "k230_board";
  }
  if (supported.includes("pytorch")) return "pytorch";
  if (supported.includes("onnx")) return "onnx";
  if (remoteHost) {
    if (supported.includes("compare")) return "compare";
    if (supported.includes("simulator")) return "simulator";
  }
  return supported[0] ?? "pytorch";
}

export function EmbryoWorkspace() {
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [selectedTrack, setSelectedTrack] = useState<string>("");
  const [model, setModel] = useState<ModelKey>("gru_dt");
  const [backend, setBackend] = useState<BackendKey>("pytorch");
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [scrollResetKey, setScrollResetKey] = useState<string>("init");

  const [running, setRunning] = useState(false);
  const [reloadingModels, setReloadingModels] = useState(false);
  const [statusMessage, setStatusMessage] = useState("正在加载…");
  const [statusError, setStatusError] = useState(false);

  const [resultState, setResultState] = useState<ResultViewState>("idle");
  const [activeResult, setActiveResult] = useState<PredictionRecord | null>(null);
  const [history, setHistory] = useState<PredictionRecord[]>([]);

  const [boardInfo, setBoardInfo] = useState<BoardInfo | null>(null);
  const [boardLogs, setBoardLogs] = useState<BoardLogEntry[]>([]);

  const [dualTrackInfo, setDualTrackInfo] = useState<DualTrackInfo | null>(null);
  const [dualTrackResult, setDualTrackResult] = useState<DualTrackAnalyzeResult | null>(null);
  const [dualTrackLoading, setDualTrackLoading] = useState(false);
  const [dualTrackError, setDualTrackError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const latestLogSeqRef = useRef(0);
  const prevBoardOnlineRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const modelSpecs = useMemo<Record<string, ModelSpec>>(
    () => config?.model_specs ?? {},
    [config]
  );

  const contract = useMemo(
    () => getModelContract(model, modelSpecs),
    [model, modelSpecs]
  );

  const tracks = useMemo(() => {
    if (!config) return [];
    const pool = getDatasetSamplesForModel(config.samples, model);
    return Array.from(new Set(pool.map((s) => s.track_id)));
  }, [config, model]);

  const availableSamples = useMemo(() => {
    if (!config || !selectedTrack) return [];
    return config.samples
      .filter(
        (s) => s.track_id === selectedTrack && supportsModel(s, model, modelSpecs)
      )
      .sort((a, b) => a.relative_time_s - b.relative_time_s);
  }, [config, selectedTrack, model, modelSpecs]);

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
      resetScroll = true,
      boardOnlineOverride?: boolean
    ) => {
      const specs = nextConfig.model_specs ?? {};
      const pool = getDatasetSamplesForModel(nextConfig.samples, nextModel);
      const validTracks = Array.from(new Set(pool.map((s) => s.track_id)));
      const resolvedTrack = validTracks.includes(nextTrack)
        ? nextTrack
        : (validTracks[0] ?? nextTrack);
      const matching = pool
        .filter((s) => s.track_id === resolvedTrack && supportsModel(s, nextModel, specs))
        .sort((a, b) => a.relative_time_s - b.relative_time_s);
      const isMm = nextModel.toLowerCase().includes("multimodal");
      const picked = isMm ? matching[matching.length - 1] : matching[0];
      const firstId = picked?.id ?? null;

      setSelectedTrack(resolvedTrack);
      setModel(nextModel);
      setSelectedSampleId(firstId);
      setActiveResult(null);
      setResultState("idle");
      setDualTrackResult(null);
      setDualTrackError(null);

      const isOnline = boardOnlineOverride ?? Boolean(nextConfig.board?.online);
      setBackend((prev) =>
        pickPreferredBackend(
          specs[nextModel],
          isOnline,
          nextConfig.remote_host,
          prev
        )
      );

      if (resetScroll) {
        setScrollResetKey(`${nextTrack}::${nextModel}::${Date.now()}`);
      }

      if (matching.length === 0) {
        setStatusMessage("当前个体无匹配该模型的可用样本。");
        setStatusError(true);
      } else {
        setStatusMessage("");
        setStatusError(false);
      }
    },
    []
  );

  // Boot: load config + history + initial board status
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      try {
        const cfg = await fetchConfig();
        if (cancelled) return;
        setConfig(cfg);
        if (cfg.board) {
          setBoardInfo(cfg.board);
          prevBoardOnlineRef.current = Boolean(cfg.board.online);
        }

        const defaultModel: ModelKey = cfg.models.includes("gru_dt")
          ? "gru_dt"
          : (cfg.models[0] ?? "single");
        const initialTrack = cfg.samples[0]?.track_id ?? "";
        const initialOnline = Boolean(cfg.board?.online);

        setBackend(
          pickPreferredBackend(
            cfg.model_specs?.[defaultModel],
            initialOnline,
            cfg.remote_host
          )
        );
        applyTrackAndModelSelection(
          cfg,
          initialTrack,
          defaultModel,
          true,
          initialOnline
        );

        const [rows, snap, dtInfo] = await Promise.all([
          fetchHistory(),
          fetchBoardStatus(0).catch(() => null),
          fetchDualTrackInfo().catch(() => null),
        ]);
        if (!cancelled) {
          setHistory(rows);
          if (snap) {
            setBoardInfo(snap.board);
            setBoardLogs(snap.logs.slice(-250));
            latestLogSeqRef.current = snap.latest_seq;
          }
          if (dtInfo) {
            setDualTrackInfo(dtInfo);
          }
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

  // Poll live K230 board status & logs every 1.5s
  useEffect(() => {
    if (!config) return;
    const timer = setInterval(async () => {
      try {
        const snap = await fetchBoardStatus(latestLogSeqRef.current);
        if (!mountedRef.current) return;
        setBoardInfo(snap.board);
        if (snap.logs.length > 0) {
          latestLogSeqRef.current = snap.latest_seq;
          setBoardLogs((prev) => [...prev, ...snap.logs].slice(-250));
        }

        setConfig((prev) => {
          if (!prev) return prev;
          const prevModelsKey = prev.models.join("|");
          const nextModelsKey = snap.models.join("|");
          const prevOnBoardKey = Object.values(prev.model_specs ?? {})
            .map((s) => `${s.id}:${Boolean(s.on_board)}`)
            .join("|");
          const nextOnBoardKey = Object.values(snap.model_specs ?? {})
            .map((s) => `${s.id}:${Boolean(s.on_board)}`)
            .join("|");
          if (prevModelsKey === nextModelsKey && prevOnBoardKey === nextOnBoardKey) {
            return prev;
          }
          return {
            ...prev,
            models: snap.models,
            model_specs: snap.model_specs,
            board: snap.board,
          };
        });

        const becameOnline = !prevBoardOnlineRef.current && snap.board.online;
        prevBoardOnlineRef.current = snap.board.online;
        if (becameOnline && !running) {
          setBackend((prevBackend) =>
            pickPreferredBackend(
              snap.model_specs?.[model],
              true,
              config.remote_host,
              prevBackend === "pytorch" ? undefined : prevBackend
            )
          );
        }
      } catch {
        // Ignore transient polling failures so active UI is undisturbed.
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [config, model, running]);

  const handleTrackChange = (nextTrack: string) => {
    if (!config || running) return;
    applyTrackAndModelSelection(
      config,
      nextTrack,
      model,
      true,
      Boolean(boardInfo?.online)
    );
  };

  const handleModelChange = (nextModel: ModelKey) => {
    if (!config || running) return;
    applyTrackAndModelSelection(
      config,
      selectedTrack,
      nextModel,
      true,
      Boolean(boardInfo?.online)
    );
  };

  const handleReloadModels = async () => {
    if (!config || running || reloadingModels) return;
    setReloadingModels(true);
    try {
      const reloaded = await reloadModels(config.token);
      if (!mountedRef.current) return;
      const nextCfg: ConfigResponse = {
        ...config,
        models: reloaded.models,
        model_specs: reloaded.model_specs,
        reports: reloaded.reports,
      };
      setConfig(nextCfg);
      const targetModel = reloaded.models.includes(model)
        ? model
        : (reloaded.models[0] ?? "gru_dt");
      applyTrackAndModelSelection(
        nextCfg,
        selectedTrack,
        targetModel,
        false,
        Boolean(boardInfo?.online)
      );
      setStatusMessage(`已刷新模型列表（${reloaded.models.length} 个）。`);
      setStatusError(false);
    } catch (err) {
      if (mountedRef.current) {
        setStatusMessage(err instanceof Error ? err.message : "刷新模型失败");
        setStatusError(true);
      }
    } finally {
      if (mountedRef.current) {
        setReloadingModels(false);
      }
    }
  };

  const handleClearBoardLogs = async () => {
    if (!config) return;
    try {
      await clearBoardLogs(config.token);
      if (mountedRef.current) {
        setBoardLogs([]);
      }
    } catch {
      // Ignore clear failure
    }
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
    setStatusMessage(
      backend === "k230_board" || backend === "compare_board"
        ? "已下发至 CanMV K230 开发板"
        : "正在推理…"
    );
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
            `已保存，耗时 ${jobState.result.elapsed_seconds.toFixed(2)} 秒`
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
    if (row.results.length === 2) {
      const hasBoard = row.results.some((r) => r.backend === "k230_board");
      setBackend(hasBoard ? "compare_board" : "compare");
    } else if (row.results[0]) {
      setBackend(row.results[0].backend);
    }
    setActiveResult(row);
    setResultState("history");
    setStatusMessage(`已载入 ${formatLocalTime(row.created)} 记录`);
    setStatusError(false);
  };

  const handleRunDualTrack = async (
    tempC: number,
    dtBackend: DualTrackBackend
  ) => {
    if (!config || !selectedSample || dualTrackLoading) return;
    setDualTrackLoading(true);
    setDualTrackError(null);
    try {
      const res = await analyzeDualTrack(
        { sample_id: selectedSample.id, temp_c: tempC, backend: dtBackend },
        config.token
      );
      if (mountedRef.current) {
        setDualTrackResult(res);
      }
    } catch (err) {
      if (mountedRef.current) {
        setDualTrackError(
          err instanceof Error ? err.message : "双轨协同推理失败"
        );
      }
    } finally {
      if (mountedRef.current) {
        setDualTrackLoading(false);
      }
    }
  };

  const currentSpec = modelSpecs[model];
  const boardOnline = Boolean(boardInfo?.online);
  const canRun = useMemo(() => {
    if (!config || !selectedSample) return false;
    if (
      currentSpec &&
      !currentSpec.supported_backends.includes(backend)
    ) {
      return false;
    }
    if (
      (backend === "k230_board" || backend === "compare_board") &&
      !boardOnline
    ) {
      return false;
    }
    if (
      (backend === "simulator" || backend === "compare") &&
      (!config.reports?.[model] || !config.remote_host)
    ) {
      return false;
    }
    return true;
  }, [backend, boardOnline, config, currentSpec, model, selectedSample]);

  return (
    <main className="mx-auto max-w-[1660px] px-4 py-6 sm:px-[3%] sm:py-8">
      {/* Compact Header */}
      <header className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-[12px] border-[0.5px] border-[var(--line)] bg-[var(--surface)] px-5 py-3.5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[8px] bg-[var(--green-soft)] text-[var(--green)]">
            <Microscope className="h-4 w-4" />
          </div>
          <h1 className="text-[14px] font-semibold tracking-tight text-[var(--ink)]">
            青鳉胚胎时序质量评估工作台
          </h1>
        </div>
      </header>

      {/* Main 3-Column Workspace */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-[260px_minmax(340px,1fr)] xl:grid-cols-[268px_minmax(380px,1fr)_360px]">
        <ControlSidebar
          tracks={tracks}
          selectedTrack={selectedTrack}
          onSelectTrack={handleTrackChange}
          selectedSample={selectedSample}
          dataset={config?.dataset ?? null}
          availableModels={config?.models ?? ["gru_dt", "single"]}
          modelSpecs={modelSpecs}
          model={model}
          onSelectModel={handleModelChange}
          onReloadModels={handleReloadModels}
          reloadingModels={reloadingModels}
          backend={backend}
          onSelectBackend={setBackend}
          boardInfo={boardInfo}
          remoteHost={config?.remote_host}
          running={running}
          canRun={canRun}
          onRun={handleRun}
          statusMessage={statusMessage}
          statusError={statusError}
        />

        <ObservationPanel
          contract={contract}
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
            modelSpec={currentSpec}
            latestBoardLog={
              boardLogs.length > 0 ? boardLogs[boardLogs.length - 1].line : null
            }
            isBoardBackend={
              backend === "k230_board" || backend === "compare_board"
            }
          />
        </div>
      </div>

      {/* Dual-Track Multimodal Cross-Check Workspace */}
      <DualTrackPanel
        info={dualTrackInfo}
        boardInfo={boardInfo}
        latestBoardLog={
          boardLogs.length > 0 ? boardLogs[boardLogs.length - 1].line : null
        }
        selectedSample={selectedSample}
        result={dualTrackResult}
        loading={dualTrackLoading}
        error={dualTrackError}
        onRun={handleRunDualTrack}
      />

      {/* Live K230 Board Console */}
      <BoardConsolePanel
        board={boardInfo}
        logs={boardLogs}
        onClearLogs={handleClearBoardLogs}
      />

      {/* Persisted History Table */}
      <HistoryPanel
        records={history}
        modelSpecs={modelSpecs}
        running={running}
        onSaveNote={handleSaveNote}
        onViewRecord={handleViewRecord}
      />
    </main>
  );
}

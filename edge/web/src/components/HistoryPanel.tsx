"use client";

import { useEffect, useState } from "react";
import { Download, Eye, History, Save } from "lucide-react";
import type { BackendResult, ModelSpec, PredictionRecord } from "@/types/edge";
import {
  formatHours,
  formatLabelName,
  formatLocalTime,
  formatModelShort,
  formatPct,
  formatTrackSlash,
} from "@/lib/format";

interface HistoryPanelProps {
  records: PredictionRecord[];
  modelSpecs?: Record<string, ModelSpec>;
  running: boolean;
  onSaveNote: (predictionId: string, note: string) => Promise<void>;
  onViewRecord: (record: PredictionRecord) => void;
}

interface HistoryRowProps {
  record: PredictionRecord;
  modelSpecs?: Record<string, ModelSpec>;
  running: boolean;
  onSaveNote: (predictionId: string, note: string) => Promise<void>;
  onViewRecord: (record: PredictionRecord) => void;
}

function shortBackendTag(backend: BackendResult["backend"]): string {
  if (backend === "k230_board") return "K230实物";
  if (backend === "simulator") return "模拟";
  if (backend === "onnx") return "ONNX";
  return "原模型";
}

function HistoryRow({
  record,
  modelSpecs,
  running,
  onSaveNote,
  onViewRecord,
}: HistoryRowProps) {
  const [note, setNote] = useState(record.note ?? "");
  const [saving, setSaving] = useState(false);
  const [savedFlag, setSavedFlag] = useState(false);

  useEffect(() => {
    setNote(record.note ?? "");
    setSavedFlag(false);
  }, [record.id, record.note]);

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSaveNote(record.id, note);
      setSavedFlag(true);
    } finally {
      setSaving(false);
    }
  };

  const label = formatLabelName(record.label);

  return (
    <tr className="border-b border-[var(--line)] align-top transition-colors hover:bg-[var(--surface-subtle)]/70">
      <td className="px-3 py-2.5 whitespace-nowrap text-[11px] text-[var(--muted)] tabular-nums">
        {formatLocalTime(record.created)}
      </td>
      <td className="px-3 py-2.5 whitespace-nowrap text-[11px]">
        <div className="font-medium text-[var(--ink)]">
          {formatTrackSlash(record.track_id)}
        </div>
        <div className="text-[var(--muted)]">
          {formatHours(record.relative_time_s)}
        </div>
      </td>
      <td className="px-3 py-2.5 text-[11px]">
        <span className="inline-block max-w-[180px] truncate rounded bg-[#f1f3f0] px-2 py-0.5 text-[var(--ink)]">
          {formatModelShort(record.model, record.model_title, modelSpecs)}
        </span>
      </td>
      <td className="px-3 py-2.5 whitespace-nowrap text-[11px]">
        <span
          className={`font-semibold ${
            label === "NODAL" ? "text-[var(--amber)]" : "text-[var(--green)]"
          }`}
        >
          {label}
        </span>
      </td>
      <td className="px-3 py-2.5 whitespace-nowrap text-[11px] leading-relaxed">
        {record.results.map((r) => (
          <div key={`${record.id}-${r.backend}`}>
            <span className="text-[var(--muted)]">
              {shortBackendTag(r.backend)} ·{" "}
            </span>
            <span
              className={`font-medium ${
                r.predicted_class === "NODAL"
                  ? "text-[var(--amber)]"
                  : "text-[var(--green)]"
              }`}
            >
              {r.predicted_class}
            </span>{" "}
            <span className="tabular-nums text-[var(--muted)]">
              {formatPct(Math.max(r.scores.NORMAL, r.scores.NODAL))}
            </span>
          </div>
        ))}
      </td>
      <td className="px-3 py-2.5">
        <textarea
          aria-label="复核备注"
          maxLength={2000}
          value={note}
          onChange={(e) => {
            setNote(e.target.value);
            if (savedFlag) setSavedFlag(false);
          }}
          placeholder="填写形态复核或演示备注…"
          className="min-h-[52px] w-[200px] resize-y rounded border border-[var(--line)] bg-white p-1.5 text-[11px] text-[var(--ink)] placeholder:text-[var(--muted)]/60"
        />
      </td>
      <td className="px-3 py-2.5 whitespace-nowrap">
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            disabled={saving}
            onClick={handleSave}
            className="inline-flex items-center gap-1 rounded border border-[var(--line)] bg-white px-2 py-1 text-[11px] text-[var(--ink)] transition-colors hover:bg-[var(--surface-subtle)] disabled:opacity-50"
          >
            <Save className="h-3 w-3" />
            <span>{saving ? "保存中" : savedFlag ? "已保存" : "保存"}</span>
          </button>
          <button
            type="button"
            disabled={running}
            onClick={() => onViewRecord(record)}
            className="inline-flex items-center gap-1 rounded border border-[var(--line)] bg-white px-2 py-1 text-[11px] text-[var(--green)] transition-colors hover:bg-[var(--green-soft)] disabled:opacity-45"
          >
            <Eye className="h-3 w-3" />
            <span>查看</span>
          </button>
        </div>
      </td>
    </tr>
  );
}

export function HistoryPanel({
  records,
  modelSpecs,
  running,
  onSaveNote,
  onViewRecord,
}: HistoryPanelProps) {
  return (
    <section className="mt-5 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <History className="h-4 w-4 text-[var(--green)]" />
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">
            观察记录
          </h2>
          <span className="rounded bg-[#f1f3f0] px-2 py-0.5 text-[11px] text-[var(--muted)]">
            {records.length} 条
          </span>
        </div>

        <div className="flex items-center gap-3">
          <a
            href="/api/export.csv"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--line)] bg-white px-2.5 py-1.5 text-xs font-medium text-[var(--green)] transition-colors hover:bg-[var(--green-soft)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>导出 CSV</span>
          </a>
          <a
            href="/api/export.json"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--line)] bg-white px-2.5 py-1.5 text-xs font-medium text-[var(--green)] transition-colors hover:bg-[var(--green-soft)]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>导出 JSON</span>
          </a>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-[var(--line)] text-[11px] font-medium text-[var(--muted)]">
              <th className="px-3 py-2 font-medium">运行时间</th>
              <th className="px-3 py-2 font-medium">胚胎 / 判定时点</th>
              <th className="px-3 py-2 font-medium">模型</th>
              <th className="px-3 py-2 font-medium">人工标注</th>
              <th className="px-3 py-2 font-medium">推理结果</th>
              <th className="px-3 py-2 font-medium">复核备注</th>
              <th className="px-3 py-2 font-medium">操作</th>
            </tr>
          </thead>
          <tbody>
            {records.length === 0 ? (
              <tr>
                <td
                  colSpan={7}
                  className="px-3 py-8 text-center text-xs text-[var(--muted)]"
                >
                  暂无观察记录，点击左侧“开始推理”后将自动保存至本地 SQLite 数据库。
                </td>
              </tr>
            ) : (
              records.map((record) => (
                <HistoryRow
                  key={record.id}
                  record={record}
                  modelSpecs={modelSpecs}
                  running={running}
                  onSaveNote={onSaveNote}
                  onViewRecord={onViewRecord}
                />
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

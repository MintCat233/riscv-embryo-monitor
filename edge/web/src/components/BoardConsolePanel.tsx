"use client";

import { useEffect, useRef } from "react";
import { Terminal, Trash2 } from "lucide-react";
import type { BoardInfo, BoardLogEntry } from "@/types/edge";

interface BoardConsolePanelProps {
  board: BoardInfo | null;
  logs: BoardLogEntry[];
  onClearLogs: () => void;
}

export function BoardConsolePanel({
  board,
  logs,
  onClearLogs,
}: BoardConsolePanelProps) {
  const consoleRef = useRef<HTMLDivElement | null>(null);
  const online = Boolean(board?.online);

  useEffect(() => {
    const el = consoleRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logs.length]);

  const onlineSummary = [
    board?.board_name || "K230",
    board?.transport || "",
    board?.ip ? `(${board.ip})` : "",
    board?.nncase ? `nncase ${board.nncase}` : "",
    `${board?.models.length ?? 0} 个模型`,
  ]
    .filter(Boolean)
    .join(" / ");

  return (
    <section className="mt-5 rounded-[12px] border-[0.5px] border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 shrink-0 text-[var(--green)]" />
            <h2 className="text-[14px] font-semibold text-[var(--ink)]">
              CanMV K230 开发板日志
            </h2>
          </div>
          <span
            className={`rounded-[4px] px-2 py-0.5 text-[12px] font-medium ${
              online
                ? "bg-[var(--green-soft)] text-[var(--green)]"
                : "bg-[#f1f3f0] text-[var(--muted)]"
            }`}
          >
            {online ? `在线（${onlineSummary}）` : "未连接开发板"}
          </span>
        </div>

        <button
          type="button"
          disabled={logs.length === 0}
          onClick={onClearLogs}
          className="inline-flex h-8 items-center gap-1.5 rounded-[6px] border-[0.5px] border-[var(--line)] bg-white px-2.5 text-[12px] text-[var(--muted)] transition-colors duration-[250ms] ease-out hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] disabled:opacity-45"
        >
          <Trash2 className="h-3.5 w-3.5 shrink-0" />
          <span>清空</span>
        </button>
      </div>

      <div
        ref={consoleRef}
        aria-live="polite"
        className="h-[190px] overflow-y-auto rounded-[8px] border-[0.5px] border-black/20 bg-[#16211e] px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-[#dcebe4]"
      >
        {logs.length === 0 ? (
          <div className="text-[#8ba399]">等待日志输出…</div>
        ) : (
          logs.map((item) => {
            const levelColor =
              item.level === "error"
                ? "text-[#f29b8e]"
                : item.level === "warn"
                  ? "text-[#f0c68c]"
                  : "text-[#dcebe4]";
            return (
              <div key={item.seq} className={`break-words ${levelColor}`}>
                <span className="text-[#7fa393]">[{item.ts}]</span>{" "}
                {item.request_id ? (
                  <span className="text-[#9ec5b5]">
                    ({item.request_id.slice(0, 8)}){" "}
                  </span>
                ) : null}
                <span>{item.line}</span>
              </div>
            );
          })
        )}
      </div>
    </section>
  );
}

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

  return (
    <section className="mt-5 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2">
            <Terminal className="h-4 w-4 text-[var(--green)]" />
            <h2 className="text-[15px] font-semibold text-[var(--ink)]">
              CanMV K230 开发板实时日志与模型上报
            </h2>
          </div>
          <span
            className={`rounded-md px-2.5 py-0.5 text-[11px] font-medium ${
              online
                ? "bg-[var(--green-soft)] text-[var(--green)]"
                : "bg-[#f1f3f0] text-[var(--muted)]"
            }`}
          >
            {online
              ? `在线 · ${board?.board_name || "K230"}${board?.transport ? ` · ${board.transport}` : ""}${board?.ip ? ` (${board.ip})` : ""}${board?.nncase ? ` · nncase ${board.nncase}` : ""} · 已上报 ${board?.models.length ?? 0} 个模型`
              : "未连接开发板（运行 board_agent_wifi.py 或串口桥接后自动同步）"}
          </span>
        </div>

        <button
          type="button"
          disabled={logs.length === 0}
          onClick={onClearLogs}
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--line)] bg-white px-2.5 py-1 text-xs text-[var(--muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)] disabled:opacity-45"
        >
          <Trash2 className="h-3.5 w-3.5" />
          <span>清空日志</span>
        </button>
      </div>

      <div
        ref={consoleRef}
        aria-live="polite"
        className="h-[190px] overflow-y-auto rounded-lg bg-[#16211e] px-3.5 py-2.5 font-mono text-[11px] leading-relaxed text-[#dcebe4] ring-1 ring-inset ring-black/20"
      >
        {logs.length === 0 ? (
          <div className="text-[#8ba399]">
            等待 K230 开发板连接或推理任务日志…（往 TF 卡 /sdcard/embryo_demo/models/ 拖入 .kmodel 即可零配置自动识别并出现在上方模型列表）
          </div>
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

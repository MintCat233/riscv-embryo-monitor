"use client";

import { useEffect, useMemo, useRef } from "react";
import { ChevronLeft, ChevronRight, Clock, Film } from "lucide-react";
import type { InputContract, SampleItem, TimelineFrame } from "@/types/edge";
import {
  formatDeltaMinutes,
  formatHours,
  formatTrackSlash,
  getFrameImageUrl,
  getFrameKey,
} from "@/lib/format";

interface ObservationPanelProps {
  contract: InputContract;
  selectedSample: SampleItem | null;
  availableSamples: SampleItem[];
  timelineFrames: TimelineFrame[];
  running: boolean;
  scrollResetKey: string;
  onSelectSample: (sampleId: string) => void;
}

export function ObservationPanel({
  contract,
  selectedSample,
  availableSamples,
  timelineFrames,
  running,
  scrollResetKey,
  onSelectSample,
}: ObservationPanelProps) {
  const filmstripRef = useRef<HTMLDivElement | null>(null);
  const isSingle = contract === "single";

  useEffect(() => {
    if (filmstripRef.current) {
      filmstripRef.current.scrollLeft = 0;
    }
  }, [scrollResetKey]);

  const { choiceByKey, selectedKeys, startKey, endKey } = useMemo(() => {
    const map = new Map<string, SampleItem>();
    for (const row of availableSamples) {
      const anchor = isSingle ? row.frames[row.frames.length - 1] : row.frames[0];
      if (anchor) {
        map.set(getFrameKey(anchor), row);
      }
    }
    const keys = new Set(
      selectedSample ? selectedSample.frames.map(getFrameKey) : []
    );
    const start =
      selectedSample && selectedSample.frames.length > 0
        ? getFrameKey(
            isSingle
              ? selectedSample.frames[selectedSample.frames.length - 1]
              : selectedSample.frames[0]
          )
        : null;
    const end =
      selectedSample && selectedSample.frames.length > 0
        ? getFrameKey(selectedSample.frames[selectedSample.frames.length - 1])
        : null;
    return { choiceByKey: map, selectedKeys: keys, startKey: start, endKey: end };
  }, [availableSamples, isSingle, selectedSample]);

  const lastIndex = selectedSample ? selectedSample.frames.length - 1 : -1;
  const targetFrame =
    selectedSample && lastIndex >= 0 ? selectedSample.frames[lastIndex] : null;

  const scrollFilmstrip = (delta: number) => {
    filmstripRef.current?.scrollBy({ left: delta, behavior: "smooth" });
  };

  return (
    <section className="min-w-0 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 shadow-[0_1px_2px_rgba(32,48,45,0.04)]">
      {/* Header */}
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-[15px] font-semibold text-[var(--ink)]">判定帧</h2>
          <p className="mt-0.5 text-xs text-[var(--muted)]">
            {selectedSample && targetFrame
              ? `第 ${targetFrame.frame_index} 帧 · ${formatTrackSlash(selectedSample.track_id)}`
              : "请选择胚胎个体与观察时点"}
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded bg-[#f1f3f0] px-2.5 py-1 text-[11px] font-medium text-[var(--ink)] whitespace-nowrap">
          <Clock className="h-3.5 w-3.5 text-[var(--green)]" />
          {selectedSample
            ? `采集后 ${formatHours(selectedSample.relative_time_s)}`
            : "—"}
        </span>
      </div>

      {/* Main Microscope Stage */}
      <div className="relative flex h-[320px] sm:h-[350px] items-center justify-center overflow-hidden rounded-lg bg-[var(--stage-bg)] ring-1 ring-inset ring-black/15">
        {selectedSample && lastIndex >= 0 ? (
          <>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={getFrameImageUrl(selectedSample.id, lastIndex)}
              alt="当前判定帧的胚胎裁剪图"
              className="h-full w-full object-contain"
            />
            <div className="pointer-events-none absolute bottom-2.5 left-2.5 rounded bg-black/55 px-2.5 py-1 text-[11px] text-white/90 backdrop-blur-xs">
              {isSingle
                ? `单帧输入 · 第 ${targetFrame?.frame_index} 帧`
                : `4 帧因果窗口 · 末帧 #${targetFrame?.frame_index}`}
            </div>
          </>
        ) : (
          <div className="px-4 text-center text-xs text-white/60">
            暂无可展示图像
          </div>
        )}
      </div>

      {/* Causal 4-Frame Input Strip for gru_dt contract */}
      {!isSingle && selectedSample && selectedSample.frames.length > 1 && (
        <div className="mt-4 rounded-lg border border-[var(--line)] bg-[var(--surface-subtle)] p-3">
          <div className="mb-2 flex items-center justify-between gap-2 text-[11px]">
            <span className="font-medium text-[var(--ink)]">
              当前送入时序模型的 4 帧因果序列
            </span>
            <span className="text-[var(--muted)]">
              {formatHours(selectedSample.frames[0].relative_time_s)} —{" "}
              {formatHours(selectedSample.relative_time_s)}
            </span>
          </div>
          <div className="grid grid-cols-4 gap-2">
            {selectedSample.frames.map((frame, idx) => {
              const isLast = idx === selectedSample.frames.length - 1;
              const deltaToTarget =
                selectedSample.relative_time_s - frame.relative_time_s;
              return (
                <div
                  key={getFrameKey(frame)}
                  className={`rounded-md border p-1.5 text-center text-[10px] ${
                    isLast
                      ? "border-[var(--green)] bg-[var(--green-soft)] text-[var(--green)]"
                      : "border-[var(--line)] bg-white text-[var(--muted)]"
                  }`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={getFrameImageUrl(selectedSample.id, idx)}
                    alt={`输入第 ${idx + 1} 帧（#${frame.frame_index}）`}
                    className="mb-1 aspect-[5/4] w-full rounded object-cover bg-[var(--stage-bg)]"
                  />
                  <div className="font-medium text-[var(--ink)]">
                    #{frame.frame_index}
                  </div>
                  <div>
                    {isLast ? "判定帧 (0m)" : `-${formatDeltaMinutes(deltaToTarget)}`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Filmstrip Timeline */}
      <div className="mt-5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Film className="h-4 w-4 text-[var(--green)]" />
          <h3 className="text-[14px] font-semibold text-[var(--ink)]">
            本次可用历史
          </h3>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            aria-label="向左滚动历史图片"
            onClick={() => scrollFilmstrip(-330)}
            className="inline-flex h-7 w-8 items-center justify-center rounded border border-[var(--line)] bg-white text-[var(--ink)] transition-colors hover:bg-[var(--surface-subtle)]"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <button
            type="button"
            aria-label="向右滚动历史图片"
            onClick={() => scrollFilmstrip(330)}
            className="inline-flex h-7 w-8 items-center justify-center rounded border border-[var(--line)] bg-white text-[var(--ink)] transition-colors hover:bg-[var(--surface-subtle)]"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      <p className="mt-1.5 text-[11px] text-[var(--muted)]">
        {isSingle
          ? "左右滑动，点击要判断的图片。"
          : "左右滑动，点击起始帧；自动按原采样规则选取四帧，判断两小时后的末帧。"}
      </p>

      <div
        ref={filmstripRef}
        aria-label="观察帧时间轴"
        className="filmstrip-scroll mt-2 flex gap-2 overflow-x-auto pb-2.5 pt-1 snap-x snap-proximity"
      >
        {timelineFrames.map((frame) => {
          const choice = choiceByKey.get(frame.key);
          const isInput = selectedKeys.has(frame.key);
          const isStart = frame.key === startKey;
          const isTarget = !isSingle && frame.key === endKey;
          const roleText = isStart
            ? isSingle
              ? "已选择"
              : "起始帧"
            : isTarget
              ? "判定帧"
              : !isSingle && isInput
                ? "输入帧"
                : "\u00A0";

          return (
            <button
              key={frame.key}
              type="button"
              disabled={running || !choice}
              aria-pressed={isStart}
              aria-label={`${isSingle ? "选择观察帧" : "选择起始帧"} ${frame.frame_index}，采集后 ${formatHours(frame.relative_time_s)}${choice ? "" : "，后续帧不足"}`}
              onClick={() => {
                if (!running && choice) {
                  onSelectSample(choice.id);
                }
              }}
              className={`w-[98px] shrink-0 snap-start rounded-md border-2 p-1 text-center text-[10px] transition-colors ${
                isStart
                  ? "border-[var(--green)] bg-[var(--green-soft)] text-[var(--green)]"
                  : isInput
                    ? "border-[#9bbba9] bg-[#f4f7f5] text-[var(--ink)]"
                    : "border-transparent bg-[#f6f7f4] text-[var(--muted)] hover:border-[var(--line-strong)]"
              } ${isTarget ? "shadow-[inset_0_-3px_0_var(--green)]" : ""} ${
                choice ? "cursor-pointer" : "cursor-default opacity-40"
              }`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={frame.url}
                alt={`第${frame.frame_index}帧`}
                loading="lazy"
                className="mb-1 block h-[70px] w-full rounded-[3px] object-cover bg-[var(--stage-bg)]"
              />
              <span className="block font-medium">
                {formatHours(frame.relative_time_s)}
              </span>
              <span className="block h-4 leading-4">{roleText}</span>
            </button>
          );
        })}
      </div>

      <p className="mt-1 text-[11px] text-[var(--muted)]">
        {selectedSample && targetFrame
          ? isSingle
            ? `当前输入：第 ${targetFrame.frame_index} 帧`
            : `输入帧：${selectedSample.frames.map((f) => f.frame_index).join(" → ")} · ${formatHours(selectedSample.frames[0].relative_time_s)}—${formatHours(selectedSample.relative_time_s)}`
          : "\u00A0"}
      </p>
    </section>
  );
}

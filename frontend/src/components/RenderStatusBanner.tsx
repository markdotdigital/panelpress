import { useEffect, useState } from "react";
import { AlertTriangle, Loader2, RotateCcw, Square, X, Zap } from "lucide-react";
import type {
  ActiveEngineRender,
  PageRenderBatchState,
  RenderProgressState,
} from "../types/api";

export interface ExternalBusyEngine {
  engineId: string;
  engineName: string;
  activeRender: ActiveEngineRender;
}

export interface FailedBatchSummary {
  pageNumber: number;
  slotIds: string[];
  engineName?: string;
}

interface RenderStatusBannerProps {
  activePageNumber: number;
  renderProgress: Record<string, RenderProgressState>;
  batchState: PageRenderBatchState | null;
  busyAction: string | null;
  externalBusyEngines?: ExternalBusyEngine[];
  failedBatch?: FailedBatchSummary | null;
  modelLabels?: Record<string, string>;
  onStopBatch?: () => void;
  onJumpToPage?: (pageNumber: number) => void;
  onRetryFailed?: () => void;
  onDismissFailed?: () => void;
}

function formatElapsed(startedAt: number | undefined, nowMs: number): string {
  if (!startedAt || nowMs <= startedAt) return "0:00";
  const sec = Math.max(0, Math.floor((nowMs - startedAt) / 1000));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function formatBusyLabel(busyAction: string | null): string | null {
  switch (busyAction) {
    case "composite":
      return "Assembling finished page…";
    case "pdf":
      return "Exporting print-ready PDF…";
    case "continuity":
      return "Building character reference sheet…";
    case "blueprint":
      return "Generating layout preview…";
    case "render_page":
      return "Rendering page panels…";
    case "audit_page":
      return "Checking all panels on page…";
    default:
      return null;
  }
}

export function RenderStatusBanner({
  activePageNumber,
  renderProgress,
  batchState,
  busyAction,
  externalBusyEngines = [],
  failedBatch = null,
  modelLabels = {},
  onStopBatch,
  onJumpToPage,
  onRetryFailed,
  onDismissFailed,
}: RenderStatusBannerProps) {
  const entries = Object.values(renderProgress);
  const primary =
    entries.find((e) => e.status === "rendering") ??
    entries.find((e) => e.status === "starting") ??
    entries[0] ??
    null;

  const hasLocalActivity = Boolean(batchState || primary || formatBusyLabel(busyAction));
  const hasExternalBusy = externalBusyEngines.length > 0;
  const hasRetryBanner = Boolean(
    !batchState &&
      failedBatch &&
      failedBatch.pageNumber === activePageNumber &&
      failedBatch.slotIds.length > 0 &&
      onRetryFailed
  );
  const isVisible = hasLocalActivity || hasExternalBusy || hasRetryBanner;
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    if (!isVisible) return;
    setNowMs(Date.now());
    if (typeof globalThis.setInterval !== "function") return;
    const id = globalThis.setInterval(() => setNowMs(Date.now()), 1000);
    return () => {
      if (typeof globalThis.clearInterval === "function") {
        globalThis.clearInterval(id);
      }
    };
  }, [isVisible]);

  if (!isVisible) return null;

  const extBar = hasExternalBusy ? (
    <div
      data-testid="external-busy-banner"
      className="flex items-center justify-between gap-2 flex-wrap px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-400/45 text-[11px] text-amber-100"
    >
      <div className="flex items-center gap-2 min-w-0">
        <Zap className="w-3.5 h-3.5 text-amber-300 shrink-0 animate-pulse" />
        <span className="truncate">
          {externalBusyEngines
            .map(({ engineName, activeRender }) => {
              const sec = Math.max(
                0,
                Math.floor(activeRender.elapsed_sec ?? 0)
              );
              const mins = Math.floor(sec / 60);
              const rem = sec % 60;
              const isCastSheet =
                activeRender.kind === "cast_sheet" ||
                String(activeRender.panel_id || "").startsWith("cast_");
              if (isCastSheet) {
                const who =
                  activeRender.profile_name ||
                  activeRender.profile_id ||
                  String(activeRender.panel_id || "").replace(/^cast_/, "") ||
                  "character";
                return `${engineName} busy: ${activeRender.project_slug} · Cast Sheet (${who}) (${mins}:${String(rem).padStart(2, "0")})`;
              }
              return `${engineName} busy: ${activeRender.project_slug} · P${activeRender.page_number} ${activeRender.slot_id.toUpperCase()} (${mins}:${String(rem).padStart(2, "0")})`;
            })
            .join(" | ")}
        </span>
      </div>
    </div>
  ) : null;

  const retryBar = hasRetryBanner && failedBatch ? (
    <div
      data-testid="failed-batch-banner"
      className="flex items-center justify-between gap-2 flex-wrap px-2.5 py-1.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-[11px] text-[#E6E8EC]"
    >
      <div className="flex items-center gap-2 min-w-0">
        <AlertTriangle className="w-3.5 h-3.5 text-[#E5484D] shrink-0" />
        <span className="truncate">
          Page {failedBatch.pageNumber} halted ({failedBatch.slotIds.map((s) => s.toUpperCase()).join(", ")})
          {failedBatch.engineName ? ` on ${failedBatch.engineName}` : ""}
        </span>
      </div>
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          data-testid="retry-failed-slots-btn"
          disabled={Boolean(busyAction)}
          onClick={onRetryFailed}
          className="px-2.5 py-1 rounded bg-[#E5484D] hover:bg-[#d63b40] text-white text-[10px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
        >
          <RotateCcw className="w-3 h-3" />
          <span>Retry Failed ({failedBatch.slotIds.length})</span>
        </button>
        {onDismissFailed && (
          <button
            type="button"
            data-testid="dismiss-failed-slots-btn"
            aria-label="Dismiss failed batch notice"
            onClick={onDismissFailed}
            className="p-1 rounded text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    </div>
  ) : null;

  if (!hasLocalActivity) {
    return (
      <div
        data-testid="render-status-banner"
        aria-live="polite"
        className="shrink-0 bg-[#141720] border-b border-white/[0.08] px-3 py-2 space-y-1.5 z-10"
      >
        {extBar}
        {retryBar}
      </div>
    );
  }

  const startedAt = batchState?.startedAt ?? primary?.started_at;
  const elapsedText = formatElapsed(startedAt, nowMs);
  const totalSteps = primary?.total_steps ?? 0;
  const step = primary?.step ?? 0;
  const hasSteps = totalSteps > 0 && step > 0;
  const stepPct = hasSteps
    ? Math.max(1, Math.min(100, Math.round((step / totalSteps) * 100)))
    : null;

  const isWarmingUp = Boolean(
    primary && (!hasSteps || primary.status === "starting" || primary.status === "queued")
  );
  const stageLabel = primary
    ? hasSteps
      ? `Sampling step ${step}/${totalSteps} (${stepPct}%)`
      : primary.status === "queued"
      ? "Queued"
      : primary.stage && primary.stage !== "rendering"
      ? primary.stage
      : "Preparing model & prompt…"
    : formatBusyLabel(busyAction) ?? "Working…";

  const headline = batchState
    ? batchState.activeSlotId
      ? `Rendering Page ${batchState.pageNumber} · ${batchState.activeSlotId.toUpperCase()} (${Math.min(
          batchState.slotOrder.length,
          batchState.completedSlots.length + batchState.failedSlots.length + 1
        )} of ${batchState.slotOrder.length})`
      : busyAction === "composite"
      ? `Assembling Page ${batchState.pageNumber}…`
      : `Finishing Page ${batchState.pageNumber}…`
    : primary
    ? `Rendering ${
        primary.page_number ? `P${primary.page_number} ` : ""
      }${primary.slot_id.toUpperCase()}`
    : formatBusyLabel(busyAction) ?? "Working…";

  const rawModel = (primary?.model || batchState?.model || "").trim();
  const displayModel = rawModel ? modelLabels[rawModel] || rawModel : null;
  const engineLabel =
    batchState?.engineName || primary?.engine_name || primary?.engine_id || null;
  const engineModelTag = [engineLabel, displayModel].filter(Boolean).join(" · ");

  const targetPageNum = batchState?.pageNumber ?? primary?.page_number ?? null;
  const showJumpToPage =
    Boolean(onJumpToPage) &&
    targetPageNum !== null &&
    targetPageNum !== activePageNumber;

  const overallBatchPct = batchState
    ? Math.max(
        4,
        Math.min(
          100,
          Math.round(
            ((batchState.completedSlots.length +
              batchState.failedSlots.length +
              (stepPct != null ? stepPct / 100 : 0.1)) /
              Math.max(1, batchState.slotOrder.length)) *
              100
          )
        )
      )
    : stepPct;

  return (
    <div
      data-testid="render-status-banner"
      aria-live="polite"
      className="shrink-0 bg-[#141720] border-b border-[#E5484D]/40 px-3 py-2 space-y-1.5 z-10"
    >
      {extBar}
      {retryBar}
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <span className="relative flex h-2.5 w-2.5 shrink-0">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#E5484D] opacity-75" />
            <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-[#E5484D]" />
          </span>
          <span className="text-xs font-semibold text-[#E6E8EC] truncate">{headline}</span>
          {engineModelTag && (
            <span className="hidden sm:inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3] truncate max-w-[260px]">
              <Zap className="w-2.5 h-2.5 text-amber-300 shrink-0" />
              <span className="truncate">{engineModelTag}</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0 text-[11px]">
          <span className="text-[#8C93A3] flex items-center gap-1">
            {isWarmingUp && <Loader2 className="w-3 h-3 animate-spin text-[#E5484D]" />}
            <span>{stageLabel}</span>
          </span>
          {startedAt && (
            <span
              data-testid="render-banner-elapsed"
              className="font-mono text-[#E6E8EC] px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08]"
            >
              {elapsedText}
            </span>
          )}
          {showJumpToPage && targetPageNum && (
            <button
              type="button"
              onClick={() => onJumpToPage?.(targetPageNum)}
              className="px-2 py-0.5 rounded bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.12] text-[10px] font-medium text-[#E6E8EC] cursor-pointer"
            >
              Go to P{targetPageNum}
            </button>
          )}
          {batchState && onStopBatch && (
            <button
              type="button"
              data-testid="stop-render-batch-btn"
              disabled={batchState.stopping}
              onClick={onStopBatch}
              className="px-2 py-0.5 rounded bg-[#E5484D]/15 hover:bg-[#E5484D]/30 border border-[#E5484D]/60 text-[10px] font-semibold text-[#E5484D] flex items-center gap-1 cursor-pointer disabled:opacity-50"
            >
              <Square className="w-2.5 h-2.5" />
              <span>{batchState.stopping ? "Stopping…" : "Stop Batch"}</span>
            </button>
          )}
        </div>
      </div>

      {/* Determinate or warming-up progress bar */}
      <div className="w-full h-1.5 rounded-full bg-[#0B0C0F] overflow-hidden">
        <div
          className={`h-full transition-all duration-300 ${
            isWarmingUp && overallBatchPct === null
              ? "w-1/3 bg-[#E5484D] animate-pulse"
              : "bg-gradient-to-r from-[#E5484D] to-emerald-400"
          }`}
          style={
            overallBatchPct !== null
              ? { width: `${overallBatchPct}%` }
              : undefined
          }
        />
      </div>

      {/* Per-slot batch chips */}
      {batchState && batchState.slotOrder.length > 0 && (
        <div className="flex items-center gap-1.5 flex-wrap">
          {batchState.slotOrder.map((sid) => {
            const isDone = batchState.completedSlots.includes(sid);
            const isFailed = batchState.failedSlots.includes(sid);
            const isActive = batchState.activeSlotId === sid;
            const slotProg =
              renderProgress[`p${batchState.pageNumber}:${sid}`] ?? renderProgress[sid];
            const chipDetail = isDone
              ? "✓"
              : isFailed
              ? "!"
              : isActive
              ? slotProg && slotProg.total_steps > 0 && slotProg.step > 0
                ? `${Math.round((slotProg.step / slotProg.total_steps) * 100)}%`
                : "Running"
              : "Queued";
            return (
              <span
                key={sid}
                data-testid={`batch-chip-${sid}`}
                className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                  isDone
                    ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                    : isFailed
                    ? "bg-[#E5484D]/20 border-[#E5484D]/60 text-[#E5484D]"
                    : isActive
                    ? "bg-[#E5484D]/15 border-[#E5484D] text-[#E6E8EC]"
                    : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                }`}
              >
                {sid.toUpperCase()} · {chipDetail}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}

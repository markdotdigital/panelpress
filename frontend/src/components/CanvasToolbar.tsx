import { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  ChevronDown,
  Clapperboard,
  Dices,
  Eye,
  EyeOff,
  FileArchive,
  FileDown,
  Grid,
  Layers,
  MoreHorizontal,
  Play,
  ScrollText,
  ShieldCheck,
  Sparkles,
  Users,
} from "lucide-react";
import type { ChapterProductionJob, EngineEntry, EngineModelEntry } from "../types/api";
import { filterImageCheckpoints, isNonImageModelName, shortModelLabel } from "../utils/slice3";

interface CanvasToolbarProps {
  isCover: boolean;
  busyAction: string | null;
  missingSlotCount?: number;
  showBadges?: boolean;
  showRawArt?: boolean;
  castCount?: number;
  missingCastSheetCount?: number;
  imageEngines?: EngineEntry[];
  activeImageEngineId?: string | null;
  activeImageModel?: string | null;
  imageEngineModels?: EngineModelEntry[];
  pdfPath: string | null;
  cbzPath?: string | null;
  webtoonZipPath?: string | null;
  continuityPath: string | null;
  pdfUrl: string;
  cbzUrl?: string;
  webtoonZipUrl?: string;
  continuityUrl: string;
  onComposite: () => void;
  onBlueprintPage: () => void;
  onRenderPage: () => void;
  onRenderMissing?: () => void;
  onOpenQuickDrawer?: () => void;
  onAuditPage?: () => void;
  onOpenCastBible?: () => void;
  onChangeImageEngine?: (engineId: string) => void;
  onChangeImageModel?: (modelFile: string) => void;
  onExportPdf: () => void;
  onExportCbz?: () => void;
  onExportWebtoon?: () => void;
  onExportContinuity: () => void;
  onPlayComic?: () => void;
  onOpenChapterStudio?: () => void;
  chapterJob?: ChapterProductionJob | null;
  onOpenCoverMeta: () => void;
  onToggleBadges?: () => void;
  onToggleRawArt?: () => void;
}

export function CanvasToolbar({
  isCover,
  busyAction,
  missingSlotCount = 0,
  showBadges = false,
  showRawArt = false,
  castCount,
  missingCastSheetCount = 0,
  imageEngines,
  activeImageEngineId,
  activeImageModel,
  imageEngineModels,
  pdfPath,
  cbzPath = null,
  webtoonZipPath = null,
  continuityPath,
  pdfUrl,
  cbzUrl = "",
  webtoonZipUrl = "",
  continuityUrl,
  onComposite,
  onBlueprintPage,
  onRenderPage,
  onRenderMissing,
  onOpenQuickDrawer,
  onAuditPage,
  onOpenCastBible,
  onChangeImageEngine,
  onChangeImageModel,
  onExportPdf,
  onExportCbz,
  onExportWebtoon,
  onExportContinuity,
  onPlayComic,
  onOpenChapterStudio,
  chapterJob,
  onOpenCoverMeta,
  onToggleBadges,
  onToggleRawArt,
}: CanvasToolbarProps) {
  const selectableModels = filterImageCheckpoints(imageEngineModels ?? []);
  const effectiveActiveImageModel =
    activeImageModel && !isNonImageModelName(activeImageModel) ? activeImageModel : "";
  const showModelControl =
    Boolean(activeImageEngineId) && activeImageEngineId !== "blueprint-local";

  const moreRef = useRef<HTMLDetailsElement | null>(null);
  const summaryRef = useRef<HTMLElement | null>(null);
  const [alignRight, setAlignRight] = useState(false);

  const closeMoreMenu = () => {
    if (moreRef.current) {
      moreRef.current.open = false;
    }
  };

  useEffect(() => {
    if (typeof document === "undefined") return;
    const onPointerDown = (e: Event) => {
      const el = moreRef.current;
      if (!el || !el.open) return;
      if (!el.contains(e.target as Node)) {
        el.open = false;
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && moreRef.current?.open) {
        moreRef.current.open = false;
        summaryRef.current?.focus();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  const moreHasActiveOrBusy =
    Boolean(showRawArt) ||
    Boolean(showBadges) ||
    ["pdf", "cbz", "webtoon", "continuity", "blueprint"].includes(busyAction ?? "");

  return (
    <div
      data-testid="canvas-toolbar"
      className="w-full px-2 py-1 border-b border-white/[0.06] bg-[#0B0C0F]/95 flex flex-wrap items-center gap-1 shrink-0"
    >
      <button
        type="button"
        data-testid="toolbar-composite-btn"
        disabled={Boolean(busyAction)}
        onClick={onComposite}
        className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Layers className="w-3.5 h-3.5 text-[#8C93A3]" />
        <span>{busyAction === "composite" ? "Assembling..." : "Assemble Page"}</span>
      </button>

      <button
        type="button"
        data-testid="toolbar-render-page-btn"
        disabled={Boolean(busyAction)}
        onClick={onRenderPage}
        className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Play className="w-3.5 h-3.5 text-[#E5484D]" />
        <span>{busyAction === "render_page" ? "Rendering..." : "Render Page"}</span>
      </button>

      {onRenderMissing && missingSlotCount > 0 && (
        <button
          type="button"
          data-testid="toolbar-render-missing-btn"
          disabled={Boolean(busyAction)}
          onClick={onRenderMissing}
          className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/50 text-[11px] font-medium text-amber-200 flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5 text-amber-300" />
          <span>Render Missing ({missingSlotCount})</span>
        </button>
      )}

      {onChangeImageEngine && imageEngines && imageEngines.length > 0 && (
        <select
          data-testid="toolbar-image-engine-select"
          aria-label="Render Image Engine"
          disabled={Boolean(busyAction)}
          value={activeImageEngineId || "blueprint-local"}
          onChange={(e) => onChangeImageEngine(e.target.value)}
          className="min-h-[34px] max-w-[145px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] shrink-0 cursor-pointer disabled:opacity-50"
        >
          {imageEngines.map((eng) => (
            <option key={eng.id} value={eng.id}>
              {eng.name}
            </option>
          ))}
        </select>
      )}

      {showModelControl &&
        (onChangeImageModel && selectableModels.length > 0 ? (
          <select
            data-testid="toolbar-image-model-select"
            aria-label="Render Image Model"
            disabled={Boolean(busyAction)}
            value={effectiveActiveImageModel}
            onChange={(e) => onChangeImageModel(e.target.value)}
            title="Active checkpoint model for the selected image engine"
            className="min-h-[34px] max-w-[170px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC] shrink-0 cursor-pointer disabled:opacity-50"
          >
            <option value="">Engine Auto Model</option>
            {effectiveActiveImageModel &&
              !selectableModels.some((m) => m.file === effectiveActiveImageModel) && (
                <option value={effectiveActiveImageModel}>
                  {shortModelLabel(effectiveActiveImageModel)}
                </option>
              )}
            {selectableModels.map((m) => (
              <option key={m.file} value={m.file}>
                {m.name || shortModelLabel(m.file)}
              </option>
            ))}
          </select>
        ) : effectiveActiveImageModel ? (
          <span
            data-testid="toolbar-active-model-badge"
            title={`Active render model: ${effectiveActiveImageModel}`}
            className="min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#8C93A3] flex items-center shrink-0 max-w-[170px] truncate"
          >
            {shortModelLabel(effectiveActiveImageModel)}
          </span>
        ) : null)}

      {onOpenQuickDrawer && (
        <button
          type="button"
          data-testid="toolbar-quick-drawer-btn"
          onClick={onOpenQuickDrawer}
          title="Regenerate Panel or Swap References"
          className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/45 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer"
        >
          <Dices className="w-3.5 h-3.5 text-[#E5484D]" />
          <span>Reroll / Refs</span>
        </button>
      )}

      {onOpenCastBible && (
        <button
          type="button"
          data-testid="toolbar-cast-bible-btn"
          onClick={onOpenCastBible}
          title={
            missingCastSheetCount > 0
              ? `${missingCastSheetCount} character(s) still need reference sheets`
              : "Open Character Cast"
          }
          className={`min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer ${
            missingCastSheetCount > 0 ? "border-amber-400/50" : "border-white/[0.08]"
          }`}
        >
          <Users className="w-3.5 h-3.5 text-[#E5484D]" />
          <span>Cast ({castCount ?? 0})</span>
          {missingCastSheetCount > 0 && (
            <span
              data-testid="toolbar-cast-missing-badge"
              className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[9px] font-mono"
            >
              {missingCastSheetCount} no sheet
            </span>
          )}
        </button>
      )}

      {onAuditPage && (
        <button
          type="button"
          data-testid="toolbar-audit-page-btn"
          disabled={Boolean(busyAction)}
          onClick={onAuditPage}
          title="Check All Panels on This Page"
          className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-emerald-500/35 text-[11px] font-medium text-emerald-300 flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
        >
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
          <span>{busyAction === "audit_page" ? "Auditing..." : "Audit Page"}</span>
        </button>
      )}

      {onOpenChapterStudio && (
        <button
          type="button"
          data-testid="toolbar-chapters-btn"
          onClick={onOpenChapterStudio}
          className={`min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer ${
            chapterJob?.status === "running"
              ? "border-emerald-500/60"
              : chapterJob?.status === "paused_approval"
                ? "border-amber-400/70"
                : "border-white/[0.08]"
          }`}
        >
          <Clapperboard className="w-3.5 h-3.5 text-[#E5484D]" />
          <span>Chapters</span>
          {chapterJob &&
            (chapterJob.status === "running" ||
              chapterJob.status === "paused" ||
              chapterJob.status === "paused_approval") && (
              <span
                data-testid="toolbar-chapter-status-badge"
                className={`px-1.5 py-0.5 rounded text-[9px] font-mono ${
                  chapterJob.status === "running"
                    ? "bg-emerald-500/20 text-emerald-200"
                    : chapterJob.status === "paused_approval"
                      ? "bg-amber-500/25 text-amber-200"
                      : "bg-slate-500/25 text-slate-200"
                }`}
              >
                {chapterJob.status === "paused_approval"
                  ? "APPROVAL"
                  : `${chapterJob.completed_steps}/${Math.max(1, chapterJob.total_steps)}`}
              </span>
            )}
        </button>
      )}

      {isCover && (
        <button
          type="button"
          data-testid="toolbar-cover-meta-btn"
          onClick={onOpenCoverMeta}
          className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer"
        >
          <BookOpen className="w-3.5 h-3.5 text-[#E5484D]" />
          <span>Cover Meta</span>
        </button>
      )}

      <details
        ref={moreRef}
        data-testid="toolbar-more-menu"
        className="relative shrink-0"
        onToggle={(e) => {
          const el = e.currentTarget;
          if (el.open && summaryRef.current && typeof window !== "undefined") {
            const rect = summaryRef.current.getBoundingClientRect();
            setAlignRight(rect.left + 230 > window.innerWidth);
          }
        }}
      >
        <summary
          ref={summaryRef}
          data-testid="toolbar-more-toggle"
          title="Export, view toggles, and preview options"
          className="min-h-[34px] min-w-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer select-none list-none [&::-webkit-details-marker]:hidden"
        >
          <MoreHorizontal className="w-3.5 h-3.5 text-[#8C93A3]" />
          <span>More</span>
          {moreHasActiveOrBusy && (
            <span
              aria-hidden="true"
              className="w-1.5 h-1.5 rounded-full bg-[#00CEC9] shrink-0"
            />
          )}
          <ChevronDown className="w-3 h-3 text-[#8C93A3]" />
        </summary>

        <div
          className={`absolute top-full mt-1.5 ${
            alignRight ? "right-0" : "left-0"
          } w-56 p-2 rounded-xl bg-[#12141A] border border-white/[0.12] shadow-2xl z-30 space-y-2`}
        >
          <div className="space-y-1">
            <div className="px-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
              Export
            </div>
            <div className="flex flex-col gap-1">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  data-testid="toolbar-export-pdf-btn"
                  disabled={Boolean(busyAction)}
                  onClick={() => {
                    closeMoreMenu();
                    onExportPdf();
                  }}
                  className="flex-1 min-h-[32px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <FileDown className="w-3.5 h-3.5 text-[#8C93A3]" />
                  <span>{busyAction === "pdf" ? "Exporting..." : "Print PDF"}</span>
                </button>
                {pdfPath && (
                  <a
                    href={pdfUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={closeMoreMenu}
                    className="min-h-[32px] px-2 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/40 text-[10px] font-medium text-[#E5484D] flex items-center shrink-0"
                  >
                    Open PDF
                  </a>
                )}
              </div>

              {onExportCbz && (
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="toolbar-export-cbz-btn"
                    disabled={Boolean(busyAction)}
                    onClick={() => {
                      closeMoreMenu();
                      onExportCbz();
                    }}
                    title="Export CBZ Comic Archive"
                    className="flex-1 min-h-[32px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <FileArchive className="w-3.5 h-3.5 text-[#00CEC9]" />
                    <span>{busyAction === "cbz" ? "Packing CBZ..." : "CBZ"}</span>
                  </button>
                  {cbzPath && cbzUrl && (
                    <a
                      href={cbzUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      data-testid="toolbar-open-cbz-link"
                      onClick={closeMoreMenu}
                      className="min-h-[32px] px-2 rounded-lg bg-[#00CEC9]/15 border border-[#00CEC9]/40 text-[10px] font-medium text-[#00CEC9] flex items-center shrink-0"
                    >
                      Open CBZ
                    </a>
                  )}
                </div>
              )}

              {onExportWebtoon && (
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    data-testid="toolbar-export-webtoon-btn"
                    disabled={Boolean(busyAction)}
                    onClick={() => {
                      closeMoreMenu();
                      onExportWebtoon();
                    }}
                    title="Export Webtoon / Tapas vertical-scroll 800px sliced strip bundle"
                    className="flex-1 min-h-[32px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <ScrollText className="w-3.5 h-3.5 text-emerald-400" />
                    <span>{busyAction === "webtoon" ? "Slicing..." : "Webtoon"}</span>
                  </button>
                  {webtoonZipPath && webtoonZipUrl && (
                    <a
                      href={webtoonZipUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      data-testid="toolbar-open-webtoon-link"
                      onClick={closeMoreMenu}
                      className="min-h-[32px] px-2 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-[10px] font-medium text-emerald-300 flex items-center shrink-0"
                    >
                      Webtoon ZIP
                    </a>
                  )}
                </div>
              )}

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  data-testid="toolbar-continuity-btn"
                  disabled={Boolean(busyAction)}
                  onClick={() => {
                    closeMoreMenu();
                    onExportContinuity();
                  }}
                  className="flex-1 min-h-[32px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <Grid className="w-3.5 h-3.5 text-[#8C93A3]" />
                  <span>{busyAction === "continuity" ? "Building..." : "Continuity"}</span>
                </button>
                {continuityPath && (
                  <a
                    href={continuityUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={closeMoreMenu}
                    className="min-h-[32px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[10px] font-medium text-[#E6E8EC] flex items-center shrink-0"
                  >
                    Sheet
                  </a>
                )}
              </div>
            </div>
          </div>

          <div className="pt-2 border-t border-white/[0.06] space-y-1">
            <div className="px-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
              View &amp; Preview
            </div>
            <div className="flex flex-col gap-1">
              <button
                type="button"
                data-testid="toolbar-blueprint-page-btn"
                disabled={Boolean(busyAction)}
                onClick={() => {
                  closeMoreMenu();
                  onBlueprintPage();
                }}
                className="w-full min-h-[32px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Sparkles className="w-3.5 h-3.5 text-[#8C93A3]" />
                <span>{busyAction === "blueprint" ? "Drafting..." : "Layout Preview"}</span>
              </button>

              {onToggleRawArt && (
                <button
                  type="button"
                  data-testid="toolbar-raw-art-toggle"
                  aria-pressed={Boolean(showRawArt)}
                  onClick={() => {
                    closeMoreMenu();
                    onToggleRawArt();
                  }}
                  title="Show clean panel artwork without dialogue, captions, or borders"
                  className={`w-full min-h-[32px] px-2 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 cursor-pointer ${
                    showRawArt
                      ? "bg-[#E5484D]/20 border-[#E5484D]/55 text-[#E6E8EC]"
                      : "bg-[#181B22] hover:bg-[#1F232C] border-white/[0.08] text-[#8C93A3]"
                  }`}
                >
                  <Layers className="w-3.5 h-3.5 text-[#E5484D]" />
                  <span>{showRawArt ? "Lettered" : "Raw Art"}</span>
                </button>
              )}

              {onToggleBadges && (
                <button
                  type="button"
                  data-testid="toolbar-toggle-badges-btn"
                  aria-pressed={Boolean(showBadges)}
                  onClick={() => {
                    closeMoreMenu();
                    onToggleBadges();
                  }}
                  title="Toggle panel and quality badges on canvas"
                  className={`w-full min-h-[32px] px-2 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 cursor-pointer ${
                    showBadges
                      ? "bg-[#1F232C] border-white/[0.2] text-[#E6E8EC]"
                      : "bg-[#181B22] hover:bg-[#1F232C] border-white/[0.08] text-[#8C93A3]"
                  }`}
                >
                  {showBadges ? (
                    <Eye className="w-3.5 h-3.5 text-emerald-300" />
                  ) : (
                    <EyeOff className="w-3.5 h-3.5 text-[#8C93A3]" />
                  )}
                  <span>Badges</span>
                </button>
              )}

              {onPlayComic && (
                <button
                  type="button"
                  data-testid="toolbar-play-comic-btn"
                  onClick={() => {
                    closeMoreMenu();
                    onPlayComic();
                  }}
                  className="w-full min-h-[32px] px-2 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/50 text-[11px] font-semibold text-[#00CEC9] flex items-center gap-1.5 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Play Comic</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </details>
    </div>
  );
}

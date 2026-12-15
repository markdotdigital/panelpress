import {
  BookOpen,
  Clapperboard,
  Dices,
  Eye,
  EyeOff,
  FileArchive,
  FileDown,
  Grid,
  Layers,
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
  return (
    <div className="w-full px-2 py-1 border-b border-white/[0.06] bg-[#0B0C0F]/95 flex items-center gap-1.5 overflow-x-auto no-scrollbar shrink-0">
      <button
        type="button"
        data-testid="toolbar-composite-btn"
        disabled={Boolean(busyAction)}
        onClick={onComposite}
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Layers className="w-3.5 h-3.5 text-[#8C93A3]" />
        <span>{busyAction === "composite" ? "Compositing..." : "Composite"}</span>
      </button>

      <button
        type="button"
        data-testid="toolbar-blueprint-page-btn"
        disabled={Boolean(busyAction)}
        onClick={onBlueprintPage}
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Sparkles className="w-3.5 h-3.5 text-[#8C93A3]" />
        <span>{busyAction === "blueprint" ? "Blueprinting..." : "Blueprint Page"}</span>
      </button>

      <button
        type="button"
        data-testid="toolbar-render-page-btn"
        disabled={Boolean(busyAction)}
        onClick={onRenderPage}
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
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
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/50 text-[11px] font-medium text-amber-200 flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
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
          className="min-h-[40px] max-w-[155px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] shrink-0 cursor-pointer disabled:opacity-50"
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
            className="min-h-[40px] max-w-[185px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC] shrink-0 cursor-pointer disabled:opacity-50"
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
            className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#8C93A3] flex items-center shrink-0 max-w-[180px] truncate"
          >
            {shortModelLabel(effectiveActiveImageModel)}
          </span>
        ) : null)}

      {onOpenQuickDrawer && (
        <button
          type="button"
          data-testid="toolbar-quick-drawer-btn"
          onClick={onOpenQuickDrawer}
          title="Open One-Click Panel Reroll & Reference-Swap Drawer"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/45 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer"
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
              ? `${missingCastSheetCount} cast member(s) still need rendered character sheets`
              : "Open Cast Bible"
          }
          className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer ${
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
          title="Run VLM Vision Critic QA audit across all rendered slots on this page"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-emerald-500/35 text-[11px] font-medium text-emerald-300 flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
        >
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
          <span>{busyAction === "audit_page" ? "Auditing..." : "Audit Page"}</span>
        </button>
      )}

      <button
        type="button"
        data-testid="toolbar-export-pdf-btn"
        disabled={Boolean(busyAction)}
        onClick={onExportPdf}
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <FileDown className="w-3.5 h-3.5 text-[#8C93A3]" />
        <span>{busyAction === "pdf" ? "Exporting..." : "300 DPI PDF"}</span>
      </button>

      {pdfPath && (
        <a
          href={pdfUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/40 text-[11px] font-medium text-[#E5484D] flex items-center shrink-0"
        >
          Open PDF
        </a>
      )}

      {onExportCbz && (
        <button
          type="button"
          data-testid="toolbar-export-cbz-btn"
          disabled={Boolean(busyAction)}
          onClick={onExportCbz}
          title="Export CBZ archive with ComicInfo.xml for Komga, Kavita, and iPad readers"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
        >
          <FileArchive className="w-3.5 h-3.5 text-[#00CEC9]" />
          <span>{busyAction === "cbz" ? "Packing CBZ..." : "CBZ"}</span>
        </button>
      )}

      {cbzPath && cbzUrl && (
        <a
          href={cbzUrl}
          target="_blank"
          rel="noopener noreferrer"
          data-testid="toolbar-open-cbz-link"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#00CEC9]/15 border border-[#00CEC9]/40 text-[11px] font-medium text-[#00CEC9] flex items-center shrink-0"
        >
          Open CBZ
        </a>
      )}

      {onExportWebtoon && (
        <button
          type="button"
          data-testid="toolbar-export-webtoon-btn"
          disabled={Boolean(busyAction)}
          onClick={onExportWebtoon}
          title="Export Webtoon / Tapas vertical-scroll 800px sliced strip bundle"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
        >
          <ScrollText className="w-3.5 h-3.5 text-emerald-400" />
          <span>{busyAction === "webtoon" ? "Slicing..." : "Webtoon"}</span>
        </button>
      )}

      {webtoonZipPath && webtoonZipUrl && (
        <a
          href={webtoonZipUrl}
          target="_blank"
          rel="noopener noreferrer"
          data-testid="toolbar-open-webtoon-link"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-[11px] font-medium text-emerald-300 flex items-center shrink-0"
        >
          Webtoon ZIP
        </a>
      )}

      {onPlayComic && (
        <button
          type="button"
          data-testid="toolbar-play-comic-btn"
          onClick={onPlayComic}
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/50 text-[11px] font-semibold text-[#00CEC9] flex items-center gap-1.5 shrink-0 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>Play Comic</span>
        </button>
      )}

      {onOpenChapterStudio && (
        <button
          type="button"
          data-testid="toolbar-chapters-btn"
          onClick={onOpenChapterStudio}
          className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer ${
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

      <button
        type="button"
        data-testid="toolbar-continuity-btn"
        disabled={Boolean(busyAction)}
        onClick={onExportContinuity}
        className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer disabled:opacity-50"
      >
        <Grid className="w-3.5 h-3.5 text-[#8C93A3]" />
        <span>{busyAction === "continuity" ? "Building..." : "Continuity"}</span>
      </button>

      {continuityPath && (
        <a
          href={continuityUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center shrink-0"
        >
          Sheet
        </a>
      )}

      {isCover && (
        <button
          type="button"
          data-testid="toolbar-cover-meta-btn"
          onClick={onOpenCoverMeta}
          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1.5 shrink-0 cursor-pointer"
        >
          <BookOpen className="w-3.5 h-3.5 text-[#E5484D]" />
          <span>Cover Meta</span>
        </button>
      )}

      {onToggleRawArt && (
        <button
          type="button"
          data-testid="toolbar-raw-art-toggle"
          aria-pressed={Boolean(showRawArt)}
          onClick={onToggleRawArt}
          title="Show clean per-panel artwork without baked balloons, captions, or borders"
          className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 shrink-0 cursor-pointer ${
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
          onClick={onToggleBadges}
          title="Toggle persistent slot and QA badges on canvas"
          className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 shrink-0 cursor-pointer ${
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
    </div>
  );
}

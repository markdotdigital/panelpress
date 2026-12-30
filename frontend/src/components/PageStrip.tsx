import { useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Copy,
  LayoutTemplate,
  MoreHorizontal,
  Music,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import type { KomaTemplateId, KomaTemplateMeta, Page } from "../types/api";
import { projectFileUrl } from "../api/client";
import { TemplateMiniPreview } from "./TemplateMiniPreview";

const PAGE_MUSIC_THEME_OPTIONS: Array<{ id: string; label: string }> = [
  { id: "", label: "Auto (Dynamic Page Arc)" },
  { id: "noir_detective", label: "Noir Detective" },
  { id: "art_deco_jazz", label: "Art Deco Jazz Lounge" },
  { id: "shonen_heroic", label: "Shonen Heroic Drive" },
  { id: "cyber_synthwave", label: "Cyber Synthwave" },
  { id: "edo_shamisen", label: "Edo Shamisen & Flute" },
  { id: "whimsical_storybook", label: "Whimsical Storybook Waltz" },
  { id: "gothic_cathedral", label: "Gothic Cathedral Chorale" },
  { id: "chiptune_16bit", label: "16-Bit RPG Adventure" },
  { id: "quiet_melancholy", label: "Quiet Felt Piano" },
  { id: "tense_thriller", label: "Tense Thriller Ostinato" },
];

interface PageStripProps {
  slug: string;
  pages: Page[];
  activePageNumber: number;
  renderingPages?: number[];
  templates: Record<KomaTemplateId, KomaTemplateMeta>;
  cacheBust: number;
  onSelectPage: (pageNumber: number) => void;
  onAddPage: () => Promise<void>;
  onClonePage: (pageNumber: number) => Promise<void>;
  onDeletePage: (pageNumber: number) => Promise<void>;
  onMovePage: (pageNumber: number, moveTo: number) => Promise<void>;
  onSwitchTemplate: (pageNumber: number, templateId: KomaTemplateId) => Promise<void>;
  onToggleDynamicGutter?: (pageNumber: number, enabled: boolean) => Promise<void>;
  onChangeMusicTheme?: (pageNumber: number, musicTheme: string | null) => Promise<void>;
}

export function PageStrip({
  slug,
  pages,
  activePageNumber,
  renderingPages = [],
  templates,
  cacheBust,
  onSelectPage,
  onAddPage,
  onClonePage,
  onDeletePage,
  onMovePage,
  onSwitchTemplate,
  onToggleDynamicGutter,
  onChangeMusicTheme,
}: PageStripProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [tplFilter, setTplFilter] = useState<"all" | "1_3" | "4_5" | "6_plus" | "covers">("all");

  const activePage = pages.find((p) => p.page_number === activePageNumber) ?? pages[0];
  const canDelete = pages.length > 1;

  const runAction = async (fn: () => Promise<void>) => {
    setBusy(true);
    try {
      await fn();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="relative shrink-0 z-20">
      <div
        data-testid="page-strip"
        className="h-[56px] w-full bg-[#12141A] border-b border-white/[0.08] px-2 sm:px-3 flex items-center gap-1.5"
      >
        {/* Scrollable page chips */}
        <div className="flex-1 min-w-0 flex items-center gap-1.5 overflow-x-auto no-scrollbar py-1">
          {pages.map((p) => {
            const isActive = p.page_number === activePageNumber;
            const isRenderingPage = renderingPages.includes(p.page_number);
            const tpl = templates[p.template_id];
            const hideCoverInset = Boolean(tpl?.is_cover && p.cover_meta?.hide_inset);
            const insetSlots = new Set(tpl?.inset_slots ?? []);
            const slotList = Object.values(p.slots).filter(
              (s) => !(hideCoverInset && insetSlots.has(s.slot_id))
            );
            const renderedCount = slotList.filter((s) => Boolean(s.active_render_id)).length;
            const thumbUrl = p.composite_path
              ? projectFileUrl(slug, p.composite_path, cacheBust)
              : "";

            return (
              <button
                key={p.page_number}
                type="button"
                data-testid={`page-chip-${p.page_number}`}
                onClick={() => onSelectPage(p.page_number)}
                className={`relative min-h-[40px] min-w-[44px] h-[42px] px-2 rounded-lg border flex items-center gap-1.5 shrink-0 transition-colors cursor-pointer ${
                  isActive
                    ? "bg-[#181B22] border-[#E5484D] ring-1 ring-[#E5484D]/70 text-[#E6E8EC]"
                    : "bg-[#181B22]/60 border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                }`}
              >
                {isRenderingPage && (
                  <span
                    data-testid={`page-rendering-dot-${p.page_number}`}
                    title={`Rendering Page ${p.page_number}`}
                    className="absolute -top-1 -right-1 flex h-2.5 w-2.5"
                  >
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#E5484D] opacity-75" />
                    <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-[#E5484D]" />
                  </span>
                )}
                {thumbUrl ? (
                  <img
                    src={thumbUrl}
                    alt={`Page ${p.page_number}`}
                    className="w-5 h-7 object-cover rounded-[3px] border border-white/10 shrink-0"
                  />
                ) : (
                  <span className="w-5 h-7 rounded-[3px] bg-[#0B0C0F] border border-white/10 flex items-center justify-center text-[9px] font-mono text-[#8C93A3] shrink-0">
                    {renderedCount}/{slotList.length}
                  </span>
                )}
                <div className="flex flex-col items-start leading-none">
                  <span className="text-[11px] font-semibold">
                    {tpl?.is_cover
                      ? tpl.cover_role === "front"
                        ? "FC"
                        : "BC"
                      : `P${p.page_number}`}
                  </span>
                  {tpl?.is_cover && (
                    <span className="text-[8px] uppercase tracking-wider text-[#E5484D]">
                      Cover
                    </span>
                  )}
                </div>
              </button>
            );
          })}
        </div>

        {/* Fixed quick controls: + Page & Page Options */}
        <div className="flex items-center gap-1 shrink-0 pl-1 border-l border-white/[0.08]">
          <button
            type="button"
            disabled={busy}
            data-testid="add-page-btn"
            aria-label="Add page"
            onClick={() => runAction(onAddPage)}
            className="min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center gap-1 text-xs font-medium cursor-pointer disabled:opacity-50"
          >
            <Plus className="w-4 h-4" />
            <span className="hidden sm:inline">Page</span>
          </button>

          <button
            type="button"
            data-testid="page-options-btn"
            aria-label="Page template and order options"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((v) => !v)}
            className={`min-h-[40px] min-w-[40px] px-2 rounded-lg border flex items-center justify-center gap-1 text-xs font-medium cursor-pointer ${
              menuOpen
                ? "bg-[#181B22] border-[#E5484D] text-[#E6E8EC]"
                : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
            }`}
          >
            <LayoutTemplate className="w-4 h-4" />
            <MoreHorizontal className="w-3.5 h-3.5 hidden sm:inline" />
          </button>
        </div>
      </div>

      {/* Page Actions & Template Switcher Popover */}
      {menuOpen && activePage && (
        <div
          data-testid="page-options-popover"
          className="absolute right-2 top-[60px] w-[min(440px,calc(100vw-16px))] max-h-[75dvh] overflow-y-auto bg-[#12141A] border border-white/[0.12] rounded-xl shadow-2xl p-3 space-y-3 z-40"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-[#E6E8EC]">
              Page {activePage.page_number} Controls
            </span>
            <button
              type="button"
              onClick={() => setMenuOpen(false)}
              aria-label="Close page controls"
              className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-4 gap-1.5">
            <button
              type="button"
              disabled={busy || activePage.page_number <= 1}
              data-testid="move-page-left-btn"
              onClick={() =>
                runAction(() => onMovePage(activePage.page_number, activePage.page_number - 1))
              }
              className="min-h-[40px] rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer"
              title="Move page left"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={busy || activePage.page_number >= pages.length}
              data-testid="move-page-right-btn"
              onClick={() =>
                runAction(() => onMovePage(activePage.page_number, activePage.page_number + 1))
              }
              className="min-h-[40px] rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer"
              title="Move page right"
            >
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={busy}
              data-testid="clone-page-btn"
              onClick={() => runAction(() => onClonePage(activePage.page_number))}
              className="min-h-[40px] rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer"
              title="Clone page"
            >
              <Copy className="w-3.5 h-3.5" />
              <span>Clone</span>
            </button>
            <button
              type="button"
              disabled={busy || !canDelete}
              data-testid="delete-page-btn"
              onClick={() => runAction(() => onDeletePage(activePage.page_number))}
              className="min-h-[40px] rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E5484D] flex items-center justify-center gap-1 disabled:opacity-35 cursor-pointer"
              title={canDelete ? "Delete page" : "Cannot delete last remaining page"}
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>

          <div>
            <label className="min-h-[38px] mb-2.5 px-2.5 py-1.5 rounded-lg bg-[#181B22] border border-white/[0.08] flex items-center justify-between gap-2 text-xs text-[#E6E8EC] cursor-pointer">
              <div className="min-w-0">
                <div className="font-medium">Dynamic Gutter Crossing</div>
                <div className="text-[10px] text-[#8C93A3]">
                  Allow balloons &amp; SFX marked Cross Gutter to bridge panel borders
                </div>
              </div>
              <input
                type="checkbox"
                data-testid="page-dynamic-gutter-toggle"
                disabled={busy || !onToggleDynamicGutter}
                checked={Boolean(activePage.dynamic_gutter_crossing)}
                onChange={(e) => {
                  if (!onToggleDynamicGutter) return;
                  const nextVal = e.target.checked;
                  void runAction(() => onToggleDynamicGutter(activePage.page_number, nextVal));
                }}
                className="w-4 h-4 accent-[#00CEC9] cursor-pointer shrink-0"
              />
            </label>

            {onChangeMusicTheme && (
              <div className="mb-2.5">
                <label
                  htmlFor="page-music-theme-select"
                  className="flex items-center gap-1.5 text-[11px] font-medium text-[#8C93A3] mb-1"
                >
                  <Music className="w-3 h-3 text-[#00CEC9]" />
                  <span>Page Musical Score Motif</span>
                </label>
                <select
                  id="page-music-theme-select"
                  data-testid="page-music-theme-select"
                  value={activePage.music_theme ?? ""}
                  disabled={busy}
                  onChange={(e) => {
                    const raw = e.target.value;
                    void runAction(() =>
                      onChangeMusicTheme(activePage.page_number, raw ? raw : null)
                    );
                  }}
                  className="w-full min-h-[36px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#00CEC9]"
                >
                  {PAGE_MUSIC_THEME_OPTIONS.map((opt) => (
                    <option key={opt.id || "auto"} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <label className="block text-[11px] font-medium text-[#8C93A3] mb-1.5">
              Page Panel Layout (keeps existing art)
            </label>
            <select
              data-testid="template-switcher-select"
              value={activePage.template_id}
              disabled={busy}
              onChange={(e) =>
                runAction(() =>
                  onSwitchTemplate(activePage.page_number, e.target.value as KomaTemplateId)
                )
              }
              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
            >
              {Object.entries(templates).map(([id, meta]) => (
                <option key={id} value={id}>
                  {id} ({meta.slot_count} panels{meta.is_cover ? ", cover" : ""})
                </option>
              ))}
            </select>
            {templates[activePage.template_id] && (
              <p className="mt-1.5 text-[11px] text-[#8C93A3] leading-snug">
                {templates[activePage.template_id].description}
              </p>
            )}

            <div className="mt-3 space-y-2">
              <div className="flex flex-wrap items-center gap-1" role="tablist" aria-label="Filter panel templates">
                {(
                  [
                    ["all", "All"],
                    ["1_3", "1–3"],
                    ["4_5", "4–5"],
                    ["6_plus", "6+"],
                    ["covers", "Covers"],
                  ] as const
                ).map(([fid, label]) => (
                  <button
                    key={fid}
                    type="button"
                    role="tab"
                    aria-selected={tplFilter === fid}
                    data-testid={`template-filter-${fid}`}
                    onClick={() => setTplFilter(fid)}
                    className={`min-h-[26px] px-2 rounded-full text-[10px] font-medium border cursor-pointer ${
                      tplFilter === fid
                        ? "bg-[#E5484D]/20 border-[#E5484D] text-[#E6E8EC]"
                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div
                data-testid="template-visual-grid"
                className="grid grid-cols-3 sm:grid-cols-4 gap-1.5 max-h-[240px] overflow-y-auto pr-0.5"
              >
                {Object.entries(templates)
                  .filter(([, meta]) => {
                    if (tplFilter === "all") return true;
                    if (tplFilter === "covers") return meta.is_cover;
                    if (meta.is_cover) return false;
                    if (tplFilter === "1_3") return meta.slot_count <= 3;
                    if (tplFilter === "4_5") return meta.slot_count >= 4 && meta.slot_count <= 5;
                    return meta.slot_count >= 6;
                  })
                  .map(([id, meta]) => {
                    const isCurrent = id === activePage.template_id;
                    return (
                      <button
                        key={id}
                        type="button"
                        disabled={busy}
                        data-testid={`template-card-${id}`}
                        aria-pressed={isCurrent}
                        onClick={() =>
                          runAction(() =>
                            onSwitchTemplate(activePage.page_number, id as KomaTemplateId)
                          )
                        }
                        title={meta.description}
                        className={`p-1.5 rounded-lg border flex flex-col items-center gap-1 transition-colors cursor-pointer disabled:opacity-50 ${
                          isCurrent
                            ? "bg-[#1F232C] border-[#E5484D] text-[#E6E8EC]"
                            : "bg-[#181B22]/70 border-white/[0.08] text-[#8C93A3] hover:border-white/25 hover:text-[#E6E8EC]"
                        }`}
                      >
                        <TemplateMiniPreview
                          meta={meta}
                          templateId={id}
                          active={isCurrent}
                          className="w-10 h-[56px]"
                        />
                        <span className="text-[9px] leading-tight text-center line-clamp-2 w-full">
                          {id.replace(/_/g, " ")}
                        </span>
                      </button>
                    );
                  })}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

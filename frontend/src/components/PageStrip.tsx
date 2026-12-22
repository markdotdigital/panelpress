import { useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Copy,
  LayoutTemplate,
  MoreHorizontal,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import type { KomaTemplateId, KomaTemplateMeta, Page } from "../types/api";
import { projectFileUrl } from "../api/client";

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
}: PageStripProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [busy, setBusy] = useState(false);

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
            const slotList = Object.values(p.slots);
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
          className="absolute right-2 top-[60px] w-[min(340px,calc(100vw-16px))] bg-[#12141A] border border-white/[0.12] rounded-xl shadow-2xl p-3 space-y-3 z-40"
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
          </div>
        </div>
      )}
    </div>
  );
}

import { useMemo, useState } from "react";
import { Check } from "lucide-react";
import type { StylePresetInfo } from "../types/api";

export type StyleGalleryCategory =
  | "all"
  | "color"
  | "bw_manga"
  | "print_retro"
  | "painterly";

const CATEGORY_TABS: Array<{ id: StyleGalleryCategory; label: string }> = [
  { id: "all", label: "All" },
  { id: "color", label: "Color" },
  { id: "bw_manga", label: "B&W / Manga" },
  { id: "print_retro", label: "Print & Retro" },
  { id: "painterly", label: "Painterly" },
];

const PRINT_RETRO_IDS = new Set([
  "vice_sunset_gta",
  "ligne_claire_euro",
  "risograph_zine",
  "vintage_pulp_halftone",
  "retro_ova_anime",
  "cyberpunk_2d_comic",
  "indie_widescreen_scifi",
  "pixel_art_16bit",
  "blueprint_cyber_manual",
  "woodcut_linocut_noir",
  "art_deco_gilded_noir",
  "vaporwave_dreamscape",
]);

const PAINTERLY_IDS = new Set([
  "whimsical_fantasy",
  "slice_of_life_indie",
  "watercolor_fable",
  "ukiyoe_woodblock",
  "gouache_impasto_epic",
  "sumie_brush_scroll",
  "horror_occult",
  "art_nouveau_mucha",
  "papercut_diorama",
  "stained_glass_gothic",
  "claymation_stopmotion",
  "chiaroscuro_charcoal_sketch",
  "botanical_illuminated_codex",
]);

function matchesCategory(preset: StylePresetInfo, cat: StyleGalleryCategory): boolean {
  if (cat === "all") return true;
  if (cat === "bw_manga") {
    return preset.render_mode === "bw_manga" || preset.reading_direction === "rtl";
  }
  if (cat === "color") {
    return preset.render_mode === "color";
  }
  if (cat === "print_retro") {
    return PRINT_RETRO_IDS.has(preset.id);
  }
  return PAINTERLY_IDS.has(preset.id);
}

interface StylePresetGalleryProps {
  presets: StylePresetInfo[];
  selectedId: string;
  onSelect: (presetId: string) => void;
  compact?: boolean;
}

export function StylePresetGallery({
  presets,
  selectedId,
  onSelect,
  compact = false,
}: StylePresetGalleryProps) {
  const [category, setCategory] = useState<StyleGalleryCategory>("all");

  const filtered = useMemo(
    () => presets.filter((p) => matchesCategory(p, category)),
    [presets, category]
  );

  return (
    <div data-testid="style-preset-gallery" className="space-y-2.5">
      <div
        role="tablist"
        aria-label="Filter comic style presets"
        className="flex flex-wrap items-center gap-1.5"
      >
        {CATEGORY_TABS.map((tab) => {
          const active = category === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={`style-filter-${tab.id}`}
              onClick={() => setCategory(tab.id)}
              className={`min-h-[30px] px-2.5 rounded-full text-[11px] font-medium border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D] ${
                active
                  ? "bg-[#E5484D]/20 border-[#E5484D] text-[#E6E8EC]"
                  : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      <div
        className={`grid gap-2 ${
          compact ? "grid-cols-1 sm:grid-cols-2" : "grid-cols-1 sm:grid-cols-2"
        } max-h-[260px] overflow-y-auto pr-1`}
      >
        {filtered.map((preset) => {
          const isSelected = preset.id === selectedId;
          const paperTint = preset.paper_tint_hint ?? preset.page_chrome.gutter_color ?? "#F4F5F8";
          return (
            <button
              key={preset.id}
              type="button"
              data-testid={`style-card-${preset.id}`}
              aria-pressed={isSelected}
              onClick={() => onSelect(preset.id)}
              className={`group relative rounded-xl border p-2.5 text-left transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D] ${
                isSelected
                  ? "bg-[#1C2029] border-[#E5484D] ring-1 ring-[#E5484D]/60"
                  : "bg-[#181B22]/80 border-white/[0.08] hover:border-white/20 hover:bg-[#1C2029]"
              }`}
            >
              {/* Swatch bar */}
              <div
                aria-hidden="true"
                className="h-2.5 w-full rounded-full overflow-hidden flex border border-white/10 mb-2"
              >
                <span className="flex-1" style={{ backgroundColor: preset.page_chrome.header_bg_color }} />
                <span className="flex-1" style={{ backgroundColor: preset.page_chrome.header_accent_color }} />
                <span className="flex-1" style={{ backgroundColor: preset.page_chrome.border_color }} />
                <span className="flex-1" style={{ backgroundColor: paperTint }} />
              </div>

              <div className="flex items-start justify-between gap-2">
                <span className="text-xs font-semibold text-[#E6E8EC] leading-tight">
                  {preset.label}
                </span>
                {isSelected && (
                  <span className="shrink-0 w-4 h-4 rounded-full bg-[#E5484D] text-white flex items-center justify-center">
                    <Check className="w-2.5 h-2.5" aria-hidden="true" />
                  </span>
                )}
              </div>

              {!compact && (
                <p className="mt-1 text-[10px] text-[#8C93A3] line-clamp-2 leading-snug">
                  {preset.description}
                </p>
              )}

              <div className="mt-1.5 flex flex-wrap items-center gap-1">
                <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[9px] font-mono text-[#A6ADBC]">
                  {preset.page_chrome.border_style}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[9px] font-mono text-[#A6ADBC]">
                  {preset.render_mode === "bw_manga" ? "B&W" : "COLOR"}
                </span>
                {preset.reading_direction === "rtl" && (
                  <span className="px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-400/30 text-[9px] font-mono text-amber-200">
                    RTL
                  </span>
                )}
                {preset.page_chrome.print_finish && preset.page_chrome.print_finish !== "none" && (
                  <span className="px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-400/30 text-[9px] font-mono text-cyan-200">
                    {preset.page_chrome.print_finish.replace(/_/g, " ")}
                  </span>
                )}
                {preset.preferred_loras && preset.preferred_loras.length > 0 && (
                  <span className="px-1.5 py-0.5 rounded bg-purple-500/15 border border-purple-400/35 text-[9px] font-mono text-purple-200">
                    Auto-LoRA
                  </span>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

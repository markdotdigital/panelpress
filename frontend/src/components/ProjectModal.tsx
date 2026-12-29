import { useEffect, useRef, useState } from "react";
import { BookCopy, Check, FolderOpen, Plus, X } from "lucide-react";
import type {
  EngineEntry,
  FontCatalogEntry,
  KomaTemplateId,
  KomaTemplateMeta,
  PageChromeBorderStyle,
  PageChromeConfig,
  PrintFinishMode,
  ProjectState,
  ProjectSummary,
  ReadingDirection,
  RenderMode,
  StylePresetInfo,
} from "../types/api";
import {
  cloneNextChapter,
  listStylePresets,
  type CreateProjectInput,
  type PatchProjectInput,
} from "../api/client";
import { DEFAULT_BUNDLED_FONTS, cssFontFamilyFor } from "../utils/fonts";
import { StylePresetGallery } from "./StylePresetGallery";

interface ProjectModalProps {
  open: boolean;
  onClose: () => void;
  projects: ProjectSummary[];
  activeProject: ProjectState | null;
  templates: Record<KomaTemplateId, KomaTemplateMeta>;
  engines: EngineEntry[];
  fonts?: FontCatalogEntry[];
  onSelectProject: (slug: string) => void;
  onCreateProject: (input: CreateProjectInput) => Promise<void>;
  onPatchProject: (slug: string, patch: PatchProjectInput) => Promise<void>;
  onProjectCloned?: (cloned: ProjectState) => void;
}

const BORDER_STYLE_OPTIONS: Array<{ value: PageChromeBorderStyle; label: string }> = [
  { value: "clean_ink", label: "Clean Ink" },
  { value: "noir_heavy", label: "Noir Heavy" },
  { value: "neon_tech", label: "Neon Tech" },
  { value: "sleek_editorial", label: "Sleek Editorial" },
  { value: "rough_heavy", label: "Rough Heavy" },
  { value: "storybook_frame", label: "Storybook Frame" },
  { value: "rounded_thin", label: "Rounded Thin" },
  { value: "european_clean", label: "European Clean" },
  { value: "woodblock_double", label: "Woodblock Double" },
  { value: "riso_offset", label: "Riso Offset" },
  { value: "vintage_ink", label: "Vintage Ink" },
  { value: "gallery_matte", label: "Gallery Matte" },
  { value: "brush_raw", label: "Brush Raw" },
  { value: "nouveau_gilded", label: "Nouveau Gilded" },
  { value: "pixel_bevel", label: "Pixel Bevel" },
  { value: "shadowbox_cut", label: "Shadowbox Cut" },
  { value: "stained_glass_lead", label: "Stained Glass Lead" },
  { value: "cyanotype_grid", label: "Cyanotype Grid" },
  { value: "woodcut_carved", label: "Woodcut Carved" },
  { value: "clay_diorama", label: "Clay Diorama" },
  { value: "art_deco_gilded", label: "Art Deco Gilded" },
  { value: "charcoal_deckle", label: "Charcoal Deckle" },
  { value: "vaporwave_chrome", label: "Vaporwave Chrome" },
  { value: "codex_filigree", label: "Codex Filigree" },
];

const PRINT_FINISH_OPTIONS: Array<{ value: PrintFinishMode; label: string }> = [
  { value: "none", label: "None (Clean Digital)" },
  { value: "auto", label: "Auto (Match Style)" },
  { value: "risograph_overprint", label: "Risograph Overprint" },
  { value: "vintage_ben_day", label: "Vintage Ben-Day Dots" },
  { value: "retro_ova_halation", label: "Retro OVA Halation" },
  { value: "ukiyoe_washi", label: "Ukiyo-e Washi Grain" },
  { value: "sumie_ink_wash", label: "Sumi-e Ink Wash (B&W)" },
  { value: "gouache_canvas", label: "Gouache Canvas Tooth" },
  { value: "pixel_crisp", label: "16-Bit Pixel Crisp" },
  { value: "cathedral_glow", label: "Cathedral Stained Glow" },
  { value: "cyanotype_print", label: "Cyanotype Blueprint" },
  { value: "woodcut_relief", label: "Woodcut Relief Print" },
  { value: "miniature_tiltshift", label: "Miniature Tilt-Shift" },
  { value: "gold_foil_emboss", label: "Gold Foil Emboss" },
  { value: "charcoal_vellum", label: "Charcoal Laid Vellum" },
  { value: "vhs_chromatic_bloom", label: "VHS Chromatic Bloom" },
  { value: "gilded_parchment", label: "Gilded Parchment" },
  { value: "bw_screentone", label: "B&W Manga Screentone" },
];

export const DEFAULT_PAGE_CHROME: PageChromeConfig = {
  header_accent_color: "#E5484D",
  header_bg_color: "#10131A",
  border_color: "#10131A",
  gutter_color: "#F4F5F8",
  border_width: 4,
  border_style: "clean_ink",
  print_finish: "none",
};

export const DEFAULT_STYLE_PRESETS: StylePresetInfo[] = [
  {
    "id": "color_shonen",
    "label": "Color Shonen Action",
    "description": "High-energy bold comic dialogue, punchy display headers, and crisp ink borders.",
    "keywords": [
      "shonen",
      "action",
      "battle",
      "adventure",
      "hero",
      "tournament",
      "superhero",
      "mecha",
      "shounen"
    ],
    "dialogue_font": "comic_neue",
    "sfx_font": "luckiest_guy",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#E5484D",
      "header_bg_color": "#10131A",
      "border_color": "#10131A",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "clean_ink"
    },
    "cover_accent_color": "#E5484D",
    "sfx_color": "#FF6B4A",
    "sfx_outline_color": "#10131A",
    "default_sfx_style": "impact_burst",
    "paper_tint_hint": "#F4F5F8",
    "visual_dna": "vibrant modern anime-inspired graphic novel, crisp ink linework, dynamic cel shading"
  },
  {
    "id": "bw_noir_manga",
    "label": "B&W Noir Manga",
    "description": "Monochrome screentone ink aesthetic with heavy noir framing and RTL reading flow.",
    "keywords": [
      "noir",
      "manga",
      "monochrome",
      "bw_manga",
      "detective",
      "seinen",
      "screentone",
      "black and white",
      "shadow"
    ],
    "dialogue_font": "walter_turncoat",
    "sfx_font": "acme",
    "title_font": "patrick_hand_sc",
    "render_mode": "bw_manga",
    "reading_direction": "rtl",
    "page_chrome": {
      "header_accent_color": "#B8B8B8",
      "header_bg_color": "#141414",
      "border_color": "#141414",
      "gutter_color": "#F4F5F8",
      "border_width": 5,
      "border_style": "noir_heavy"
    },
    "cover_accent_color": "#B8B8B8",
    "sfx_color": "#F2F2F2",
    "sfx_outline_color": "#141414",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#F2F2F2",
    "visual_dna": "monochrome black and white manga ink, high-contrast noir shadows, halftone screentone"
  },
  {
    "id": "cyberpunk_hyperreal",
    "label": "Cyberpunk Hyperreal",
    "description": "Neon-cyan tech accents, sleek angular chrome, and high-contrast sci-fi lettering.",
    "keywords": [
      "cyberpunk",
      "neon",
      "sci-fi",
      "scifi",
      "futuristic",
      "android",
      "hacker",
      "dystopian",
      "hyperreal",
      "orbital"
    ],
    "dialogue_font": "comic_relief",
    "sfx_font": "bangers",
    "title_font": "acme",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#00D2D3",
      "header_bg_color": "#0D111A",
      "border_color": "#192A3E",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "neon_tech"
    },
    "cover_accent_color": "#00D2D3",
    "sfx_color": "#00F5D4",
    "sfx_outline_color": "#0D111A",
    "default_sfx_style": "neon_glow",
    "paper_tint_hint": "#EFF2F7",
    "visual_dna": "hyperreal neo-noir cyberpunk lighting, wet asphalt reflections, electric cyan and magenta"
  },
  {
    "id": "vice_sunset_gta",
    "label": "Vice Sunset Pulp",
    "description": "Sun-drenched retro-crime editorial chrome with warm coral-pink headers and sleek borders.",
    "keywords": [
      "vice",
      "sunset",
      "gta",
      "miami",
      "crime",
      "heist",
      "retro",
      "80s",
      "synthwave",
      "pulp"
    ],
    "dialogue_font": "mclaren",
    "sfx_font": "luckiest_guy",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#FF6B81",
      "header_bg_color": "#1B1228",
      "border_color": "#2C163B",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "sleek_editorial"
    },
    "cover_accent_color": "#FF6B81",
    "sfx_color": "#FFD166",
    "sfx_outline_color": "#2C163B",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F8F2F0",
    "visual_dna": "stylized retro coastal crime illustration, golden hour palm shadows, bold sunset palette"
  },
  {
    "id": "horror_occult",
    "label": "Horror & Occult",
    "description": "Jagged Creepster display type, blood-crimson headers, and heavy rough-ink panel borders.",
    "keywords": [
      "horror",
      "occult",
      "ghost",
      "haunted",
      "demon",
      "vampire",
      "curse",
      "eldritch",
      "thriller",
      "gothic"
    ],
    "dialogue_font": "patrick_hand",
    "sfx_font": "creepster",
    "title_font": "creepster",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#C0392B",
      "header_bg_color": "#140D10",
      "border_color": "#221015",
      "gutter_color": "#F4F5F8",
      "border_width": 6,
      "border_style": "rough_heavy"
    },
    "cover_accent_color": "#C0392B",
    "sfx_color": "#E63946",
    "sfx_outline_color": "#140D10",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#F1ECEC",
    "visual_dna": "moody gothic horror graphic novel, chiaroscuro candlelight, eerie fog and deep crimson"
  },
  {
    "id": "whimsical_fantasy",
    "label": "Whimsical Fantasy",
    "description": "Storybook Mystery Quest titles, golden amber accents, and ornate double-line frames.",
    "keywords": [
      "fantasy",
      "whimsical",
      "fairy",
      "magic",
      "wizard",
      "storybook",
      "enchanted",
      "dragon",
      "fable",
      "quest"
    ],
    "dialogue_font": "bubblegum_sans",
    "sfx_font": "mouse_memoirs",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F59E0B",
      "header_bg_color": "#1C1A2E",
      "border_color": "#2B2645",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "storybook_frame"
    },
    "cover_accent_color": "#F59E0B",
    "sfx_color": "#FBBF24",
    "sfx_outline_color": "#2B2645",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F8F4EA",
    "visual_dna": "lush painterly storybook fantasy illustration, warm golden lantern glow, whimsical detail"
  },
  {
    "id": "slice_of_life_indie",
    "label": "Slice of Life Indie",
    "description": "Warm hand-lettered Dekko dialogue, slate-blue accents, and delicate thin-line panel frames.",
    "keywords": [
      "slice of life",
      "slice_of_life",
      "indie",
      "romance",
      "cafe",
      "school",
      "cozy",
      "drama",
      "coming of age",
      "everyday"
    ],
    "dialogue_font": "dekko",
    "sfx_font": "patrick_hand_sc",
    "title_font": "patrick_hand_sc",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#3B82F6",
      "header_bg_color": "#1E293B",
      "border_color": "#334155",
      "gutter_color": "#F4F5F8",
      "border_width": 2,
      "border_style": "rounded_thin"
    },
    "cover_accent_color": "#3B82F6",
    "sfx_color": "#60A5FA",
    "sfx_outline_color": "#1E293B",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F4F6F9",
    "visual_dna": "warm sunlit indie graphic novel watercolor and ink, expressive gentle palette"
  },
  {
    "id": "cyberpunk_2d_comic",
    "label": "Cyberpunk 2D Comic",
    "description": "Hand-inked 2D sci-fi comic art with sharp cel shadows, crisp linework, and neon cyan/amber color blocks.",
    "keywords": [
      "cyberpunk comic",
      "2d cyberpunk",
      "inked cyberpunk",
      "cel shaded sci-fi",
      "neon comic"
    ],
    "dialogue_font": "comic_relief",
    "sfx_font": "bangers",
    "title_font": "acme",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#06B6D4",
      "header_bg_color": "#0F172A",
      "border_color": "#0F172A",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "clean_ink"
    },
    "cover_accent_color": "#06B6D4",
    "sfx_color": "#22D3EE",
    "sfx_outline_color": "#0F172A",
    "default_sfx_style": "neon_glow",
    "paper_tint_hint": "#EFF4F8",
    "visual_dna": "bold 2D hand-inked graphic novel comic illustration, thick crisp black ink outlines, sharp cel shading, vivid flat cyan and amber color blocks, halftone grain, NOT photorealistic"
  },
  {
    "id": "modern_anime",
    "label": "Modern Theatrical Anime",
    "description": "Crisp theatrical cel-shaded anime frames with expressive acting and atmospheric painted backgrounds.",
    "keywords": [
      "modern anime",
      "theatrical anime",
      "cel shaded anime",
      "anime film",
      "sakuga"
    ],
    "dialogue_font": "comic_neue",
    "sfx_font": "luckiest_guy",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#60A5FA",
      "header_bg_color": "#111827",
      "border_color": "#111827",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "clean_ink"
    },
    "cover_accent_color": "#60A5FA",
    "sfx_color": "#FB7185",
    "sfx_outline_color": "#111827",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F4F6FA",
    "visual_dna": "modern theatrical anime illustration, crisp clean lineart, expressive eye and mouth acting, rich painted atmospheric background lighting, subtle cel-shaded highlights, NOT photorealistic"
  },
  {
    "id": "indie_widescreen_scifi",
    "label": "Indie Widescreen Sci-Fi",
    "description": "Expressive organic ink linework, warm-vs-cool painted color washes, and generous widescreen breathing room.",
    "keywords": [
      "widescreen scifi",
      "space opera",
      "literary sci-fi",
      "indie sci-fi",
      "orbital drama"
    ],
    "dialogue_font": "dekko",
    "sfx_font": "acme",
    "title_font": "patrick_hand_sc",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F59E0B",
      "header_bg_color": "#171C28",
      "border_color": "#1E2433",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "rounded_thin"
    },
    "cover_accent_color": "#F59E0B",
    "sfx_color": "#FDBA74",
    "sfx_outline_color": "#171C28",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F5F3EE",
    "visual_dna": "creator-owned widescreen graphic novel illustration, confident organic brush-pen linework, expressive naturalistic faces, single-hue atmospheric scene washes with warm-cool temperature contrast, clean negative space, NOT photorealistic"
  },
  {
    "id": "graphic_noir_chiaroscuro",
    "label": "Graphic Noir Chiaroscuro",
    "description": "Stark deep-black shadow spotting, razor silhouettes, and a single surgical spot-color accent.",
    "keywords": [
      "chiaroscuro",
      "hardboiled",
      "spot color",
      "shadow noir",
      "crime noir"
    ],
    "dialogue_font": "walter_turncoat",
    "sfx_font": "acme",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#EF4444",
      "header_bg_color": "#0A0A0A",
      "border_color": "#0A0A0A",
      "gutter_color": "#F4F5F8",
      "border_width": 5,
      "border_style": "noir_heavy"
    },
    "cover_accent_color": "#EF4444",
    "sfx_color": "#EF4444",
    "sfx_outline_color": "#0A0A0A",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#EFEFEF",
    "visual_dna": "high-contrast graphic noir illustration, 50 percent deep solid ink shadows, dramatic rim-lit silhouettes, stark off-white paper highlights, single crimson or amber spot-color accent, gritty dry-brush texture"
  },
  {
    "id": "kinetic_ink_action",
    "label": "Kinetic Ink Action",
    "description": "Aggressive diagonal framing, jagged brush-ink energy, and high-saturation pop color blocks.",
    "keywords": [
      "kinetic",
      "punk action",
      "brawl",
      "skate",
      "street action",
      "heist action"
    ],
    "dialogue_font": "comic_neue",
    "sfx_font": "luckiest_guy",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F97316",
      "header_bg_color": "#111014",
      "border_color": "#111014",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "clean_ink"
    },
    "cover_accent_color": "#F97316",
    "sfx_color": "#FB923C",
    "sfx_outline_color": "#111014",
    "default_sfx_style": "impact_burst",
    "paper_tint_hint": "#F6F3F0",
    "visual_dna": "kinetic modern indie action comic art, razor-sharp variable-weight black brush ink, tilted Dutch angles, bold saturated duotone color blocks, halftone speed texture, expressive exaggerated poses, NOT photorealistic"
  },
  {
    "id": "watercolor_fable",
    "label": "Watercolor Fable",
    "description": "Hand-painted wet-on-wet watercolor blooms, delicate dip-pen lines, and airy storybook negative space.",
    "keywords": [
      "watercolor",
      "fable",
      "folklore",
      "mythic",
      "painted indie",
      "lyrical"
    ],
    "dialogue_font": "patrick_hand",
    "sfx_font": "mouse_memoirs",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#14B8A6",
      "header_bg_color": "#1B2428",
      "border_color": "#2C3B40",
      "gutter_color": "#F4F5F8",
      "border_width": 2,
      "border_style": "storybook_frame"
    },
    "cover_accent_color": "#14B8A6",
    "sfx_color": "#2DD4BF",
    "sfx_outline_color": "#1B2428",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F5F6F1",
    "visual_dna": "hand-painted watercolor graphic novel illustration on textured cold-press paper, soft pigment blooms, delicate sepia ink contours, luminous airy negative space, muted teal and ochre earth palette"
  },
  {
    "id": "ligne_claire_euro",
    "label": "Ligne Claire (Euro)",
    "description": "Franco-Belgian crisp uniform ink contours, sunny archival flat fills, and clean double-hairline frames.",
    "keywords": [
      "ligne claire",
      "clear line",
      "franco-belgian",
      "bande dessinee",
      "european comic",
      "moebius",
      "archival",
      "tintin"
    ],
    "dialogue_font": "comic_neue",
    "sfx_font": "acme",
    "title_font": "acme",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#2563EB",
      "header_bg_color": "#1E293B",
      "border_color": "#1E293B",
      "gutter_color": "#F4F5F8",
      "border_width": 2,
      "border_style": "european_clean",
      "print_finish": "ukiyoe_washi"
    },
    "cover_accent_color": "#2563EB",
    "sfx_color": "#E11D48",
    "sfx_outline_color": "#1E293B",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F7F3E9",
    "visual_dna": "classic Franco-Belgian ligne claire comic illustration, uniform crisp black ink linework, zero heavy cross-hatching, flat matte archival colors, sunny ochre cobalt and terracotta palette, architectural precision, NOT photorealistic"
  },
  {
    "id": "ukiyoe_woodblock",
    "label": "Ukiyo-e Woodblock",
    "description": "Mineral-pigment Japanese woodblock prints with double-ruled vermilion corner seals and RTL reading flow.",
    "keywords": [
      "ukiyo-e",
      "ukiyoe",
      "woodblock",
      "edo",
      "samurai",
      "folklore japan",
      "shrine",
      "washi"
    ],
    "dialogue_font": "patrick_hand",
    "sfx_font": "acme",
    "title_font": "walter_turncoat",
    "render_mode": "color",
    "reading_direction": "rtl",
    "page_chrome": {
      "header_accent_color": "#C2410C",
      "header_bg_color": "#1C2434",
      "border_color": "#1C2434",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "woodblock_double",
      "print_finish": "ukiyoe_washi"
    },
    "cover_accent_color": "#C2410C",
    "sfx_color": "#DC2626",
    "sfx_outline_color": "#1C2434",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#F5EFE0",
    "visual_dna": "traditional ukiyo-e woodblock print graphic novel illustration, carved bold sumi ink key-lines, flat mineral indigo vermilion and ochre pigments, stylized clouds and wave crests, subtle washi paper grain, NOT photorealistic"
  },
  {
    "id": "retro_ova_anime",
    "label": "Retro 90s OVA Cel",
    "description": "Hand-painted late-80s/90s theatrical OVA cel animation with warm film halation and synth-magenta chrome.",
    "keywords": [
      "ova",
      "retro anime",
      "90s anime",
      "80s anime",
      "cel animation",
      "vhs anime",
      "city pop"
    ],
    "dialogue_font": "comic_relief",
    "sfx_font": "luckiest_guy",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#EC4899",
      "header_bg_color": "#1A1530",
      "border_color": "#261E47",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "sleek_editorial",
      "print_finish": "retro_ova_halation"
    },
    "cover_accent_color": "#EC4899",
    "sfx_color": "#F472B6",
    "sfx_outline_color": "#1A1530",
    "default_sfx_style": "neon_glow",
    "paper_tint_hint": "#F4F1F8",
    "visual_dna": "late 1980s and 1990s retro OVA hand-painted cel anime still, crisp fine dark-brown ink contours, painterly gouache night-sky backgrounds, subtle warm film-grain halation, city-pop magenta amber and teal palette, NOT photorealistic"
  },
  {
    "id": "risograph_zine",
    "label": "Risograph Indie Zine",
    "description": "Tactile 3-ink misregistered risograph print aesthetic with offset coral-and-navy panel borders.",
    "keywords": [
      "risograph",
      "riso",
      "zine",
      "screenprint",
      "overprint",
      "alt comic",
      "punk zine"
    ],
    "dialogue_font": "dekko",
    "sfx_font": "mouse_memoirs",
    "title_font": "patrick_hand_sc",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F43F5E",
      "header_bg_color": "#172554",
      "border_color": "#172554",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "riso_offset",
      "print_finish": "risograph_overprint"
    },
    "cover_accent_color": "#F43F5E",
    "sfx_color": "#0D9488",
    "sfx_outline_color": "#172554",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F6F2EB",
    "visual_dna": "indie risograph zine comic illustration, strict three-ink fluorescent coral teal and deep navy overprint, visible stochastic halftone grain, slight playful registration offset, tactile uncoated paper feel, NOT photorealistic"
  },
  {
    "id": "vintage_pulp_halftone",
    "label": "Vintage Pulp & Silver Age",
    "description": "Classic mid-century adventure pulp and Silver Age newsprint comics with Ben-Day dots and brass-crimson chrome.",
    "keywords": [
      "vintage",
      "silver age",
      "golden age",
      "ben-day",
      "halftone comic",
      "retro comic",
      "newsprint",
      "adventure pulp"
    ],
    "dialogue_font": "comic_relief",
    "sfx_font": "bangers",
    "title_font": "luckiest_guy",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#D97706",
      "header_bg_color": "#271812",
      "border_color": "#271812",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "vintage_ink",
      "print_finish": "vintage_ben_day"
    },
    "cover_accent_color": "#D97706",
    "sfx_color": "#FACC15",
    "sfx_outline_color": "#7F1D1D",
    "default_sfx_style": "impact_burst",
    "paper_tint_hint": "#F3EBD8",
    "visual_dna": "vintage 1960s Silver Age adventure comic book illustration, expressive brush-and-nib feathering, visible Ben-Day halftone dot shading, muted primary cyan crimson and mustard inks on warm aged paper tone, NOT photorealistic"
  },
  {
    "id": "gouache_impasto_epic",
    "label": "Gouache Impasto Epic",
    "description": "Gallery-matte painterly epic fantasy/sci-fi illustrations with thick opaque gouache brushwork.",
    "keywords": [
      "gouache",
      "impasto",
      "oil painting",
      "painterly",
      "concept art",
      "epic illustration",
      "matte painting"
    ],
    "dialogue_font": "mclaren",
    "sfx_font": "acme",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#D97706",
      "header_bg_color": "#1E1B18",
      "border_color": "#1E1B18",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "gallery_matte",
      "print_finish": "gouache_canvas"
    },
    "cover_accent_color": "#D97706",
    "sfx_color": "#F59E0B",
    "sfx_outline_color": "#1E1B18",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F4F0E8",
    "visual_dna": "opaque matte gouache and palette-knife graphic novel painting, visible bold sculptural brushstrokes, rich warm amber and slate shadow harmony, dramatic rim-lit silhouettes, museum print aesthetic, NOT photorealistic"
  },
  {
    "id": "sumie_brush_scroll",
    "label": "Sumi-e Ink Wash Manga",
    "description": "Monochrome expressive wet-brush ink wash manga with raw dry-brush borders and RTL reading order.",
    "keywords": [
      "sumi-e",
      "sumie",
      "ink wash",
      "brush ink",
      "calligraphy",
      "wuxia",
      "zen manga",
      "monochrome brush"
    ],
    "dialogue_font": "walter_turncoat",
    "sfx_font": "creepster",
    "title_font": "patrick_hand_sc",
    "render_mode": "bw_manga",
    "reading_direction": "rtl",
    "page_chrome": {
      "header_accent_color": "#9CA3AF",
      "header_bg_color": "#111111",
      "border_color": "#111111",
      "gutter_color": "#F4F5F8",
      "border_width": 5,
      "border_style": "brush_raw",
      "print_finish": "sumie_ink_wash"
    },
    "cover_accent_color": "#9CA3AF",
    "sfx_color": "#FFFFFF",
    "sfx_outline_color": "#111111",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#F2F0EC",
    "visual_dna": "expressive monochrome sumi-e ink wash manga illustration, bold dry-brush flying-white slashes, soft diluted wet-on-wet charcoal washes, expansive quiet empty paper space, stark calligraphic energy"
  },
  {
    "id": "art_nouveau_mucha",
    "label": "Art Nouveau Mucha",
    "description": "Gilded Belle Epoque ornamental illustration with sinuous ink tendrils, botanical arches, and auto-bound Mucha LoRA.",
    "keywords": [
      "mucha",
      "art nouveau",
      "nouveau",
      "belle epoque",
      "ornamental",
      "gilded",
      "tarot",
      "stained glass"
    ],
    "dialogue_font": "mclaren",
    "sfx_font": "mystery_quest",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#CA8A04",
      "header_bg_color": "#1F1A14",
      "border_color": "#3B2F1E",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "nouveau_gilded",
      "print_finish": "ukiyoe_washi"
    },
    "cover_accent_color": "#CA8A04",
    "sfx_color": "#EAB308",
    "sfx_outline_color": "#1F1A14",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F7F1E1",
    "preferred_loras": [
      {
        "file": "ccxl_mucha_art_style_lora_f16.ckpt",
        "weight": 0.85,
        "arch_group": "sdxl",
        "trigger": "ccxl-mucha "
      }
    ],
    "negative_style_guard": "photorealistic, 3d render, photograph, DSLR, modern neon plastic, poster text, title banner, typography, letters, caption banner, decorative border text, logo, watermark, signature",
    "visual_dna": "Alphonse Mucha Art Nouveau decorative graphic novel illustration, intricate gold-leaf filigree motifs, sinuous botanical ink outlines, muted sage rose ochre and ivory lithograph palette, NOT photorealistic"
  },
  {
    "id": "pixel_art_16bit",
    "label": "16-Bit Pixel RPG",
    "description": "Crisp retro 16-bit console pixel-art panels with stepped bevel borders, quantized luster, and auto-bound Pixel Art XL LoRA.",
    "keywords": [
      "pixel art",
      "pixel",
      "16-bit",
      "16bit",
      "8-bit",
      "retro game",
      "rpg",
      "jrpg",
      "sprite",
      "arcade"
    ],
    "dialogue_font": "comic_relief",
    "sfx_font": "bangers",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#38BDF8",
      "header_bg_color": "#0F172A",
      "border_color": "#1E293B",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "pixel_bevel",
      "print_finish": "pixel_crisp"
    },
    "cover_accent_color": "#38BDF8",
    "sfx_color": "#FDE047",
    "sfx_outline_color": "#0F172A",
    "default_sfx_style": "impact_burst",
    "paper_tint_hint": "#EEF2F7",
    "preferred_loras": [
      {
        "file": "pixel_art_xl_v1.1_lora_f16.ckpt",
        "weight": 0.9,
        "arch_group": "sdxl",
        "trigger": ""
      }
    ],
    "negative_style_guard": "photorealistic, blurry, smooth airbrush, 3d render, photograph, anti-aliased smudge",
    "visual_dna": "crisp 16-bit SNES and arcade pixel art illustration, sharp visible square pixel clusters, limited rich dithered retro RPG palette, clear readable sprite silhouettes, NOT photorealistic"
  },
  {
    "id": "papercut_diorama",
    "label": "Layered Papercut Diorama",
    "description": "Tactile multi-plane cut-paper shadowbox comic panels with recessed depth borders and auto-bound Papercut SDXL LoRA.",
    "keywords": [
      "papercut",
      "paper cut",
      "diorama",
      "shadowbox",
      "origami",
      "cutout",
      "craft paper",
      "pop-up book"
    ],
    "dialogue_font": "bubblegum_sans",
    "sfx_font": "mouse_memoirs",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#FB7185",
      "header_bg_color": "#1E2430",
      "border_color": "#2D3648",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "shadowbox_cut",
      "print_finish": "gouache_canvas"
    },
    "cover_accent_color": "#FB7185",
    "sfx_color": "#F59E0B",
    "sfx_outline_color": "#1E2430",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F8F4EE",
    "preferred_loras": [
      {
        "file": "papercut_sdxl_lora_f16.ckpt",
        "weight": 0.85,
        "arch_group": "sdxl",
        "trigger": "papercut "
      }
    ],
    "negative_style_guard": "photorealistic photograph, flat 2d lineart, blurry, messy grunge",
    "visual_dna": "layered multi-plane papercut shadowbox diorama illustration, crisp die-cut colored cardstock layers, soft directional drop shadows between depth planes, storybook theatrical lighting, tactile matte craft paper"
  },
  {
    "id": "stained_glass_gothic",
    "label": "Gothic Stained Glass",
    "description": "Luminous cathedral stained-glass mosaic comic panels with dark lead cames, jewel-tone backlighting, and Cathedral Glow finish.",
    "keywords": ["stained glass", "cathedral", "mosaic", "leaded glass", "gothic glass", "rose window", "chapel", "vitrail"],
    "dialogue_font": "mystery_quest",
    "sfx_font": "bangers",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F59E0B",
      "header_bg_color": "#111018",
      "border_color": "#16141F",
      "gutter_color": "#F4F5F8",
      "border_width": 5,
      "border_style": "stained_glass_lead",
      "print_finish": "cathedral_glow"
    },
    "cover_accent_color": "#F59E0B",
    "sfx_color": "#FBBF24",
    "sfx_outline_color": "#111018",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#1E1B26",
    "negative_style_guard": "photorealistic, 3d render, modern plastic, blurry photograph, muted gray",
    "visual_dna": "Gothic cathedral stained-glass mosaic comic illustration, bold dark black lead cames dividing luminous ruby sapphire emerald and amber translucent glass tesserae, dramatic sunlit backlit cathedral glow, ornate gothic filigree, NOT photorealistic"
  },
  {
    "id": "blueprint_cyber_manual",
    "label": "Cyanotype Blueprint",
    "description": "Prussian-blue cyanotype technical drafting manual with isometric sci-fi linework, crosshair borders, and Cyanotype Print finish.",
    "keywords": ["blueprint", "cyanotype", "schematic", "technical manual", "mecha spec", "architectural", "drafting", "cad"],
    "dialogue_font": "comic_neue",
    "sfx_font": "acme",
    "title_font": "acme",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#38BDF8",
      "header_bg_color": "#0B2247",
      "border_color": "#0E2D5C",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "cyanotype_grid",
      "print_finish": "cyanotype_print"
    },
    "cover_accent_color": "#38BDF8",
    "sfx_color": "#7DD3FC",
    "sfx_outline_color": "#0B2247",
    "default_sfx_style": "neon_glow",
    "paper_tint_hint": "#EAF5FF",
    "negative_style_guard": "photorealistic, warm orange sunset, painterly oil brush, muddy brown, blurry photograph",
    "visual_dna": "Prussian-blue cyanotype technical blueprint illustration, razor-sharp crisp white and ice-cyan architectural and mecha drafting ink linework on deep cobalt drafting paper, clean isometric precision crosshatching, NOT photorealistic"
  },
  {
    "id": "woodcut_linocut_noir",
    "label": "Linocut Woodblock Noir",
    "description": "Stark German Expressionist carved linocut relief comic panels with raw gouge borders and high-contrast Woodcut Relief print finish.",
    "keywords": ["woodcut", "linocut", "relief print", "block print", "expressionist", "carved", "engraving", "scratchboard"],
    "dialogue_font": "walter_turncoat",
    "sfx_font": "creepster",
    "title_font": "creepster",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#D97706",
      "header_bg_color": "#14110E",
      "border_color": "#171310",
      "gutter_color": "#F4F5F8",
      "border_width": 5,
      "border_style": "woodcut_carved",
      "print_finish": "woodcut_relief"
    },
    "cover_accent_color": "#D97706",
    "sfx_color": "#F59E0B",
    "sfx_outline_color": "#14110E",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#F4EDE0",
    "negative_style_guard": "photorealistic, smooth 3d render, neon cyber glow, airbrushed gradient, blurry photograph",
    "visual_dna": "stark carved linocut woodblock relief print graphic novel illustration, bold angular gouge chisel marks, high-contrast solid jet-black ink masses on warm cream cotton rag paper, dramatic German Expressionist chiaroscuro, NOT photorealistic"
  },
  {
    "id": "claymation_stopmotion",
    "label": "Stop-Motion Claymation",
    "description": "Tactile hand-sculpted plasticine stop-motion miniature comic panels with sculpted diorama borders and Miniature Tilt-Shift finish.",
    "keywords": ["claymation", "stop motion", "stop-motion", "plasticine", "miniature", "clay", "aardman", "laika", "puppet"],
    "dialogue_font": "bubblegum_sans",
    "sfx_font": "luckiest_guy",
    "title_font": "luckiest_guy",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F97316",
      "header_bg_color": "#1F1A18",
      "border_color": "#382C26",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "clay_diorama",
      "print_finish": "miniature_tiltshift"
    },
    "cover_accent_color": "#F97316",
    "sfx_color": "#FDBA74",
    "sfx_outline_color": "#1F1A18",
    "default_sfx_style": "impact_burst",
    "paper_tint_hint": "#F7F1E8",
    "negative_style_guard": "flat 2d anime, cel shading, crisp vector lineart, harsh monochrome ink",
    "visual_dna": "hand-sculpted plasticine stop-motion claymation diorama still, subtle thumbprint clay surface texture, miniature handcrafted felt and balsa-wood set props, warm tungsten studio practical lighting, shallow macro miniature depth of field"
  },
  {
    "id": "art_deco_gilded_noir",
    "label": "Gilded Art Deco Noir",
    "description": "1920s Metropolis brass-and-obsidian Art Deco comic panels with stepped gold-leaf borders and Gold Foil Emboss print finish.",
    "keywords": ["art deco", "gatsby", "metropolis", "1920s", "jazz age", "deco noir", "gilded", "gold leaf"],
    "dialogue_font": "acme",
    "sfx_font": "bangers",
    "title_font": "acme",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#EAB308",
      "header_bg_color": "#0F1116",
      "border_color": "#181920",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "art_deco_gilded",
      "print_finish": "gold_foil_emboss"
    },
    "cover_accent_color": "#EAB308",
    "sfx_color": "#FACC15",
    "sfx_outline_color": "#0F1116",
    "default_sfx_style": "kinetic_slant",
    "paper_tint_hint": "#F4EFE2",
    "negative_style_guard": "photorealistic, modern smartphone, sloppy sketch, neon cyber vaporwave, blurry photograph",
    "visual_dna": "1920s Art Deco Metropolis graphic novel illustration, geometric gold-leaf and champagne brass sunburst motifs, deep obsidian shadows, dramatic architectural vertical symmetry, sleek lacquered noir glamour, NOT photorealistic"
  },
  {
    "id": "chiaroscuro_charcoal_sketch",
    "label": "Charcoal & Chalk Sketchbook",
    "description": "Expressive raw charcoal-and-white-chalk graphic memoir panels on warm toned vellum with deckled borders and Charcoal Vellum finish.",
    "keywords": ["charcoal", "chalk", "sketchbook", "graphite", "pencil", "vellum", "conte", "storyboard sketch"],
    "dialogue_font": "patrick_hand",
    "sfx_font": "walter_turncoat",
    "title_font": "patrick_hand_sc",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#D6C5A9",
      "header_bg_color": "#1C1917",
      "border_color": "#292524",
      "gutter_color": "#F4F5F8",
      "border_width": 3,
      "border_style": "charcoal_deckle",
      "print_finish": "charcoal_vellum"
    },
    "cover_accent_color": "#D6C5A9",
    "sfx_color": "#F5EFE6",
    "sfx_outline_color": "#1C1917",
    "default_sfx_style": "noir_ink",
    "paper_tint_hint": "#EFE6D5",
    "negative_style_guard": "photorealistic, glossy 3d render, neon plastic, saturated anime cel, digital airbrush",
    "visual_dna": "expressive fine-art compressed charcoal and white chalk graphic novel drawing on warm toned tan cotton vellum paper, tactile crosshatching strokes, dramatic chiaroscuro rim highlights, raw hand-drawn artist sketchbook energy, NOT photorealistic"
  },
  {
    "id": "vaporwave_dreamscape",
    "label": "Vaporwave Dreamscape",
    "description": "Retro-futurist magenta/cyan sunset horizons, chrome grids, marble vistas, and VHS Chromatic Bloom print finish.",
    "keywords": ["vaporwave", "synthwave", "retrowave", "outrun", "dreamscape", "vhs", "80s neon"],
    "dialogue_font": "comic_relief",
    "sfx_font": "bangers",
    "title_font": "bangers",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#F472B6",
      "header_bg_color": "#160D28",
      "border_color": "#2E1065",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "vaporwave_chrome",
      "print_finish": "vhs_chromatic_bloom"
    },
    "cover_accent_color": "#F472B6",
    "sfx_color": "#22D3EE",
    "sfx_outline_color": "#160D28",
    "default_sfx_style": "neon_glow",
    "paper_tint_hint": "#F5EFFA",
    "negative_style_guard": "muddy sepia, monochrome charcoal, dull desaturated brown, mundane office photo",
    "visual_dna": "retro-futurist 1980s vaporwave graphic novel illustration, luminous magenta sunset and electric cyan grid horizons, sleek chrome reflections and classical marble silhouettes, crisp stylized cel linework, nostalgic VHS dream glow, NOT photorealistic"
  },
  {
    "id": "botanical_illuminated_codex",
    "label": "Illuminated Botanical Codex",
    "description": "Gilt-vellum medieval botanical manuscript panels with filigree gold borders and Gilded Parchment finish.",
    "keywords": ["botanical", "illuminated", "manuscript", "codex", "herbal", "alchemy", "medieval", "parchment"],
    "dialogue_font": "patrick_hand",
    "sfx_font": "mystery_quest",
    "title_font": "mystery_quest",
    "render_mode": "color",
    "reading_direction": "ltr",
    "page_chrome": {
      "header_accent_color": "#D4AF37",
      "header_bg_color": "#132219",
      "border_color": "#1D3628",
      "gutter_color": "#F4F5F8",
      "border_width": 4,
      "border_style": "codex_filigree",
      "print_finish": "gilded_parchment"
    },
    "cover_accent_color": "#D4AF37",
    "sfx_color": "#EAB308",
    "sfx_outline_color": "#132219",
    "default_sfx_style": "whisper_float",
    "paper_tint_hint": "#F4ECDC",
    "negative_style_guard": "neon cyberpunk, glossy 3d cgi, modern concrete street, harsh fluorescent plastic",
    "visual_dna": "medieval illuminated botanical manuscript graphic novel plate, intricate hand-drawn iron-gall ink flora and fauna on warm cream calfskin vellum, burnished gold leaf accents, deep forest emerald and lapis mineral pigments, scholarly storybook artistry, NOT photorealistic"
  }
];

interface StyleStarterCard {
  id: string;
  title: string;
  subtitle: string;
  badge: string;
  render_mode: RenderMode;
  reading_direction: ReadingDirection;
  dialogue_font: string;
  sfx_font: string;
  title_font: string;
  narrator_voice_description: string;
}

export const STYLE_STARTER_CARDS: StyleStarterCard[] = [
  {
    id: "color_shonen",
    title: "Color Shonen Anime",
    subtitle: "Crisp cel shading, vivid energy, classic LTR",
    badge: "COLOR · LTR",
    render_mode: "color",
    reading_direction: "ltr",
    dialogue_font: "comic_neue",
    sfx_font: "bangers",
    title_font: "bangers",
    narrator_voice_description:
      "Energetic, warm anime narrator with crisp pacing and bright dramatic inflection",
  },
  {
    id: "bw_noir_manga",
    title: "B&W Noir Manga",
    subtitle: "High-contrast screentone ink, monochrome SFX, RTL",
    badge: "B&W · RTL",
    render_mode: "bw_manga",
    reading_direction: "rtl",
    dialogue_font: "walter_turncoat",
    sfx_font: "creepster",
    title_font: "acme",
    narrator_voice_description:
      "Low, smoky late-night detective noir narrator, unhurried, cynical and intimate",
  },
  {
    id: "cyberpunk_hyperreal",
    title: "Cyberpunk Hyperreal",
    subtitle: "35mm ray-traced neon rain, photoreal cinema",
    badge: "COLOR · LTR",
    render_mode: "color",
    reading_direction: "ltr",
    dialogue_font: "acme",
    sfx_font: "luckiest_guy",
    title_font: "bangers",
    narrator_voice_description:
      "Cool, clipped sci-fi thriller narrator with dry precision and quiet tension",
  },
  {
    id: "vice_sunset_gta",
    title: "GTA 6 / Vice Sunset",
    subtitle: "Glossy Leonida sunset key art, palm silhouettes & swagger",
    badge: "COLOR · LTR",
    render_mode: "color",
    reading_direction: "ltr",
    dialogue_font: "acme",
    sfx_font: "bangers",
    title_font: "bangers",
    narrator_voice_description:
      "Sun-drenched Vice City crime narrator, slick, charismatic, warm coastal swagger",
  },
];

export function pickDefaultImageEngineId(engines: EngineEntry[]): string {
  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const drawThings = imageEngines.find((e) => e.adapter === "draw_things_grpc");
  if (drawThings) return drawThings.id;
  const comfyui = imageEngines.find((e) => e.adapter === "comfyui");
  if (comfyui) return comfyui.id;
  const tiiny = imageEngines.find((e) => e.adapter === "tiiny_ai");
  if (tiiny) return tiiny.id;
  const falAi = imageEngines.find((e) => e.adapter === "fal_ai");
  if (falAi) return falAi.id;
  const geminiImage = imageEngines.find((e) => e.adapter === "gemini_image");
  if (geminiImage) return geminiImage.id;
  const openaiImage = imageEngines.find((e) => e.adapter === "openai_image");
  if (openaiImage) return openaiImage.id;
  const nonBlueprint = imageEngines.find((e) => e.adapter !== "blueprint");
  if (nonBlueprint) return nonBlueprint.id;
  return imageEngines[0]?.id ?? "blueprint-local";
}

export function ProjectModal({
  open,
  onClose,
  projects,
  activeProject,
  templates,
  engines,
  fonts = DEFAULT_BUNDLED_FONTS,
  onSelectProject,
  onCreateProject,
  onPatchProject,
  onProjectCloned,
}: ProjectModalProps) {
  const fontOptions = fonts.length > 0 ? fonts : DEFAULT_BUNDLED_FONTS;
  const [stylePresets, setStylePresets] = useState<StylePresetInfo[]>(DEFAULT_STYLE_PRESETS);
  const [tab, setTab] = useState<"switch" | "new" | "edit">(
    activeProject || projects.length > 0 ? "switch" : "new"
  );
  const prevOpenRef = useRef(false);
  const [title, setTitle] = useState("");
  const [slug, setSlug] = useState("");
  const [issueBadge, setIssueBadge] = useState("ISSUE #01");
  const [initialTemplate, setInitialTemplate] = useState<KomaTemplateId>("escalation_hero_insets");
  const [pageCount, setPageCount] = useState(1);
  const [includeCovers, setIncludeCovers] = useState(false);
  const [newTelemetryEnabled, setNewTelemetryEnabled] = useState(true);
  const [selectedStarterId, setSelectedStarterId] = useState<string>("color_shonen");
  const [newStylePreset, setNewStylePreset] = useState<string>("color_shonen");
  const [newToneHarmonization, setNewToneHarmonization] = useState<boolean>(true);
  const [newPageChrome, setNewPageChrome] = useState<PageChromeConfig>({ ...DEFAULT_PAGE_CHROME });
  const [newRenderMode, setNewRenderMode] = useState<RenderMode>("color");
  const [newReadingDirection, setNewReadingDirection] = useState<ReadingDirection>("ltr");
  const [newNarratorVoice, setNewNarratorVoice] = useState<string>(
    STYLE_STARTER_CARDS[0].narrator_voice_description
  );
  const [newDialogueFont, setNewDialogueFont] = useState("comic_neue");
  const [newSfxFont, setNewSfxFont] = useState("luckiest_guy");
  const [newTitleFont, setNewTitleFont] = useState("bangers");
  const [newImageEngine, setNewImageEngine] = useState<string>(() =>
    pickDefaultImageEngineId(engines)
  );
  const [newImageEngineTouched, setNewImageEngineTouched] = useState(false);

  const [editTitle, setEditTitle] = useState(activeProject?.title ?? "");
  const [editSubtitle, setEditSubtitle] = useState(activeProject?.subtitle ?? "");
  const [editIssueBadge, setEditIssueBadge] = useState(activeProject?.issue_badge ?? "");
  const [editImageEngine, setEditImageEngine] = useState(
    activeProject?.default_image_engine_id ?? "blueprint-local"
  );
  const [editTelemetryEnabled, setEditTelemetryEnabled] = useState(
    activeProject?.telemetry_enabled !== false
  );
  const [editRenderMode, setEditRenderMode] = useState<RenderMode>(
    activeProject?.render_mode ?? "color"
  );
  const [editReadingDirection, setEditReadingDirection] = useState<ReadingDirection>(
    activeProject?.reading_direction ?? "ltr"
  );
  const [editDialogueFont, setEditDialogueFont] = useState(
    activeProject?.dialogue_font ?? "comic_neue"
  );
  const [editSfxFont, setEditSfxFont] = useState(
    activeProject?.sfx_font ?? "luckiest_guy"
  );
  const [editTitleFont, setEditTitleFont] = useState(
    activeProject?.title_font ?? "bangers"
  );
  const [editStylePreset, setEditStylePreset] = useState<string>(
    activeProject?.style_preset ?? ""
  );
  const [editToneHarmonization, setEditToneHarmonization] = useState<boolean>(
    activeProject?.tone_harmonization !== false
  );
  const [editPageChrome, setEditPageChrome] = useState<PageChromeConfig>({
    ...DEFAULT_PAGE_CHROME,
    ...(activeProject?.page_chrome ?? {}),
  });
  const [cloneTitle, setCloneTitle] = useState("");
  const [cloneCarryStates, setCloneCarryStates] = useState(true);
  const [busy, setBusy] = useState(false);
  const [cloning, setCloning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    listStylePresets()
      .then((res) => {
        if (!cancelled && Array.isArray(res.presets) && res.presets.length > 0) {
          setStylePresets(res.presets);
        }
      })
      .catch(() => {
        // Offline/unit-test fallback: retain DEFAULT_STYLE_PRESETS
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  useEffect(() => {
    if (open && !prevOpenRef.current) {
      setError(null);
      setTab(activeProject || projects.length > 0 ? "switch" : "new");
      setNewImageEngineTouched(false);
      setNewImageEngine(pickDefaultImageEngineId(engines));
      setCloneTitle("");
    }
    prevOpenRef.current = open;
  }, [open, activeProject, projects.length, engines]);

  useEffect(() => {
    if (!newImageEngineTouched) {
      setNewImageEngine(pickDefaultImageEngineId(engines));
    }
  }, [engines, newImageEngineTouched]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
      onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const imageEngines = engines.filter((e) => e.enabled && (e.role === "image" || e.role === "both"));

  const applyPresetToNew = (presetId: string) => {
    setNewStylePreset(presetId);
    const preset = stylePresets.find((p) => p.id === presetId);
    if (!preset) return;
    setNewRenderMode(preset.render_mode);
    setNewReadingDirection(preset.reading_direction);
    setNewDialogueFont(preset.dialogue_font);
    setNewSfxFont(preset.sfx_font);
    setNewTitleFont(preset.title_font);
    setNewPageChrome({ ...DEFAULT_PAGE_CHROME, ...preset.page_chrome });
    const starter = STYLE_STARTER_CARDS.find((c) => c.id === presetId);
    if (starter) {
      setSelectedStarterId(starter.id);
      setNewNarratorVoice(starter.narrator_voice_description);
    } else {
      setSelectedStarterId("");
    }
  };

  const applyPresetToEdit = (presetId: string) => {
    setEditStylePreset(presetId);
    const preset = stylePresets.find((p) => p.id === presetId);
    if (!preset) return;
    setEditRenderMode(preset.render_mode);
    setEditReadingDirection(preset.reading_direction);
    setEditDialogueFont(preset.dialogue_font);
    setEditSfxFont(preset.sfx_font);
    setEditTitleFont(preset.title_font);
    setEditPageChrome({ ...DEFAULT_PAGE_CHROME, ...preset.page_chrome });
  };

  const handleOpenEdit = () => {
    if (activeProject) {
      setEditTitle(activeProject.title);
      setEditSubtitle(activeProject.subtitle);
      setEditIssueBadge(activeProject.issue_badge);
      setEditImageEngine(activeProject.default_image_engine_id ?? "blueprint-local");
      setEditTelemetryEnabled(activeProject.telemetry_enabled !== false);
      setEditRenderMode(activeProject.render_mode ?? "color");
      setEditReadingDirection(activeProject.reading_direction ?? "ltr");
      setEditDialogueFont(activeProject.dialogue_font ?? "comic_neue");
      setEditSfxFont(activeProject.sfx_font ?? "luckiest_guy");
      setEditTitleFont(activeProject.title_font ?? "bangers");
      setEditStylePreset(activeProject.style_preset ?? "");
      setEditToneHarmonization(activeProject.tone_harmonization !== false);
      setEditPageChrome({ ...DEFAULT_PAGE_CHROME, ...(activeProject.page_chrome ?? {}) });
    }
    setError(null);
    setTab("edit");
  };

  const handleCloneNextChapter = async () => {
    if (!activeProject) return;
    setCloning(true);
    setError(null);
    try {
      const res = await cloneNextChapter(activeProject.slug, {
        ...(cloneTitle.trim() ? { title: cloneTitle.trim() } : {}),
        carry_character_states: cloneCarryStates,
      });
      setCloneTitle("");
      if (onProjectCloned) {
        onProjectCloned(res.project);
      } else {
        onSelectProject(res.project.slug);
      }
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clone next chapter");
    } finally {
      setCloning(false);
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim()) {
      setError("Project title is required.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onCreateProject({
        title: title.trim(),
        slug: slug.trim() || undefined,
        issue_badge: issueBadge.trim() || "ISSUE #01",
        initial_template: initialTemplate,
        page_count: pageCount,
        include_covers: includeCovers,
        default_image_engine_id: newImageEngine || undefined,
        render_mode: newRenderMode,
        reading_direction: newReadingDirection,
        narrator_voice_description: newNarratorVoice.trim() || undefined,
        telemetry_enabled: newTelemetryEnabled,
        dialogue_font: newDialogueFont,
        sfx_font: newSfxFont,
        title_font: newTitleFont,
        style_preset: newStylePreset || null,
        page_chrome: newPageChrome,
        tone_harmonization: newToneHarmonization,
      });
      setTitle("");
      setSlug("");
      setTab("switch");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create project");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProject) return;
    if (!editTitle.trim()) {
      setError("Title cannot be empty.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await onPatchProject(activeProject.slug, {
        title: editTitle.trim(),
        subtitle: editSubtitle,
        issue_badge: editIssueBadge.trim() || "ISSUE #01",
        default_image_engine_id: editImageEngine || null,
        render_mode: editRenderMode,
        reading_direction: editReadingDirection,
        telemetry_enabled: editTelemetryEnabled,
        dialogue_font: editDialogueFont,
        sfx_font: editSfxFont,
        title_font: editTitleFont,
        style_preset: editStylePreset || null,
        page_chrome: editPageChrome,
        tone_harmonization: editToneHarmonization,
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update project");
    } finally {
      setBusy(false);
    }
  };

  const activeNewPresetInfo = stylePresets.find((p) => p.id === newStylePreset) ?? null;
  const activeEditPresetInfo = stylePresets.find((p) => p.id === editStylePreset) ?? null;
  const nextChapterNum = (activeProject?.series_chapter_number ?? 1) + 1;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-end sm:items-center justify-center p-0 sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Projects"
    >
      <div className="w-full sm:max-w-lg bg-[#12141A] border border-white/[0.08] rounded-t-2xl sm:rounded-2xl shadow-2xl max-h-[90dvh] flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-[#E5484D]" />
            <h2 className="text-sm font-semibold text-[#E6E8EC]">Studio Projects</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close projects modal"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-4 pt-3 flex items-center gap-1.5 border-b border-white/[0.08] pb-3">
          <button
            type="button"
            onClick={() => {
              setError(null);
              setTab("switch");
            }}
            className={`min-h-[40px] px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
              tab === "switch"
                ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]"
                : "text-[#8C93A3] hover:text-[#E6E8EC] border border-white/[0.08]"
            }`}
          >
            <FolderOpen className="w-3.5 h-3.5" />
            <span>Open ({projects.length})</span>
          </button>
          <button
            type="button"
            data-testid="tab-new-project"
            onClick={() => {
              setError(null);
              setTab("new");
            }}
            className={`min-h-[40px] px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
              tab === "new"
                ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]"
                : "text-[#8C93A3] hover:text-[#E6E8EC] border border-white/[0.08]"
            }`}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>New Project</span>
          </button>
          {activeProject && (
            <button
              type="button"
              data-testid="tab-edit-project"
              onClick={handleOpenEdit}
              className={`min-h-[40px] px-3 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer ${
                tab === "edit"
                  ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]"
                  : "text-[#8C93A3] hover:text-[#E6E8EC] border border-white/[0.08]"
              }`}
            >
              <Check className="w-3.5 h-3.5" />
              <span>Metadata</span>
            </button>
          )}
        </div>

        <div className="p-4 overflow-y-auto space-y-3">
          {error && (
            <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}

          {tab === "switch" && (
            <div className="space-y-2">
              {projects.length === 0 ? (
                <p className="text-xs text-[#8C93A3] py-6 text-center">
                  No projects yet. Create a new project to begin.
                </p>
              ) : (
                projects.map((p) => {
                  const isActive = activeProject?.slug === p.slug;
                  return (
                    <button
                      key={p.slug}
                      type="button"
                      onClick={() => {
                        onSelectProject(p.slug);
                        onClose();
                      }}
                      className={`w-full min-h-[48px] p-3 rounded-xl border text-left flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                        isActive
                          ? "bg-[#181B22] border-[#E5484D]"
                          : "bg-[#181B22]/60 border-white/[0.08] hover:bg-[#181B22]"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-semibold text-[#E6E8EC] truncate">
                          {p.title}
                        </div>
                        <div className="text-[11px] text-[#8C93A3] truncate">
                          {p.slug} · {p.issue_badge} · {p.page_count} page
                          {p.page_count === 1 ? "" : "s"}
                        </div>
                      </div>
                      {isActive && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[#E5484D]/20 text-[#E5484D] border border-[#E5484D]/40 shrink-0">
                          ACTIVE
                        </span>
                      )}
                    </button>
                  );
                })
              )}

              {activeProject && (
                <div className="pt-2 border-t border-white/[0.08] space-y-2.5">
                  <div
                    data-testid="project-next-chapter-card"
                    className="p-3 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 text-xs font-semibold text-[#E6E8EC]">
                        <BookCopy className="w-3.5 h-3.5 text-[#00CEC9]" />
                        <span>Series · Next Chapter</span>
                      </div>
                      <span className="text-[10px] font-mono text-[#8C93A3]">
                        Ch #{activeProject.series_chapter_number ?? 1}
                        {activeProject.parent_project_slug
                          ? ` ← ${activeProject.parent_project_slug}`
                          : ""}
                      </span>
                    </div>
                    <p className="text-[11px] text-[#8C93A3]">
                      Copies character sheets, locations, outfits, visual style, and story continuity into Chapter {nextChapterNum}.
                    </p>
                    <div className="flex flex-col sm:flex-row gap-2">
                      <input
                        type="text"
                        data-testid="project-clone-title-input"
                        value={cloneTitle}
                        onChange={(e) => setCloneTitle(e.target.value)}
                        placeholder={`Optional title (default: ${activeProject.title} Ch. ${nextChapterNum})`}
                        className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#00CEC9]"
                      />
                      <button
                        type="button"
                        data-testid="project-clone-next-chapter-btn"
                        disabled={busy || cloning}
                        onClick={() => void handleCloneNextChapter()}
                        className="min-h-[36px] px-3 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-xs font-semibold text-[#00CEC9] shrink-0 cursor-pointer disabled:opacity-45"
                      >
                        {cloning
                          ? `Creating Ch. ${nextChapterNum}...`
                          : `Start Chapter ${nextChapterNum} / Next Chapter`}
                      </button>
                    </div>
                    <label className="flex items-center gap-2 text-[11px] text-[#8C93A3] cursor-pointer">
                      <input
                        type="checkbox"
                        data-testid="project-clone-carry-states"
                        checked={cloneCarryStates}
                        onChange={(e) => setCloneCarryStates(e.target.checked)}
                        className="accent-[#00CEC9] w-3.5 h-3.5"
                      />
                      <span>Carry over updated character outfits &amp; story props</span>
                    </label>
                  </div>

                  <label className="min-h-[44px] px-3 py-2 rounded-xl bg-[#181B22] border border-white/[0.08] flex items-center justify-between gap-3 cursor-pointer">
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-[#E6E8EC]">
                        Project Activity Logs
                      </div>
                      <div className="text-[11px] text-[#8C93A3]">
                        Save AI assistant &amp; render diagnostics for {activeProject.title}
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      data-testid="project-telemetry-toggle"
                      disabled={busy}
                      checked={activeProject.telemetry_enabled !== false}
                      onChange={async (e) => {
                        const next = e.target.checked;
                        setBusy(true);
                        setError(null);
                        try {
                          await onPatchProject(activeProject.slug, {
                            telemetry_enabled: next,
                          });
                        } catch (err) {
                          setError(
                            err instanceof Error ? err.message : "Failed to update logging setting"
                          );
                        } finally {
                          setBusy(false);
                        }
                      }}
                      className="accent-[#E5484D] w-4 h-4 shrink-0 cursor-pointer"
                    />
                  </label>
                </div>
              )}
            </div>
          )}

          {tab === "new" && (
            <form onSubmit={handleCreate} className="space-y-3">
              <div>
                <div className="text-[11px] font-medium text-[#8C93A3] mb-1.5">
                  Visual Style Starter
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {STYLE_STARTER_CARDS.map((card) => {
                    const active = selectedStarterId === card.id;
                    return (
                      <button
                        key={card.id}
                        type="button"
                        data-testid={`starter-card-${card.id}`}
                        aria-pressed={active}
                        onClick={() => {
                          applyPresetToNew(card.id);
                          setSelectedStarterId(card.id);
                          setNewRenderMode(card.render_mode);
                          setNewReadingDirection(card.reading_direction);
                          setNewDialogueFont(card.dialogue_font);
                          setNewSfxFont(card.sfx_font);
                          setNewTitleFont(card.title_font);
                          setNewNarratorVoice(card.narrator_voice_description);
                        }}
                        className={`p-2.5 rounded-xl border text-left transition-colors cursor-pointer ${
                          active
                            ? "bg-[#181B22] border-[#E5484D]"
                            : "bg-[#181B22]/60 border-white/[0.08] hover:border-white/25"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="text-xs font-semibold text-[#E6E8EC] truncate">
                            {card.title}
                          </span>
                          <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] text-[9px] font-mono text-[#8C93A3] shrink-0">
                            {card.badge}
                          </span>
                        </div>
                        <p className="text-[10px] text-[#8C93A3] mt-0.5 line-clamp-1">
                          {card.subtitle}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                  Genre Style Preset (Fonts &amp; Panel Borders)
                </label>
                <select
                  data-testid="new-project-style-preset"
                  value={newStylePreset}
                  onChange={(e) => applyPresetToNew(e.target.value)}
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                >
                  {stylePresets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label} ({preset.render_mode === "bw_manga" ? "B&W" : "Color"} · {preset.reading_direction.toUpperCase()})
                    </option>
                  ))}
                </select>
                {activeNewPresetInfo && (
                  <p className="mt-1 text-[10px] text-[#8C93A3]">
                    {activeNewPresetInfo.description}
                  </p>
                )}
                <div className="mt-2">
                  <StylePresetGallery
                    presets={stylePresets}
                    selectedId={newStylePreset}
                    onSelect={applyPresetToNew}
                    compact
                  />
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                  Title
                </label>
                <input
                  type="text"
                  data-testid="new-project-title"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Neon Rain Chapter 01"
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                />
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Slug (optional)
                  </label>
                  <input
                    type="text"
                    data-testid="new-project-slug"
                    value={slug}
                    onChange={(e) => setSlug(e.target.value)}
                    placeholder="auto-from-title"
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Issue Badge
                  </label>
                  <input
                    type="text"
                    value={issueBadge}
                    onChange={(e) => setIssueBadge(e.target.value)}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Initial Template
                  </label>
                  <select
                    value={initialTemplate}
                    onChange={(e) => setInitialTemplate(e.target.value as KomaTemplateId)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  >
                    {Object.entries(templates).map(([id, meta]) => (
                      <option key={id} value={id}>
                        {id} ({meta.slot_count})
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Pages (1–64)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={pageCount}
                    onChange={(e) => setPageCount(Math.max(1, Math.min(64, Number(e.target.value) || 1)))}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Render Mode
                  </label>
                  <select
                    data-testid="new-project-render-mode"
                    value={newRenderMode}
                    onChange={(e) => setNewRenderMode(e.target.value as RenderMode)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  >
                    <option value="color">Full Color Comic</option>
                    <option value="bw_manga">B&amp;W Manga Ink</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Reading Direction
                  </label>
                  <select
                    data-testid="new-project-reading-direction"
                    value={newReadingDirection}
                    onChange={(e) => setNewReadingDirection(e.target.value as ReadingDirection)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  >
                    <option value="ltr">Left to Right (Western)</option>
                    <option value="rtl">Right to Left (Manga)</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                  Default Image Engine
                </label>
                <select
                  data-testid="new-project-image-engine"
                  value={newImageEngine}
                  onChange={(e) => {
                    setNewImageEngineTouched(true);
                    setNewImageEngine(e.target.value);
                  }}
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                >
                  {imageEngines.length === 0 ? (
                    <option value="blueprint-local">blueprint-local (blueprint)</option>
                  ) : (
                    imageEngines.map((eng) => (
                      <option key={eng.id} value={eng.id}>
                        {eng.name} ({eng.adapter})
                      </option>
                    ))
                  )}
                </select>
              </div>

              <label className="min-h-[40px] flex items-center gap-2.5 px-3 rounded-lg bg-[#181B22] border border-white/[0.08] cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeCovers}
                  onChange={(e) => setIncludeCovers(e.target.checked)}
                  className="accent-[#E5484D] w-4 h-4"
                />
                <span className="text-xs text-[#E6E8EC]">Include Front &amp; Back Covers</span>
              </label>

              <label className="min-h-[40px] flex items-center gap-2.5 px-3 rounded-lg bg-[#181B22] border border-white/[0.08] cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="new-project-telemetry-toggle"
                  checked={newTelemetryEnabled}
                  onChange={(e) => setNewTelemetryEnabled(e.target.checked)}
                  className="accent-[#E5484D] w-4 h-4"
                />
                <span className="text-xs text-[#E6E8EC]">Save project activity logs</span>
              </label>

              <div className="p-2.5 rounded-xl bg-[#181B22]/70 border border-white/[0.08] space-y-2">
                <div className="text-[11px] font-semibold text-[#E6E8EC]">Comic Typography</div>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Dialogue</label>
                    <select
                      data-testid="new-project-dialogue-font"
                      value={newDialogueFont}
                      onChange={(e) => setNewDialogueFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">SFX</label>
                    <select
                      data-testid="new-project-sfx-font"
                      value={newSfxFont}
                      onChange={(e) => setNewSfxFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Title / Header</label>
                    <select
                      data-testid="new-project-title-font"
                      value={newTitleFont}
                      onChange={(e) => setNewTitleFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2 px-2 py-1.5 rounded bg-[#0B0C0F] border border-white/[0.06] text-xs">
                  <span
                    className="text-[#E5484D] truncate"
                    style={{ fontFamily: cssFontFamilyFor(newTitleFont, fontOptions, "sans-serif") }}
                  >
                    ISSUE TITLE
                  </span>
                  <span
                    className="text-[#E6E8EC] truncate"
                    style={{ fontFamily: cssFontFamilyFor(newDialogueFont, fontOptions, "sans-serif") }}
                  >
                    &ldquo;Let&apos;s move!&rdquo;
                  </span>
                  <span
                    className="text-[#fd79a8] truncate"
                    style={{ fontFamily: cssFontFamilyFor(newSfxFont, fontOptions, "sans-serif") }}
                  >
                    KRAAK!
                  </span>
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-[#181B22]/70 border border-white/[0.08] space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="text-[11px] font-semibold text-[#E6E8EC]">
                    Panel Borders &amp; Color Cohesion
                  </div>
                  <label className="flex items-center gap-1.5 text-[11px] text-[#E6E8EC] cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="new-project-tone-harmonization"
                      checked={newToneHarmonization}
                      onChange={(e) => setNewToneHarmonization(e.target.checked)}
                      className="accent-[#E5484D] w-3.5 h-3.5"
                    />
                    <span>Tone harmonization</span>
                  </label>
                </div>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Header Accent</label>
                    <input
                      type="color"
                      data-testid="new-project-chrome-accent"
                      value={newPageChrome.header_accent_color}
                      onChange={(e) =>
                        setNewPageChrome((prev) => ({
                          ...prev,
                          header_accent_color: e.target.value,
                        }))
                      }
                      className="w-full h-[36px] px-1 py-0.5 rounded-lg bg-[#12141A] border border-white/[0.08] cursor-pointer"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Border Style</label>
                    <select
                      data-testid="new-project-chrome-border-style"
                      value={newPageChrome.border_style}
                      onChange={(e) =>
                        setNewPageChrome((prev) => ({
                          ...prev,
                          border_style: e.target.value as PageChromeBorderStyle,
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {BORDER_STYLE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor="new-chrome-print-finish" className="block text-[10px] text-[#8C93A3] mb-1">
                      Print Finish
                    </label>
                    <select
                      id="new-chrome-print-finish"
                      data-testid="new-project-chrome-print-finish"
                      value={newPageChrome.print_finish ?? "none"}
                      onChange={(e) =>
                        setNewPageChrome((prev) => ({
                          ...prev,
                          print_finish: e.target.value as PrintFinishMode,
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
                    >
                      {PRINT_FINISH_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Border Width</label>
                    <input
                      type="number"
                      min={1}
                      max={12}
                      data-testid="new-project-chrome-border-width"
                      value={newPageChrome.border_width}
                      onChange={(e) =>
                        setNewPageChrome((prev) => ({
                          ...prev,
                          border_width: Math.max(1, Math.min(12, Number(e.target.value) || 4)),
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    />
                  </div>
                </div>
              </div>

              <button
                type="submit"
                disabled={busy}
                data-testid="create-project-submit"
                className="w-full min-h-[44px] rounded-lg bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-50 text-white text-sm font-semibold cursor-pointer transition-colors"
              >
                {busy ? "Creating..." : "Create Project"}
              </button>
            </form>
          )}

          {tab === "edit" && activeProject && (
            <form onSubmit={handleSaveEdit} className="space-y-3">
              <div>
                <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                  Title
                </label>
                <input
                  type="text"
                  value={editTitle}
                  onChange={(e) => setEditTitle(e.target.value)}
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                />
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Subtitle
                  </label>
                  <input
                    type="text"
                    value={editSubtitle}
                    onChange={(e) => setEditSubtitle(e.target.value)}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Issue Badge
                  </label>
                  <input
                    type="text"
                    value={editIssueBadge}
                    onChange={(e) => setEditIssueBadge(e.target.value)}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Render Mode
                  </label>
                  <select
                    data-testid="edit-project-render-mode"
                    value={editRenderMode}
                    onChange={(e) => setEditRenderMode(e.target.value as RenderMode)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  >
                    <option value="color">Full Color Comic</option>
                    <option value="bw_manga">B&amp;W Manga Ink</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                    Reading Direction
                  </label>
                  <select
                    data-testid="edit-project-reading-direction"
                    value={editReadingDirection}
                    onChange={(e) => setEditReadingDirection(e.target.value as ReadingDirection)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                  >
                    <option value="ltr">Left to Right (Western)</option>
                    <option value="rtl">Right to Left (Manga)</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#8C93A3] mb-1">
                  Default Image Engine
                </label>
                <select
                  value={editImageEngine}
                  onChange={(e) => setEditImageEngine(e.target.value)}
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                >
                  {imageEngines.map((eng) => (
                    <option key={eng.id} value={eng.id}>
                      {eng.name} ({eng.adapter})
                    </option>
                  ))}
                </select>
              </div>
              <label className="min-h-[40px] flex items-center gap-2.5 px-3 rounded-lg bg-[#181B22] border border-white/[0.08] cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="edit-project-telemetry-toggle"
                  checked={editTelemetryEnabled}
                  onChange={(e) => setEditTelemetryEnabled(e.target.checked)}
                  className="accent-[#E5484D] w-4 h-4"
                />
                <span className="text-xs text-[#E6E8EC]">Save project activity logs</span>
              </label>

              <div className="p-2.5 rounded-xl bg-[#181B22]/70 border border-white/[0.08] space-y-2">
                <div className="text-[11px] font-semibold text-[#E6E8EC]">Comic Typography</div>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Dialogue</label>
                    <select
                      data-testid="edit-project-dialogue-font"
                      value={editDialogueFont}
                      onChange={(e) => setEditDialogueFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">SFX</label>
                    <select
                      data-testid="edit-project-sfx-font"
                      value={editSfxFont}
                      onChange={(e) => setEditSfxFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Title / Header</label>
                    <select
                      data-testid="edit-project-title-font"
                      value={editTitleFont}
                      onChange={(e) => setEditTitleFont(e.target.value)}
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {fontOptions.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2 px-2 py-1.5 rounded bg-[#0B0C0F] border border-white/[0.06] text-xs">
                  <span
                    className="text-[#E5484D] truncate"
                    style={{ fontFamily: cssFontFamilyFor(editTitleFont, fontOptions, "sans-serif") }}
                  >
                    {editTitle || "ISSUE TITLE"}
                  </span>
                  <span
                    className="text-[#E6E8EC] truncate"
                    style={{ fontFamily: cssFontFamilyFor(editDialogueFont, fontOptions, "sans-serif") }}
                  >
                    &ldquo;Watch closely!&rdquo;
                  </span>
                  <span
                    className="text-[#fd79a8] truncate"
                    style={{ fontFamily: cssFontFamilyFor(editSfxFont, fontOptions, "sans-serif") }}
                  >
                    KRAAK!
                  </span>
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-[#181B22]/70 border border-white/[0.08] space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="text-[11px] font-semibold text-[#E6E8EC]">
                    Genre Style Preset &amp; Panel Borders
                  </div>
                  <label className="flex items-center gap-1.5 text-[11px] text-[#E6E8EC] cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="edit-project-tone-harmonization"
                      checked={editToneHarmonization}
                      onChange={(e) => setEditToneHarmonization(e.target.checked)}
                      className="accent-[#E5484D] w-3.5 h-3.5"
                    />
                    <span>Tone harmonization</span>
                  </label>
                </div>
                <div>
                  <label className="block text-[10px] text-[#8C93A3] mb-1">Style Preset</label>
                  <select
                    data-testid="edit-project-style-preset"
                    value={editStylePreset}
                    onChange={(e) => applyPresetToEdit(e.target.value)}
                    className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  >
                    <option value="">Custom / Manual</option>
                    {stylePresets.map((preset) => (
                      <option key={preset.id} value={preset.id}>
                        {preset.label}
                      </option>
                    ))}
                  </select>
                  {activeEditPresetInfo && (
                    <p className="mt-1 text-[10px] text-[#8C93A3]">
                      {activeEditPresetInfo.description}
                    </p>
                  )}
                  <div className="mt-2">
                    <StylePresetGallery
                      presets={stylePresets}
                      selectedId={editStylePreset}
                      onSelect={applyPresetToEdit}
                      compact
                    />
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Header Accent</label>
                    <input
                      type="color"
                      data-testid="edit-project-chrome-accent"
                      value={editPageChrome.header_accent_color}
                      onChange={(e) =>
                        setEditPageChrome((prev) => ({
                          ...prev,
                          header_accent_color: e.target.value,
                        }))
                      }
                      className="w-full h-[36px] px-1 py-0.5 rounded-lg bg-[#12141A] border border-white/[0.08] cursor-pointer"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Border Style</label>
                    <select
                      data-testid="edit-project-chrome-border-style"
                      value={editPageChrome.border_style}
                      onChange={(e) =>
                        setEditPageChrome((prev) => ({
                          ...prev,
                          border_style: e.target.value as PageChromeBorderStyle,
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      {BORDER_STYLE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor="edit-chrome-print-finish" className="block text-[10px] text-[#8C93A3] mb-1">
                      Print Finish
                    </label>
                    <select
                      id="edit-chrome-print-finish"
                      data-testid="edit-project-chrome-print-finish"
                      value={editPageChrome.print_finish ?? "none"}
                      onChange={(e) =>
                        setEditPageChrome((prev) => ({
                          ...prev,
                          print_finish: e.target.value as PrintFinishMode,
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
                    >
                      {PRINT_FINISH_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[10px] text-[#8C93A3] mb-1">Border Width</label>
                    <input
                      type="number"
                      min={1}
                      max={12}
                      data-testid="edit-project-chrome-border-width"
                      value={editPageChrome.border_width}
                      onChange={(e) =>
                        setEditPageChrome((prev) => ({
                          ...prev,
                          border_width: Math.max(1, Math.min(12, Number(e.target.value) || 4)),
                        }))
                      }
                      className="w-full min-h-[36px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    />
                  </div>
                </div>
              </div>

              <button
                type="submit"
                disabled={busy}
                className="w-full min-h-[44px] rounded-lg bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-50 text-white text-sm font-semibold cursor-pointer transition-colors"
              >
                {busy ? "Saving..." : "Save Project Metadata"}
              </button>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}

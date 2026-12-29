import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { StylePresetGallery } from "../components/StylePresetGallery";
import { TemplateMiniPreview } from "../components/TemplateMiniPreview";
import { KeyboardShortcutsModal } from "../components/KeyboardShortcutsModal";
import { DEFAULT_STYLE_PRESETS } from "../components/ProjectModal";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import { CastBibleModal } from "../components/CastBibleModal";
import { B5Canvas } from "../components/B5Canvas";
import type { KomaTemplateMeta, PlaybackBeat, ProjectState } from "../types/api";

const SAMPLE_TEMPLATE_META: KomaTemplateMeta = {
  description: "Full-bleed single splash with floating inset",
  is_cover: false,
  cover_role: null,
  slot_count: 2,
  inset_slots: ["s2"],
  slots: [
    {
      slot_id: "s1",
      role: "main",
      bbox: [32, 68, 1248, 1784],
      polygon: [
        [32, 68],
        [1248, 68],
        [1248, 1784],
        [32, 1784],
      ],
      is_inset: false,
      native_size: [1024, 1440],
    },
    {
      slot_id: "s2",
      role: "inset",
      bbox: [820, 1200, 1210, 1740],
      polygon: [
        [820, 1200],
        [1210, 1200],
        [1210, 1740],
        [820, 1740],
      ],
      is_inset: true,
      native_size: [768, 896],
    },
  ],
};

function makeMinimalProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "wave7-test",
    title: "Wave 7 Test",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    cast: {
      ren: {
        id: "ren",
        name: "Ren",
        canonical_hair_lock: "spiky indigo hair",
        negative_hair_bans: [],
        default_wardrobe: "haori cloak",
        accessories: "katana",
        voice_description: "calm baritone",
        voice_id: "am_michael",
        voice_speed: 1.05,
        lora_name: null,
        lora_strength: 0,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    pages: [
      {
        page_number: 1,
        template_id: "full_bleed_splash_1panel",
        scene_header: "Scene 1",
        cover_meta: null,
        composite_path: null,
        slots: {
          s1: {
            slot_id: "s1",
            panel_id: "p1_s1",
            panel_type: "character",
            shot_scale: "wide_shot",
            chunks: ["a", "b", "c", "d"],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.7,
            crop_center: [0.5, 0.5],
            approval_state: "draft",
            locked: false,
            active_render_id: null,
            renders: [],
            balloons: [],
            captions: [],
            sfx: [
              {
                id: "sfx1",
                text: "BOOM!",
                position: "top_left",
                coords: [0.3, 0.3],
                color: "#FF6B4A",
                outline_color: "#10131A",
                angle: -18,
                sfx_style: "impact_burst",
                scale: 1.25,
              },
            ],
            seed: null,
            engine_id: null,
            model: null,
            sampler: null,
            steps: null,
            cfg_scale: null,
            clip_skip: null,
            shift: null,
          },
        },
        snapshots: [],
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-28T00:00:00Z",
    updated_at: "2026-12-28T00:00:00Z",
  };
}

describe("Wave 7 UI/UX components", () => {
  it("renders all 31 style presets in StylePresetGallery keeping #F4F5F8 gutter invariant", () => {
    expect(DEFAULT_STYLE_PRESETS).toHaveLength(31);
    for (const preset of DEFAULT_STYLE_PRESETS) {
      expect(preset.page_chrome.gutter_color.toUpperCase()).toBe("#F4F5F8");
    }
    const html = renderToStaticMarkup(
      <StylePresetGallery
        presets={DEFAULT_STYLE_PRESETS}
        selectedId="art_nouveau_mucha"
        onSelect={() => {}}
      />
    );
    expect(html).toContain('data-testid="style-preset-gallery"');
    expect(html).toContain('data-testid="style-card-ligne_claire_euro"');
    expect(html).toContain('data-testid="style-card-ukiyoe_woodblock"');
    expect(html).toContain('data-testid="style-card-sumie_brush_scroll"');
    expect(html).toContain('data-testid="style-card-art_nouveau_mucha"');
    expect(html).toContain('data-testid="style-card-pixel_art_16bit"');
    expect(html).toContain('data-testid="style-card-papercut_diorama"');
    expect(html).toContain('data-testid="style-card-stained_glass_gothic"');
    expect(html).toContain('data-testid="style-card-blueprint_cyber_manual"');
    expect(html).toContain('data-testid="style-filter-bw_manga"');
    expect(html).toContain("Auto-LoRA");
    expect(html).toContain("RTL");
  });

  it("renders proportional SVG TemplateMiniPreview with highlighted inset stroke", () => {
    const html = renderToStaticMarkup(
      <TemplateMiniPreview
        meta={SAMPLE_TEMPLATE_META}
        templateId="full_bleed_splash_1panel"
        active
      />
    );
    expect(html).toContain('data-testid="template-mini-preview-full_bleed_splash_1panel"');
    expect(html).toContain('viewBox="0 0 1280 1816"');
    expect(html).toContain('role="img"');
    expect(html).toContain('stroke="#F59E0B"');
  });

  it("renders KeyboardShortcutsModal using native <dialog> element", () => {
    const html = renderToStaticMarkup(
      <KeyboardShortcutsModal open onClose={() => {}} />
    );
    expect(html).toContain("<dialog");
    expect(html).toContain('data-testid="keyboard-shortcuts-modal"');
    expect(html).toContain("Keyboard Shortcuts");
    expect(html).toContain("Watch Mode");
    expect(html).toContain("Cast Bible");
  });

  it("renders 3-channel mixer, timeline scrubber, kinetic SFX, and Export Audio Drama button in ComicPlayerModal", () => {
    const beats: PlaybackBeat[] = [
      {
        beat_id: "b1",
        kind: "balloon",
        page_number: 1,
        template_id: "full_bleed_splash_1panel",
        is_cover: false,
        cover_role: null,
        slot_id: "s1",
        panel_id: "p1_s1",
        speaker: "Ren",
        cast_id: "ren",
        style: "speech",
        text: "Watch the bridge!",
        voice_instruct: "clear",
        cache_key: "k1",
        cached: false,
        audio_url: null,
        duration_sec: 1.5,
        panel_bbox: [0, 0, 1, 1],
        item_coords: null,
        pan: -0.45,
        page_image_url: null,
        panel_image_url: null,
      },
      {
        beat_id: "b2",
        kind: "sfx",
        page_number: 1,
        template_id: "full_bleed_splash_1panel",
        is_cover: false,
        cover_role: null,
        slot_id: "s1",
        panel_id: "p1_s1",
        speaker: "SFX",
        cast_id: null,
        style: "speech",
        text: "KABOOM!",
        sfx_text: "KABOOM!",
        voice_instruct: "",
        cache_key: "k2",
        cached: false,
        audio_url: null,
        duration_sec: 1.0,
        panel_bbox: [0, 0, 1, 1],
        item_coords: null,
        pan: -0.45,
        page_image_url: null,
        panel_image_url: null,
      },
    ];
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open
        onClose={() => {}}
        project={makeMinimalProject()}
        cacheBust={1}
        pdfUrl="/test.pdf"
        initialBeats={beats}
      />
    );
    expect(html).toContain('data-testid="player-channel-mixer"');
    expect(html).toContain('data-testid="mixer-voice-gain"');
    expect(html).toContain('data-testid="mixer-sfx-gain"');
    expect(html).toContain('data-testid="mixer-ambient-gain"');
    expect(html).toContain('data-testid="mixer-reverb-amount"');
    expect(html).toContain('data-testid="mixer-spatial-stereo"');
    expect(html).toContain('data-testid="mixer-pan-indicator"');
    expect(html).toContain('data-testid="export-audio-drama-btn"');
    expect(html).toContain('data-testid="watch-timeline-scrubber"');
    expect(html).toContain("Export Audio Drama (.wav)");
    expect(html).toContain('data-testid="motion-comic-export-section"');
    expect(html).toContain('data-testid="video-aspect-landscape"');
    expect(html).toContain('data-testid="video-aspect-portrait"');
    expect(html).toContain('data-testid="video-aspect-square"');
    expect(html).toContain('data-testid="video-burn-subtitles"');
    expect(html).toContain('data-testid="export-motion-comic-btn"');
    expect(html).toContain("Export Motion Comic (.mp4)");
  });

  it("renders Voice ID input and Voice Speed slider in CastBibleModal", () => {
    const html = renderToStaticMarkup(
      <CastBibleModal
        open
        onClose={() => {}}
        project={makeMinimalProject()}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(html).toContain('data-testid="cast-voice-id-ren"');
    expect(html).toContain('data-testid="cast-voice-speed-ren"');
    expect(html).toContain('value="am_michael"');
    expect(html).toContain("1.05×");
  });

  it("renders SFX style, angle, and scale controls and live CSS transform in B5Canvas letter mode", () => {
    const proj = makeMinimalProject();
    const html = renderToStaticMarkup(
      <B5Canvas
        slug={proj.slug}
        page={proj.pages[0]}
        templateMeta={SAMPLE_TEMPLATE_META}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId={null}
        cacheBust={1}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(html).toContain('data-testid="letter-sfx-0"');
    expect(html).toContain("rotate(-18deg)");
    expect(html).toContain("scale(1.25)");
  });
});

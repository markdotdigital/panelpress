import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { clamp, resizeNormRect } from "../utils/geometry";
import { SlotSheet } from "../components/SlotSheet";
import { CastBibleModal } from "../components/CastBibleModal";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import type { ProjectState, Slot } from "../types/api";

function makeSlot(): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Hero on rooftop", "", "", ""],
    negative_prompt: "",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.35],
    seed: null,
    engine_id: null,
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
    approval_state: "draft",
    locked: false,
    active_render_id: null,
    renders: [],
    balloons: [],
    captions: [],
    sfx: [],
  };
}

function makeProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "adv-ui-test",
    title: "ADVERSARIAL UI TEST",
    subtitle: "Issue #01",
    issue_badge: "ISSUE #01",
    synopsis: "Testing adversarial UI invariants.",
    chat_history: [],
    autonomy_level: 2,
    writing_pacing: "co_write",
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    default_tts_engine_id: "local-kokoro",
    cast: {
      hero: {
        id: "hero",
        name: "Kira",
        canonical_hair_lock: "black bob",
        palette_locks: [],
        negative_hair_bans: [],
        default_wardrobe: "coat",
        accessories: "",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
        wardrobe_states: {},
      },
      rival: {
        id: "rival",
        name: "Vex",
        canonical_hair_lock: "silver hair",
        palette_locks: [],
        negative_hair_bans: [],
        default_wardrobe: "jacket",
        accessories: "",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
        wardrobe_states: {},
      },
    },
    locations: {},
    chapter_outline: [],
    continuity: {
      current_time_of_day: "night",
      weather: "clear",
      active_location_id: null,
      character_states: {},
      plot_facts: [],
      last_updated_page: 1,
    },
    pages: [
      {
        page_number: 1,
        template_id: "front_cover_hero",
        scene_header: "Cover",
        cover_meta: null,
        composite_path: null,
        critic_report: null,
        snapshots: [],
        slots: { s1: makeSlot() },
      },
      {
        page_number: 2,
        template_id: "establishing_5panel",
        scene_header: "Page 2",
        cover_meta: null,
        composite_path: null,
        critic_report: null,
        snapshots: [],
        slots: { s1: makeSlot() },
      },
    ],
    render_mode: "color",
    reading_direction: "rtl",
    dialogue_font: "comic_neue",
    sfx_font: "bangers",
    title_font: "bangers",
    pdf_path: null,
    continuity_sheet_path: null,
    narrator_voice_description: "",
    created_at: "2026-12-29T15:00:00Z",
    updated_at: "2026-12-29T15:00:00Z",
  };
}

describe("Wave 16 Adversarial Frontend Invariants", () => {
  it("keeps clamp finite and resizeNormRect strictly inside [0.0, 1.0] near bottom-right corner", () => {
    expect(Number.isFinite(clamp(Number.NaN, 0, 1))).toBe(true);
    expect(clamp(Number.POSITIVE_INFINITY, 0, 1)).toBe(0);
    expect(clamp(0.5, 0.8, 0.2)).toBe(0.5);

    const resized = resizeNormRect([0.92, 0.94, 1.0, 1.0], "se", 0.25, 0.25, 0.12, 0.08);
    expect(resized[0]).toBeGreaterThanOrEqual(0);
    expect(resized[1]).toBeGreaterThanOrEqual(0);
    expect(resized[2]).toBeLessThanOrEqual(1);
    expect(resized[3]).toBeLessThanOrEqual(1);

    const resizedNw = resizeNormRect([0.0, 0.0, 0.06, 0.05], "nw", -0.2, -0.2, 0.12, 0.08);
    expect(resizedNw[0]).toBeGreaterThanOrEqual(0);
    expect(resizedNw[1]).toBeGreaterThanOrEqual(0);
    expect(resizedNw[2]).toBeLessThanOrEqual(1);
    expect(resizedNw[3]).toBeLessThanOrEqual(1);
  });

  it("renders SlotSheet cleanly with null slot (no Rules of Hooks violation)", () => {
    const htmlNull = renderToStaticMarkup(
      <SlotSheet
        slug="adv-ui-test"
        pageNumber={1}
        slot={null}
        slotRole="anchor"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        onClose={vi.fn()}
        onSaveSlot={vi.fn()}
        onToggleLock={vi.fn()}
        onRenderSlot={vi.fn()}
        onRecenterCrop={vi.fn()}
      />
    );
    expect(htmlNull).toBe("");
  });

  it("renders exactly one unique panelpress-tts-voice-ids datalist with 2+ cast members", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        onSaveCast={vi.fn()}
        onGenerateCastSheet={vi.fn()}
        onRemoveCastSheet={vi.fn()}
      />
    );
    const matches = html.match(/id="panelpress-tts-voice-ids"/g) ?? [];
    expect(matches.length).toBe(1);
  });

  it("suppresses missing-clips banner in passive spread reader mode so spreads are unobstructed", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        initialPageNumber={2}
        initialViewMode="spread"
        pdfUrl="/api/projects/adv-ui-test/files/exports/adv-ui-test_tankobon.pdf"
      />
    );
    expect(html).not.toContain('data-testid="player-missing-clips-banner"');
  });
});

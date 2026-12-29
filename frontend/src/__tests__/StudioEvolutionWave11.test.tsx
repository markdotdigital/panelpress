import { afterEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { autoPolishPage } from "../api/client";
import { StylePresetGallery } from "../components/StylePresetGallery";
import { DEFAULT_STYLE_PRESETS } from "../components/ProjectModal";
import { SlotSheet } from "../components/SlotSheet";
import { CastBibleModal } from "../components/CastBibleModal";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import type { EngineEntry, PlaybackBeat, ProjectState, Slot } from "../types/api";

const MOCK_ENGINES: EngineEntry[] = [
  {
    id: "local-drawthings",
    name: "Local Draw Things",
    role: "image",
    adapter: "draw_things_grpc",
    enabled: true,
    endpoint: "127.0.0.1:7859",
    secret_env: null,
    api_key_env: null,
    default_model: "playground_v2.5_q6p_q8p.ckpt",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "local-drawthings",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      url: "grpc+tls://127.0.0.1:7859",
      protocol: "grpc",
      active_model: "playground_v2.5_q6p_q8p.ckpt",
      models: ["playground_v2.5_q6p_q8p.ckpt", "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt"],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      samplers: ["DPM++ 2M Karras", "Euler A Trailing"],
      headroom: null,
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      shared_secret_missing: false,
      wedged: false,
      error: null,
      details: {},
      probed_at: "2026-12-29T00:00:00Z",
    },
    approval: null,
    active_render: null,
    requires_human_approval: false,
  },
  {
    id: "local-tts",
    name: "Local Voice Clone TTS",
    role: "tts",
    adapter: "qwen3_tts",
    enabled: true,
    endpoint: "http://127.0.0.1:5050/v1",
    secret_env: null,
    api_key_env: null,
    default_model: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "local-tts",
      adapter: "qwen3_tts",
      status: "online",
      online: true,
      url: "http://127.0.0.1:5050/v1",
      protocol: "http",
      active_model: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
      models: ["Qwen/Qwen3-TTS-12Hz-1.7B-Base"],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      samplers: [],
      headroom: null,
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      shared_secret_missing: false,
      wedged: false,
      error: null,
      details: {},
      probed_at: "2026-12-29T00:00:00Z",
    },
    approval: null,
    active_render: null,
    requires_human_approval: false,
  },
];

function makeSlot(panelId = "p1_s1"): Slot {
  return {
    slot_id: "s1",
    panel_id: panelId,
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["detective under golden deco chandelier", "tuxedo", "warm brass rim light", "art deco ink"],
    negative_prompt: "blurry",
    character_profile_ids: ["marlowe"],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    loras: [
      { file: "smiling_slider_lora_f16.ckpt", weight: 1.2, mode: "all" },
      { file: "hyper_sdxl_8_step_lora_f16.ckpt", weight: 0.8, mode: "all" },
    ],
    crop_center: [0.5, 0.5],
    approval_state: "draft",
    locked: false,
    active_render_id: null,
    renders: [],
    balloons: [
      {
        id: "b1",
        speaker: "Marlowe",
        text: "The brass key was never missing.",
        style: "speech",
        position: "top_left",
        coords: null,
        lock_coords: false,
        tail_target: null,
      },
    ],
    captions: [],
    sfx: [],
    seed: null,
    engine_id: null,
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
  };
}

function makeProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "wave11-ui-smoke",
    title: "Gilded Nocturne",
    subtitle: "Issue #11",
    issue_badge: "ISSUE #11",
    synopsis: "",
    style_preset: "art_deco_gilded_noir",
    dialogue_font: "acme",
    sfx_font: "bangers",
    title_font: "acme",
    render_mode: "color",
    reading_direction: "ltr",
    page_chrome: {
      header_accent_color: "#EAB308",
      header_bg_color: "#0F1116",
      border_color: "#181920",
      gutter_color: "#F4F5F8",
      border_width: 4,
      border_style: "art_deco_gilded",
      print_finish: "gold_foil_emboss",
    },
    default_image_engine_id: "local-drawthings",
    default_writer_engine_id: null,
    default_tts_engine_id: "local-tts",
    autonomy_level: 2,
    cast: {
      marlowe: {
        id: "marlowe",
        name: "Marlowe",
        canonical_hair_lock: "slick dark hair",
        palette_locks: ["gold", "obsidian"],
        default_wardrobe: "1920s evening tuxedo",
        accessories: "brass monocle",
        negative_hair_bans: [],
        voice_description: "Deep Art Deco noir baritone",
        voice_id: "am_onyx",
        voice_speed: 0.95,
        voice_engine_id: "local-tts",
        voice_exaggeration: 0.65,
        voice_cfg_weight: 0.5,
        voice_ref_audio_path: "audio/voice_refs/marlowe_ref.wav",
        voice_ref_text: "Meet me beneath the gilded clocktower at midnight.",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    locations: {},
    pages: [
      {
        page_number: 1,
        template_id: "golden_spiral_5panel",
        scene_header: "GRAND LOBBY",
        cover_meta: null,
        composite_path: "pages/page_001.png",
        slots: { s1: makeSlot("p1_s1") },
        snapshots: [],
      },
      {
        page_number: 2,
        template_id: "cinematic_flashback_4panel",
        scene_header: "MIDNIGHT VAULT",
        cover_meta: null,
        composite_path: "pages/page_002.png",
        slots: { s1: makeSlot("p2_s1") },
        snapshots: [],
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-29T00:00:00Z",
    updated_at: "2026-12-29T00:00:00Z",
  };
}

describe("Wave 11 Studio UI/UX upgrades", () => {
  it("renders all 29 style presets including art_deco_gilded_noir and chiaroscuro_charcoal_sketch", () => {
    expect(DEFAULT_STYLE_PRESETS).toHaveLength(29);
    for (const p of DEFAULT_STYLE_PRESETS) {
      expect(p.page_chrome.gutter_color.toUpperCase()).toBe("#F4F5F8");
    }
    const html = renderToStaticMarkup(
      <StylePresetGallery
        presets={DEFAULT_STYLE_PRESETS}
        selectedId="art_deco_gilded_noir"
        onSelect={vi.fn()}
      />
    );
    expect(html).toContain("Gilded Art Deco Noir");
    expect(html).toContain("Charcoal &amp; Chalk Sketchbook");
    expect(html).toContain("gold foil emboss");
    expect(html).toContain("charcoal vellum");
  });

  it("renders SDXL Expression & Speed Sliders inside SlotSheet with active smile/hyper states", () => {
    const proj = makeProject();
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={proj.slug}
        pageNumber={1}
        slot={proj.pages[0].slots.s1}
        slotRole="top_spiral_anchor"
        engines={MOCK_ENGINES}
        defaultImageEngineId="local-drawthings"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        initialAdvancedOpen={true}
        project={proj}
        onClose={vi.fn()}
        onSaveSlot={vi.fn()}
        onToggleLock={vi.fn()}
        onRenderSlot={vi.fn()}
        onRecenterCrop={vi.fn()}
      />
    );
    expect(html).toContain('data-testid="slot-expression-sliders"');
    expect(html).toContain('data-testid="slot-expr-smile"');
    expect(html).toContain('data-testid="slot-expr-surprise"');
    expect(html).toContain('data-testid="slot-expr-age"');
    expect(html).toContain('data-testid="slot-toggle-fix-hands"');
    expect(html).toContain('data-testid="slot-toggle-hyper-8step"');
    expect(html).toContain("+1.2");
  });

  it("renders CastBibleModal Zero-Shot Voice Clone Reference Clip panel with audio preview & transcript", () => {
    const proj = makeProject();
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={vi.fn()}
        project={proj}
        engines={MOCK_ENGINES}
        cacheBust={1}
        onSaveCast={vi.fn()}
        onGenerateCastSheet={vi.fn()}
        onRemoveCastSheet={vi.fn()}
      />
    );
    expect(html).toContain('data-testid="cast-voice-ref-panel-marlowe"');
    expect(html).toContain('data-testid="cast-voice-ref-input-marlowe"');
    expect(html).toContain('data-testid="cast-voice-ref-player-marlowe"');
    expect(html).toContain('data-testid="cast-voice-ref-delete-marlowe"');
    expect(html).toContain('data-testid="cast-voice-ref-text-marlowe"');
    expect(html).toContain("marlowe_ref.wav");
  });

  it("renders ComicPlayerModal Export Scope selector on multi-page issues", () => {
    const proj = makeProject();
    const beat: PlaybackBeat = {
      beat_id: "b_0001",
      kind: "balloon",
      page_number: 1,
      template_id: "golden_spiral_5panel",
      is_cover: false,
      cover_role: null,
      slot_id: "s1",
      panel_id: "p1_s1",
      speaker: "Marlowe",
      cast_id: "marlowe",
      style: "speech",
      text: "The brass key was never missing.",
      voice_instruct: "Deep Art Deco noir baritone",
      cache_key: "k1",
      audio_url: null,
      duration_sec: 2.0,
      cached: false,
      panel_bbox: [0.025, 0.037, 0.975, 0.528],
      item_coords: null,
      page_image_url: "/api/projects/wave11-ui-smoke/files/pages/page_001.png",
      panel_image_url: null,
    };
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={proj}
        engines={MOCK_ENGINES}
        cacheBust={1}
        pdfUrl="/api/projects/wave11-ui-smoke/files/exports/out.pdf"
        initialBeats={[beat]}
      />
    );
    expect(html).toContain('data-testid="video-scope-all"');
    expect(html).toContain('data-testid="video-scope-current"');
    expect(html).toContain("All (2p)");
    expect(html).toContain("Page 1");
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("sends canonical heal_ocr_baked_text field in autoPolishPage client call", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: true, status: "running", job_id: "pjob_123" }), {
        status: 202,
        headers: { "Content-Type": "application/json" },
      })
    );
    const res = await autoPolishPage("demo-slug", 2, {
      use_vlm: false,
      heal_ocr_baked_text: true,
      save_snapshot: true,
      async_mode: true,
    });
    expect(res.job_id).toBe("pjob_123");
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [, init] = fetchSpy.mock.calls[0];
    const parsed = JSON.parse(String((init as RequestInit)?.body ?? "{}"));
    expect(parsed.heal_ocr_baked_text).toBe(true);
    expect(parsed.async_mode).toBe(true);
    expect("heal_ocr_text" in parsed).toBe(false);
  });
});

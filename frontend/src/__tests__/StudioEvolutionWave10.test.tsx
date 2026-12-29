import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CastBibleModal } from "../components/CastBibleModal";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import { DEFAULT_STYLE_PRESETS } from "../components/ProjectModal";
import { SlotSheet } from "../components/SlotSheet";
import { StylePresetGallery } from "../components/StylePresetGallery";
import { StyleShootoutModal } from "../components/StyleShootoutModal";
import type { EngineEntry, PlaybackBeat, ProjectState, Slot } from "../types/api";

function makeSlot(): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Knight in cathedral", "amber cloak", "backlit stained glass", "gothic mosaic"],
    negative_prompt: "",
    character_profile_ids: ["ren"],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.35],
    approval_state: "draft",
    locked: false,
    active_render_id: null,
    renders: [],
    balloons: [],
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
    slug: "wave10-ui",
    title: "Wave 10 Studio",
    subtitle: "Overnight Evolution",
    issue_badge: "SHOWCASE #07",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    cast: {
      ren: {
        id: "ren",
        name: "Seraphina",
        canonical_hair_lock: "silver braid",
        negative_hair_bans: [],
        default_wardrobe: "velvet mantle",
        accessories: "brass key",
        voice_description: "commanding dramatic alto",
        voice_id: "af_heart",
        voice_speed: 1.0,
        voice_engine_id: "local-chatterbox",
        voice_exaggeration: 1.15,
        voice_cfg_weight: 0.4,
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    pages: [
      {
        page_number: 1,
        template_id: "dramatic_reveal_triptych_3panel",
        scene_header: "THE ROSE WINDOW",
        cover_meta: null,
        composite_path: null,
        slots: { s1: makeSlot() },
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

const SAMPLE_ENGINES: EngineEntry[] = [
  {
    id: "local-chatterbox",
    name: "Local Chatterbox TTS",
    role: "tts",
    adapter: "openai_tts",
    enabled: true,
    endpoint: "http://127.0.0.1:5050/v1",
    secret_env: null,
    api_key_env: null,
    default_model: "chatterbox",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "local-chatterbox",
      adapter: "openai_tts",
      status: "online",
      online: true,
      url: "http://127.0.0.1:5050/v1",
      protocol: "http",
      active_model: "chatterbox",
      models: ["chatterbox"],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      samplers: [],
      headroom: null,
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      shared_secret_missing: false,
      secret_env: null,
      secret_configured: true,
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
    id: "local-kokoro",
    name: "Local Kokoro TTS",
    role: "tts",
    adapter: "openai_tts",
    enabled: true,
    endpoint: "http://127.0.0.1:5050/v1",
    secret_env: null,
    api_key_env: null,
    default_model: "kokoro",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "local-kokoro",
      adapter: "openai_tts",
      status: "online",
      online: true,
      url: "http://127.0.0.1:5050/v1",
      protocol: "http",
      active_model: "kokoro",
      models: ["kokoro"],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      samplers: [],
      headroom: null,
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      shared_secret_missing: false,
      secret_env: null,
      secret_configured: true,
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

describe("Wave 10 Studio UI/UX upgrades", () => {
  it("renders 29 style presets including woodcut_linocut_noir & claymation_stopmotion", () => {
    expect(DEFAULT_STYLE_PRESETS).toHaveLength(29);
    const html = renderToStaticMarkup(
      <StylePresetGallery
        presets={DEFAULT_STYLE_PRESETS}
        selectedId="woodcut_linocut_noir"
        onSelect={() => {}}
      />
    );
    expect(html).toContain("style-card-woodcut_linocut_noir");
    expect(html).toContain("style-card-claymation_stopmotion");
    expect(html).toContain("woodcut relief");
    expect(html).toContain("miniature tiltshift");
  });

  it("renders StyleShootoutModal with native <dialog>, closedby, currentStylePreset, and filters out video checkpoints", () => {
    const html = renderToStaticMarkup(
      <StyleShootoutModal
        open={true}
        onClose={() => {}}
        slug="wave10-ui"
        pageNumber={1}
        slot={makeSlot()}
        currentStylePreset="woodcut_linocut_noir"
        installedModels={[
          {
            file: "wan_2.2_video_q8p.ckpt",
            name: "Wan 2.2 Video",
            family: "wan",
            media_type: "video",
            installed: true,
            loaded: false,
            source: "installed",
            asset_kind: "checkpoint",
          },
          {
            file: "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt",
            name: "DreamShaper XL v2.1 Turbo",
            family: "sdxl",
            media_type: "image",
            installed: true,
            loaded: false,
            source: "installed",
            asset_kind: "checkpoint",
          },
          {
            file: "anima_turbo_1.0_q8p.ckpt",
            name: "Anima Turbo 1.0",
            family: "anima",
            media_type: "image",
            installed: true,
            loaded: false,
            source: "installed",
            asset_kind: "checkpoint",
          },
        ]}
        onPromoted={() => {}}
      />
    );
    expect(html).toContain("<dialog");
    expect(html).toContain('data-testid="style-shootout-modal"');
    expect(html).toContain('closedby="any"');
    expect(html).not.toContain('role="dialog"');
    expect(html).not.toContain("aria-modal");
    expect(html).toContain("shootout-run-btn");
    expect(html).toContain("dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt");
    expect(html).not.toContain("wan_2.2_video_q8p.ckpt");
    expect(html).toContain('value="woodcut_linocut_noir" selected=""');
  });

  it("renders A/B Style & Model Shootout Lab button inside SlotSheet", () => {
    const proj = makeProject();
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={proj.slug}
        pageNumber={1}
        slot={proj.pages[0].slots.s1}
        slotRole="left_tension_lead"
        engines={SAMPLE_ENGINES}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={proj}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
      />
    );
    expect(html).toContain('data-testid="slot-open-shootout-btn"');
    expect(html).toContain("A/B Style &amp; Model Shootout Lab");
  });

  it("renders CastBibleModal per-character TTS engine, exaggeration, and cfg_weight controls", () => {
    const proj = makeProject();
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={proj}
        engines={SAMPLE_ENGINES}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(html).toContain('data-testid="cast-voice-engine-ren"');
    expect(html).toContain("Local Chatterbox TTS");
    expect(html).toContain('data-testid="cast-voice-exaggeration-ren"');
    expect(html).toContain('data-testid="cast-voice-cfg-ren"');
  });

  it("renders Animated title-card intro toggle in ComicPlayerModal", () => {
    const proj = makeProject();
    const beat: PlaybackBeat = {
      beat_id: "b_0001",
      kind: "balloon",
      page_number: 1,
      template_id: "dramatic_reveal_triptych_3panel",
      is_cover: false,
      cover_role: null,
      slot_id: "s1",
      panel_id: "p1_s1",
      speaker: "Seraphina",
      cast_id: "ren",
      style: "speech",
      text: "Hold the stained glass nave!",
      voice_instruct: "commanding",
      cache_key: "k1",
      cached: false,
      audio_url: null,
      duration_sec: 2.0,
      panel_bbox: [0, 0, 1, 1],
      item_coords: null,
      page_image_url: null,
      panel_image_url: null,
    };
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={() => {}}
        project={proj}
        engines={SAMPLE_ENGINES}
        initialBeats={[beat]}
        pdfUrl="/api/projects/wave10-ui/files/exports/wave10-ui.pdf"
        cacheBust={1}
      />
    );
    expect(html).toContain('data-testid="video-title-card"');
    expect(html).toContain("Animated title-card intro");
  });
});

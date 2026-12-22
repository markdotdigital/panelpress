import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import type { EngineEntry, KomaTemplateMeta, Page, ProjectState, Slot } from "../types/api";
import type { OnboardingProbeResponse } from "../api/client";
import {
  computeBalloonTailPolygon,
  invertMaskImageData,
  nudgeNormPoint,
  nudgeNormRect,
  resizeNormRect,
} from "../utils/geometry";
import { isNonImageModelName, resolveEngineImageModel } from "../utils/slice3";
import { B5Canvas } from "./B5Canvas";
import { CanvasToolbar } from "./CanvasToolbar";
import { EnginesDrawer, resolveAdapterSelectionDefaults } from "./EnginesDrawer";
import { OnboardingWizardModal } from "./OnboardingWizardModal";
import { PanelQuickDrawer, resolveEngineMaxRefs } from "./PanelQuickDrawer";

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Akira hero", "red jacket", "close portrait", "rainy rooftop"],
    negative_prompt: "bad hands",
    character_profile_ids: ["akira"],
    reference_images: ["cast/akira_sheet1.png"],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.35],
    location_id: "rooftop",
    approval_state: "draft",
    locked: false,
    active_render_id: "r1",
    renders: [
      {
        render_id: "r1",
        image_path: "panels/panel_p1_s1_r1.png",
        crop_512_path: "crops/crop_p1_s1_r1.png",
        width: 768,
        height: 768,
        seed: 12345,
        engine_id: "gemini-cloud",
        model: "gemini-2.5-flash-image",
        sampler: "default",
        steps: 24,
        cfg_scale: 5.5,
        is_inpaint: false,
        qa_report: {
          passed: true,
          score: 94,
          vlm_mode: "mlx_vlm",
          vlm_model: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
          vlm_warning: null,
          finger_anatomy_ok: true,
          facial_coherence_ok: true,
          prompt_adherence_ok: true,
          identity_match_ok: true,
          width: 768,
          height: 768,
          latent_aligned_64px: true,
          mean_luma: 120,
          std_luma: 40,
          edge_energy: 18,
          face_bbox: [0.35, 0.2, 0.65, 0.55],
          eye_band_bbox: [0.38, 0.28, 0.62, 0.36],
          all_face_bboxes: [],
          all_eye_band_bboxes: [],
          tail_target: [0.5, 0.45],
          face_detection_method: "vlm",
          face_confidence: 0.95,
          recommended_crop_center: [0.5, 0.35],
          defects: [],
          reroll_recommended: false,
          notes: "clean",
        },
        created_at: "2026-12-14T00:00:00Z",
      },
    ],
    balloons: [
      {
        id: "bal_1",
        speaker: "Akira",
        text: "Hold the rooftop!",
        style: "shout",
        position: "auto",
        coords: [0.08, 0.06, 0.52, 0.24],
        lock_coords: true,
        tail_target: [0.44, 0.34],
      },
    ],
    captions: [
      {
        id: "cap_1",
        text: "MIDNIGHT — SECTOR 9",
        position: "bottom",
        coords: [0.06, 0.8, 0.88, 0.94],
        lock_coords: true,
      },
    ],
    sfx: [
      {
        id: "sfx_1",
        text: "KRA-KOOM!",
        position: "auto",
        coords: [0.78, 0.2],
        color: "#fd79a8",
        outline_color: "#10131a",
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
    ...overrides,
  };
}

const SAMPLE_TEMPLATE: KomaTemplateMeta = {
  description: "Classic 4-panel page",
  is_cover: false,
  cover_role: null,
  slot_count: 1,
  inset_slots: [],
  slots: [
    {
      slot_id: "s1",
      role: "hero",
      bbox: [40, 120, 1240, 1740],
      polygon: [
        [40, 120],
        [1240, 120],
        [1240, 1740],
        [40, 1740],
      ],
      native_size: [768, 768],
      is_inset: false,
    },
  ],
};

const SAMPLE_ENGINES: EngineEntry[] = [
  {
    id: "blueprint-local",
    name: "Blueprint Layout Engine",
    role: "image",
    adapter: "blueprint",
    enabled: true,
    endpoint: null,
    secret_env: null,
    api_key_env: null,
    default_model: "blueprint-grid-v1",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "blueprint-local",
      adapter: "blueprint",
      status: "online",
      online: true,
      url: null,
      protocol: "local",
      active_model: "blueprint-grid-v1",
      models: ["blueprint-grid-v1"],
      samplers: ["deterministic"],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      error: null,
      shared_secret_missing: false,
      wedged: false,
      headroom: null,
      details: {},
      probed_at: "2026-12-14T00:00:00Z",
    },
    approval: null,
    active_render: null,
  },
  {
    id: "gemini-cloud",
    name: "Google Gemini Image",
    role: "image",
    adapter: "gemini_image",
    enabled: true,
    endpoint: "https://generativelanguage.googleapis.com/v1beta",
    secret_env: null,
    api_key_env: "GEMINI_API_KEY",
    default_model: "gemini-2.5-flash-image",
    max_refs: 14,
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "gemini-cloud",
      adapter: "gemini_image",
      status: "online",
      online: true,
      url: "https://generativelanguage.googleapis.com/v1beta",
      protocol: "http",
      active_model: "gemini-2.5-flash-image",
      models: ["gemini-2.5-flash-image"],
      samplers: [],
      vlm_models: [],
      loaded_models: [],
      inventory: {},
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      error: null,
      shared_secret_missing: false,
      wedged: false,
      headroom: null,
      details: {},
      probed_at: "2026-12-14T00:00:00Z",
    },
    approval: null,
    active_render: null,
  },
];

function makeProject(slot: Slot): ProjectState {
  const page: Page = {
    page_number: 1,
    template_id: "turning_point_4panel",
    scene_header: "ACT 1",
    cover_meta: null,
    composite_path: "pages/page_001.png",
    slots: { s1: slot },
    snapshots: [],
  };
  return {
    schema_version: 1,
    slug: "wave4-demo",
    title: "Wave 4 Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "gemini-cloud",
    default_writer_engine_id: null,
    cast: {
      akira: {
        id: "akira",
        name: "Akira",
        canonical_hair_lock: "spiky black hair",
        negative_hair_bans: [],
        default_wardrobe: "red jacket",
        accessories: "",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: ["cast/akira_sheet1.png", "cast/akira_sheet2.png"],
        variant_sheets: {},
      },
    },
    locations: {
      rooftop: {
        id: "rooftop",
        name: "Neon Rooftop",
        visual_description: "wet neon skyline",
        lighting_mood: "noir",
        art_style: "anime",
        sheet_paths: ["locations/rooftop_plate.png"],
        notes: "",
      },
    },
    pages: [page],
    chat_history: [],
    pdf_path: "exports/wave4-demo_tankobon.pdf",
    cbz_path: "exports/wave4-demo.cbz",
    webtoon_zip_path: "exports/wave4-demo_webtoon.zip",
    continuity_sheet_path: null,
    created_at: "2026-12-14T00:00:00Z",
    updated_at: "2026-12-14T00:00:00Z",
  };
}

describe("Wave 4 Geometry & Mask Helpers", () => {
  it("resizes normalized rects from all 4 corners while enforcing min size and [0,1] bounds", () => {
    const start: [number, number, number, number] = [0.2, 0.2, 0.6, 0.5];
    expect(resizeNormRect(start, "se", 0.2, 0.1)).toEqual([0.2, 0.2, 0.8, 0.6]);
    expect(resizeNormRect(start, "nw", -0.1, -0.1)).toEqual([0.1, 0.1, 0.6, 0.5]);
    expect(resizeNormRect(start, "ne", 0.9, -0.9)).toEqual([0.2, 0, 1, 0.5]);
    // Shrinking past minW=0.12 / minH=0.08 clamps cleanly
    const shrunk = resizeNormRect(start, "se", -0.9, -0.9, 0.12, 0.08);
    expect(shrunk[2] - shrunk[0]).toBeCloseTo(0.12, 4);
    expect(shrunk[3] - shrunk[1]).toBeCloseTo(0.08, 4);
    // Moving NW past SE clamps cleanly without inversion
    const nwClamp = resizeNormRect(start, "nw", 0.9, 0.9, 0.12, 0.08);
    expect(nwClamp[0]).toBeLessThan(nwClamp[2]);
    expect(nwClamp[1]).toBeLessThan(nwClamp[3]);
    expect(nwClamp[2] - nwClamp[0]).toBeCloseTo(0.12, 4);
  });

  it("nudges rects and points within [0,1] and generates valid SVG tail polygon", () => {
    expect(nudgeNormRect([0.9, 0.9, 1.0, 1.0], 0.1, 0.1)).toEqual([0.9, 0.9, 1, 1]);
    expect(nudgeNormPoint([0.02, 0.98], -0.1, 0.1)).toEqual([0, 1]);
    const poly = computeBalloonTailPolygon([0.1, 0.1, 0.5, 0.3], [0.4, 0.5]);
    expect(poly.split(" ")).toHaveLength(3);
    expect(poly).toContain("40,50");
  });

  it("inverts mask ImageData cleanly and returns exact Directive 5 active pixel count", () => {
    // 10x20 = 200 pixels
    const data = new Uint8ClampedArray(200 * 4);
    // Paint first 50 pixels active
    for (let i = 0; i < 50; i++) {
      data[i * 4 + 3] = 255;
    }
    const fakeImageData = { width: 10, height: 20, data } as unknown as ImageData;
    const invertedActive = invertMaskImageData(fakeImageData);
    expect(invertedActive).toBe(150);
    expect(data[3]).toBe(0);
    expect(data[50 * 4 + 3]).toBe(255);
    const reInverted = invertMaskImageData(fakeImageData);
    expect(reInverted).toBe(50);
  });
});

describe("Wave 3 Frontend: Onboarding Wizard, CBZ/Webtoon Exports, MLX & Qwen3-TTS", () => {
  it("resolves mlx_local and qwen3_tts adapter defaults and clears on switch-away", () => {
    const mlx = resolveAdapterSelectionDefaults("mlx_local", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(mlx.role).toBe("writer");
    expect(mlx.endpoint).toBe("local://mlx");
    expect(mlx.defaultModel).toContain("Qwen2.5-VL");

    const qwenTts = resolveAdapterSelectionDefaults("qwen3_tts", mlx);
    expect(qwenTts.role).toBe("tts");
    expect(qwenTts.endpoint).toBe("local://qwen3-tts");
    expect(qwenTts.defaultModel).toContain("Qwen3-TTS");
  });

  it("renders OnboardingWizardModal with 3 hardware profiles and detected key badges", () => {
    const probe: OnboardingProbeResponse = {
      ok: true,
      host: { os: "Darwin", arch: "arm64", is_apple_silicon: true, python_version: "3.12.0" },
      recommended_profile: "mac_silicon",
      needs_onboarding: true,
      existing_engine_ids: ["blueprint-local"],
      detected_services: {},
      env_keys: {
        fal_ai: { env_var: "FAL_KEY", configured: true },
        openrouter: { env_var: "OPENROUTER_API_KEY", configured: false },
      },
      profiles: [
        {
          id: "mac_silicon",
          title: "Mac Silicon Studio",
          subtitle: "Apple Silicon local stack",
          recommended: true,
          candidates: [
            {
              id: "mac-drawthings",
              name: "Mac Draw Things",
              role: "image",
              adapter: "draw_things_grpc",
              endpoint: "127.0.0.1:7859",
              default_model: null,
              selected_by_default: false,
              detected: false,
              requires_approval: false,
              setup_hint: "In Draw Things, open Settings → Advanced → API Server and enable Server Online (port 7859).",
            },
            {
              id: "mac-mlx",
              name: "Apple MLX Brain + VLM",
              role: "writer",
              adapter: "mlx_local",
              endpoint: "local://mlx",
              default_model: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
              selected_by_default: true,
              detected: true,
              requires_approval: false,
            },
          ],
        },
        {
          id: "pc_gpu_comfyui",
          title: "PC GPU + ComfyUI",
          subtitle: "Workstation stack",
          recommended: false,
          candidates: [],
        },
        {
          id: "cloud_byo_key",
          title: "Cloud BYO-Key (Zero-GPU)",
          subtitle: "BYO API keys",
          recommended: false,
          candidates: [],
        },
      ],
    };
    const html = renderToStaticMarkup(
      <OnboardingWizardModal
        open={true}
        onClose={vi.fn()}
        initialProbe={probe}
        onCompleted={vi.fn()}
      />
    );
    expect(html).toContain("Hardware Onboarding Wizard");
    expect(html).toContain("Mac Silicon Studio");
    expect(html).toContain("PC GPU + ComfyUI");
    expect(html).toContain("Cloud BYO-Key");
    expect(html).toContain("FAL_KEY: ready");
    expect(html).toContain("onboarding-hint-mac-drawthings");
    expect(html).toContain("Settings → Advanced → API Server");
  });

  it("renders Draw Things setup hint in EnginesDrawer when draw_things_grpc probes offline", () => {
    const dtOffline: EngineEntry = {
      ...SAMPLE_ENGINES[0],
      id: "mac-drawthings",
      name: "Mac Draw Things",
      role: "image",
      adapter: "draw_things_grpc",
      endpoint: "127.0.0.1:7859",
      last_probe: {
        ...SAMPLE_ENGINES[0].last_probe!,
        engine_id: "mac-drawthings",
        adapter: "draw_things_grpc",
        status: "offline",
        online: false,
        error: "Connection refused on 127.0.0.1:7859",
      },
    };
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={vi.fn()}
        engines={[dtOffline]}
        onProbeEngine={vi.fn(async () => {})}
        onToggleEnabled={vi.fn(async () => {})}
        onDeleteEngine={vi.fn(async () => {})}
        onCreateEngine={vi.fn(async () => {})}
        onApproveEngine={vi.fn(async () => {})}
        onRevokeApproval={vi.fn(async () => {})}
      />
    );
    expect(html).toContain("drawthings-setup-hint-mac-drawthings");
    expect(html).toContain("Settings → Advanced → API Server");
  });

  it("renders CBZ, Webtoon, and Reroll/Refs actions in CanvasToolbar", () => {
    const html = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath="exports/a.pdf"
        cbzPath="exports/a.cbz"
        webtoonZipPath="exports/a_webtoon.zip"
        continuityPath={null}
        pdfUrl="/api/projects/a/files/exports/a.pdf"
        cbzUrl="/api/projects/a/files/exports/a.cbz"
        webtoonZipUrl="/api/projects/a/files/exports/a_webtoon.zip"
        continuityUrl=""
        onComposite={vi.fn()}
        onBlueprintPage={vi.fn()}
        onRenderPage={vi.fn()}
        onOpenQuickDrawer={vi.fn()}
        onExportPdf={vi.fn()}
        onExportCbz={vi.fn()}
        onExportWebtoon={vi.fn()}
        onExportContinuity={vi.fn()}
        onOpenCoverMeta={vi.fn()}
      />
    );
    expect(html).toContain("toolbar-export-cbz-btn");
    expect(html).toContain("Open CBZ");
    expect(html).toContain("toolbar-export-webtoon-btn");
    expect(html).toContain("Webtoon ZIP");
    expect(html).toContain("toolbar-quick-drawer-btn");
  });
});

describe("Wave 4 Frontend: Interactive Studio Editor (B5Canvas & PanelQuickDrawer)", () => {
  it("renders Letter Mode resize handles, add buttons, and tail polygon on B5Canvas", () => {
    const slot = makeSlot();
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={SAMPLE_TEMPLATE}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={SAMPLE_ENGINES}
        defaultImageEngineId="gemini-cloud"
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn()}
        onCommitLettering={vi.fn()}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn()}
      />
    );
    expect(html).toContain("letter-add-balloon-btn");
    expect(html).toContain("letter-add-caption-btn");
    expect(html).toContain("letter-add-sfx-btn");
    expect(html).toContain("letter-balloon-resize-0-nw");
    expect(html).toContain("letter-balloon-resize-0-se");
    expect(html).toContain("letter-caption-resize-0-nw");
    expect(html).toContain("letter-caption-resize-0-se");
    expect(html).toContain("<polygon");
  });

  it("renders Mask Mode undo/redo, invert, opacity slider, and preset chips on B5Canvas", () => {
    const slot = makeSlot();
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={SAMPLE_TEMPLATE}
        mode="mask"
        activeSlotId="s1"
        renderProgress={{}}
        engines={SAMPLE_ENGINES}
        defaultImageEngineId="gemini-cloud"
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn()}
        onCommitLettering={vi.fn()}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn()}
      />
    );
    expect(html).toContain("mask-tool-undo");
    expect(html).toContain("mask-tool-redo");
    expect(html).toContain("mask-tool-invert");
    expect(html).toContain("mask-overlay-opacity");
    expect(html).toContain("mask-preset-fix-hands");
    expect(html).toContain("768×768");
  });

  it("renders View Mode floating quick-action pill on selected slot", () => {
    const slot = makeSlot();
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={SAMPLE_TEMPLATE}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={SAMPLE_ENGINES}
        defaultImageEngineId="gemini-cloud"
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn()}
        onCommitLettering={vi.fn()}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn()}
        onQuickRerollSlot={vi.fn()}
        onOpenQuickDrawer={vi.fn()}
        onSwitchCanvasMode={vi.fn()}
      />
    );
    expect(html).toContain("slot-quick-actions-s1");
    expect(html).toContain("slot-quick-reroll-s1");
    expect(html).toContain("slot-quick-refs-s1");
    expect(html).toContain("slot-quick-letter-s1");
    expect(html).toContain("slot-quick-mask-s1");
  });

  it("renders PanelQuickDrawer with ref-swap picker, max_refs budget badge, takes, and reroll CTA", () => {
    const slot = makeSlot();
    const project = makeProject(slot);
    expect(resolveEngineMaxRefs(SAMPLE_ENGINES[1])).toBe(14);
    const html = renderToStaticMarkup(
      <PanelQuickDrawer
        open={true}
        slug={project.slug}
        pageNumber={1}
        slot={slot}
        project={project}
        engines={SAMPLE_ENGINES}
        defaultImageEngineId="gemini-cloud"
        cacheBust={1}
        onClose={vi.fn()}
        onSaveSlot={vi.fn()}
        onRenderSlot={vi.fn()}
        onSelectTake={vi.fn()}
        onSwitchMode={vi.fn()}
        onOpenFullInspector={vi.fn()}
      />
    );
    expect(html).toContain("panel-quick-drawer");
    expect(html).toContain("quick-reroll-btn");
    expect(html).toContain("quick-save-reroll-btn");
    expect(html).toContain("quick-ref-cast-akira-0");
    expect(html).toContain("quick-ref-loc-rooftop");
    expect(html).toContain("quick-take-r1");
    expect(html).toContain("1 / 14 refs");
    expect(html).toContain("object-top");
  });

  it("filters non-image LLM/TTS/OCR models and computes local max_refs & image model defaults", () => {
    expect(isNonImageModelName("orcarouter/Qwen4-35B-A3B-Uncensored")).toBe(true);
    expect(isNonImageModelName("Qwen3-TTS-12Hz-1.7B-VoiceDesign")).toBe(true);
    expect(isNonImageModelName("PP-OCRv6-Medium")).toBe(true);
    expect(isNonImageModelName("Tongyi-MAI/Z-Image-Turbo")).toBe(false);
    expect(isNonImageModelName("abenzerps/Qwen-Image-2.1-Uncensored-Quantized")).toBe(false);

    const tiinyEngine: EngineEntry = {
      ...SAMPLE_ENGINES[1],
      id: "local-tiiny",
      name: "Local Tiiny NPU",
      role: "both",
      adapter: "tiiny_ai",
      default_model: "orcarouter/Qwen4-35B-A3B-Uncensored",
      max_refs: null,
      extra: { default_image_model: "Tongyi-MAI/Z-Image-Turbo" },
      last_probe: {
        ...SAMPLE_ENGINES[1].last_probe!,
        engine_id: "local-tiiny",
        adapter: "tiiny_ai",
        active_model: "orcarouter/Qwen4-35B-A3B-Uncensored",
        models: [
          "orcarouter/Qwen4-35B-A3B-Uncensored",
          "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
          "PP-OCRv6-Medium",
          "Tongyi-MAI/Z-Image-Turbo",
          "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
        ],
      },
    };
    expect(resolveEngineImageModel(tiinyEngine, null)).toBe("Tongyi-MAI/Z-Image-Turbo");
    expect(resolveEngineMaxRefs(tiinyEngine, "Tongyi-MAI/Z-Image-Turbo")).toBe(1);
    expect(resolveEngineMaxRefs(tiinyEngine, "abenzerps/Qwen-Image-2.1-Uncensored-Quantized")).toBe(3);

    const drawThingsEngine: EngineEntry = {
      ...SAMPLE_ENGINES[1],
      id: "dt-local",
      name: "Mac Draw Things",
      role: "image",
      adapter: "draw_things_grpc",
      default_model: "flux_3_klein_q8p.ckpt",
      extra: {},
      last_probe: {
        ...SAMPLE_ENGINES[1].last_probe!,
        engine_id: "dt-local",
        adapter: "draw_things_grpc",
        active_model: "qwen_image_2.1_turbo_q8p.ckpt",
        models: ["flux_3_klein_q8p.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
      },
    };
    expect(resolveEngineImageModel(drawThingsEngine, null)).toBe("flux_3_klein_q8p.ckpt");
    expect(resolveEngineImageModel(drawThingsEngine, "custom_slot_model.ckpt")).toBe(
      "custom_slot_model.ckpt"
    );
    expect(
      resolveEngineImageModel({ ...drawThingsEngine, default_model: null }, null)
    ).toBe("qwen_image_2.1_turbo_q8p.ckpt");

    const slot = makeSlot({ engine_id: "local-tiiny" });
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <PanelQuickDrawer
        open={true}
        slug={project.slug}
        pageNumber={1}
        slot={slot}
        project={project}
        engines={[...SAMPLE_ENGINES, tiinyEngine]}
        defaultImageEngineId="gemini-cloud"
        cacheBust={1}
        onClose={vi.fn()}
        onSaveSlot={vi.fn()}
        onRenderSlot={vi.fn()}
        onSelectTake={vi.fn()}
        onSwitchMode={vi.fn()}
        onOpenFullInspector={vi.fn()}
      />
    );
    expect(html).toContain("Tongyi-MAI/Z-Image-Turbo");
    expect(html).toContain("Qwen-Image-2.1-Uncensored-Quantized");
    expect(html).not.toContain("Qwen4-35B-A3B-Uncensored");
    expect(html).not.toContain("VoiceDesign");
    expect(html).not.toContain("PP-OCRv6-Medium");
    expect(html).toContain("1 / 1 refs");
  });
});

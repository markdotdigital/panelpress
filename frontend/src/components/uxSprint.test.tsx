import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DEFAULT_BUNDLED_FONTS, cssFontFamilyFor } from "../utils/fonts";
import { B5Canvas } from "./B5Canvas";
import { ProjectModal } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import { TelemetryDrawer } from "./TelemetryDrawer";
import { TopBar } from "./TopBar";
import type { EngineEntry, KomaTemplateMeta, Page, ProjectState, Slot } from "../types/api";

const TEMPLATE_META: KomaTemplateMeta = {
  description: "Single hero panel",
  is_cover: false,
  cover_role: null,
  slot_count: 1,
  inset_slots: [],
  slots: [
    {
      slot_id: "s1",
      role: "hero",
      is_inset: false,
      bbox: [24, 68, 1256, 1790],
      polygon: [],
      native_size: [1024, 1024],
    },
  ],
};

function makeSlotWithTwoTakes(): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["heroine", "trenchcoat", "rain", "street"],
    negative_prompt: "",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    loras: [],
    crop_center: [0.5, 0.35],
    approval_state: "draft",
    locked: false,
    active_render_id: "r2",
    renders: [
      {
        render_id: "r1",
        image_path: "panels/r1.png",
        crop_512_path: "crops/r1.png",
        width: 1024,
        height: 1024,
        seed: 101,
        engine_id: "dt-local",
        model: "flux1",
        sampler: "DPM++ 2M",
        steps: 20,
        cfg_scale: 4.5,
        is_inpaint: false,
        qa_report: {
          passed: false,
          score: 62,
          vlm_mode: "vision_critic",
          vlm_model: "qwen-vl",
          vlm_warning: null,
          finger_anatomy_ok: false,
          facial_coherence_ok: true,
          prompt_adherence_ok: true,
          identity_match_ok: true,
          width: 1024,
          height: 1024,
          latent_aligned_64px: true,
          mean_luma: 120,
          std_luma: 40,
          edge_energy: 18,
          face_bbox: [0.3, 0.25, 0.7, 0.55],
          eye_band_bbox: [0.34, 0.3, 0.66, 0.38],
          all_face_bboxes: [],
          all_eye_band_bboxes: [],
          tail_target: null,
          face_detection_method: "vlm",
          face_confidence: 0.9,
          recommended_crop_center: [0.5, 0.35],
          defects: ["extra finger"],
          reroll_recommended: true,
          notes: "Try take 2",
        },
        created_at: "2026-12-02T00:00:00Z",
      },
      {
        render_id: "r2",
        image_path: "panels/r2.png",
        crop_512_path: "crops/r2.png",
        width: 1024,
        height: 1024,
        seed: 118,
        engine_id: "dt-local",
        model: "flux1",
        sampler: "DPM++ 2M",
        steps: 20,
        cfg_scale: 4.5,
        is_inpaint: false,
        qa_report: {
          passed: true,
          score: 91,
          vlm_mode: "vision_critic",
          vlm_model: "qwen-vl",
          vlm_warning: null,
          finger_anatomy_ok: true,
          facial_coherence_ok: true,
          prompt_adherence_ok: true,
          identity_match_ok: true,
          width: 1024,
          height: 1024,
          latent_aligned_64px: true,
          mean_luma: 120,
          std_luma: 40,
          edge_energy: 18,
          face_bbox: [0.3, 0.25, 0.7, 0.55],
          eye_band_bbox: [0.34, 0.3, 0.66, 0.38],
          all_face_bboxes: [],
          all_eye_band_bboxes: [],
          tail_target: null,
          face_detection_method: "vlm",
          face_confidence: 0.92,
          recommended_crop_center: [0.5, 0.35],
          defects: [],
          reroll_recommended: false,
          notes: "Looks clean",
        },
        created_at: "2026-12-02T00:01:00Z",
      },
    ],
    balloons: [
      {
        id: "b1",
        speaker: "Kai",
        text: "Watch out!",
        position: "auto",
        coords: [0.3, 0.26, 0.65, 0.44],
        tail_target: null,
        lock_coords: true,
      },
    ],
    captions: [],
    sfx: [
      {
        id: "x1",
        text: "ZAP!",
        position: "top_right",
        coords: null,
        color: "#fd79a8",
        outline_color: "#111",
      },
    ],
    seed: 118,
    engine_id: "dt-local",
    model: "flux1",
    sampler: "DPM++ 2M",
    steps: 20,
    cfg_scale: 4.5,
    clip_skip: 2,
    shift: 1.0,
  };
}

function makeProject(slot: Slot): ProjectState {
  const page: Page = {
    page_number: 1,
    template_id: "escalation_hero_insets",
    scene_header: "Act 1",
    cover_meta: null,
    composite_path: null,
    snapshots: [],
    slots: { s1: slot },
  };
  return {
    schema_version: 1,
    slug: "sprint-demo",
    title: "Sprint Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "dt-local",
    default_writer_engine_id: null,
    cast: {},
    pages: [page],
    director_notes: "",
    telemetry_enabled: true,
    dialogue_font: "comic_relief",
    sfx_font: "creepster",
    title_font: "walter_turncoat",
    chat_history: [],
    chat_threads: [],
    active_thread_id: null,
    action_plans: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-02T00:00:00Z",
    updated_at: "2026-12-02T00:00:00Z",
  };
}

const ENGINES: EngineEntry[] = [
  {
    id: "dt-local",
    name: "Draw Things",
    role: "image",
    adapter: "draw_things_grpc",
    enabled: true,
    endpoint: "127.0.0.1:7859",
    secret_env: null,
    api_key_env: null,
    default_model: "flux1",
    npu_cap_pct: 100,
    device_limits: null,
    guard_policy: null,
    extra: {},
    approval: null,
    last_probe: {
      engine_id: "dt-local",
      adapter: "draw_things_grpc",
      online: true,
      status: "online",
      url: null,
      protocol: "grpc",
      active_model: "flux1",
      models: ["flux1"],
      vlm_models: [],
      loaded_models: ["flux1"],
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
      probed_at: "2026-12-02T00:00:00Z",
    },
  },
];

describe("UX & 14-font sprint static + helper tests", () => {
  it("lists all 14 bundled fonts and builds CSS font-family strings", () => {
    expect(DEFAULT_BUNDLED_FONTS).toHaveLength(14);
    expect(cssFontFamilyFor("creepster", DEFAULT_BUNDLED_FONTS, "sans-serif")).toBe(
      '"PanelPressFont_creepster", sans-serif'
    );
  });

  it("renders SlotSheet take history strip with all takes and badges", () => {
    const slot = makeSlotWithTwoTakes();
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={slot}
        slotRole="hero"
        engines={ENGINES}
        defaultImageEngineId="dt-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
        onSelectTake={async () => {}}
      />
    );
    expect(html).toContain('data-testid="slot-takes-strip"');
    expect(html).toContain("Takes (2)");
    expect(html).toContain('data-testid="slot-take-r1"');
    expect(html).toContain('data-testid="slot-take-r2"');
    expect(html).toContain("ACTIVE");
    expect(html).toContain("seed 101");
    expect(html).toContain("seed 118");
  });

  it("renders B5Canvas Auto-Avoid Faces button in Letter mode", () => {
    const slot = makeSlotWithTwoTakes();
    const page: Page = {
      page_number: 1,
      template_id: "escalation_hero_insets",
      scene_header: "Act 1",
      cover_meta: null,
      composite_path: null,
      snapshots: [],
      slots: { s1: slot },
    };
    const html = renderToStaticMarkup(
      <B5Canvas
        slug="sprint-demo"
        page={page}
        templateMeta={TEMPLATE_META}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={ENGINES}
        defaultImageEngineId="dt-local"
        cacheBust={1}
        dialogueFontFamily={cssFontFamilyFor("comic_relief", DEFAULT_BUNDLED_FONTS)}
        sfxFontFamily={cssFontFamilyFor("creepster", DEFAULT_BUNDLED_FONTS)}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(html).toContain('data-testid="letter-auto-avoid-btn"');
    expect(html).toContain("Auto-Avoid Faces");
  });

  it("renders TopBar Logs button, TelemetryDrawer, and ProjectModal typography selectors", () => {
    const project = makeProject(makeSlotWithTwoTakes());
    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={project}
        studioView="canvas"
        onChangeView={() => {}}
        dotStatus="online"
        onOpenProjects={() => {}}
        onOpenEngines={() => {}}
        onOpenActivity={() => {}}
      />
    );
    expect(topBarHtml).toContain('data-testid="activity-log-btn"');

    const drawerHtml = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={() => {}}
        activeProject={project}
        onToggleProjectTelemetry={async () => {}}
      />
    );
    expect(drawerHtml).toContain('data-testid="telemetry-drawer"');
    expect(drawerHtml).toContain('data-testid="telemetry-scope-project"');
    expect(drawerHtml).toContain('data-testid="telemetry-scope-all"');
    expect(drawerHtml).toContain('data-testid="telemetry-clear-btn"');

    const modalHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[]}
        activeProject={null}
        templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
        engines={ENGINES}
        fonts={DEFAULT_BUNDLED_FONTS}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(modalHtml).toContain('data-testid="new-project-dialogue-font"');
    expect(modalHtml).toContain('data-testid="new-project-sfx-font"');
    expect(modalHtml).toContain('data-testid="new-project-title-font"');
    expect(modalHtml).toContain("Creepster");
  });
});

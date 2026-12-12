import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  buildSpreadPairs,
  ComicPlayerModal,
  computeCinemaCameraTransform,
} from "./ComicPlayerModal";
import { CastBibleModal } from "./CastBibleModal";
import { DirectorChatPane } from "./DirectorChatPane";
import { ProjectModal, STYLE_STARTER_CARDS } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import { TopBar } from "./TopBar";
import type { Page, ProjectState, Slot } from "../types/api";

function makePage(pageNumber: number, templateId: Page["template_id"]): Page {
  return {
    page_number: pageNumber,
    template_id: templateId,
    scene_header: `SCENE ${pageNumber}`,
    composite_path: `pages/page_${pageNumber}.png`,
    cover_meta: {
      cover_title: "ESPRESSO NOIR",
      cover_subtitle: "The Case of the Stolen Shot",
      issue_badge: "ISSUE #01",
      tagline: "Dark roast. Darker alleys.",
      credits: "PanelPress",
      synopsis: "A raccoon detective chases an espresso machine.",
      dossier_subject: "DOSSIER",
      dossier_fields: [],
      colophon: "PanelPress",
      barcode_code: "123",
      accent_color: "#E5484D",
      hide_inset: false,
    },
    slots: {},
    snapshots: [],
  };
}

function makeProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "demo-noir",
    title: "Espresso Noir",
    subtitle: "Stolen Shot",
    issue_badge: "ISSUE #01",
    synopsis: "A noir raccoon detective story.",
    autonomy_level: 5,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: "tiiny-writer",
    render_mode: "bw_manga",
    reading_direction: "rtl",
    narrator_voice_description: "Smoky noir narrator",
    cast: {
      rue: {
        id: "rue",
        name: "Rue",
        canonical_hair_lock: "masked raccoon detective",
        negative_hair_bans: [],
        default_wardrobe: "rumpled trenchcoat",
        accessories: "brass magnifying glass",
        voice_description: "Raspy mid-low detective drawl",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    pages: [
      makePage(1, "front_cover_hero"),
      makePage(2, "establishing_5panel"),
      makePage(3, "turning_point_4panel"),
      makePage(4, "back_cover_dossier"),
    ],
    chat_history: [],
    pdf_path: "exports/demo-noir.pdf",
    continuity_sheet_path: null,
    created_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:00:00Z",
  };
}

describe("Wave 2 Cinema Player & Voice Cast UI", () => {
  it("computes camera focus transforms and comic flipbook spreads", () => {
    const full = computeCinemaCameraTransform([0, 0, 1, 1], true);
    expect(full).toBe("translate3d(0%, 0%, 0) scale(1)");

    const zoomed = computeCinemaCameraTransform([0.02, 0.04, 0.48, 0.36], true);
    expect(zoomed).toContain("scale(");
    expect(zoomed).toContain("translate3d(");

    const noZoom = computeCinemaCameraTransform([0.02, 0.04, 0.48, 0.36], false);
    expect(noZoom).toBe("translate3d(0%, 0%, 0) scale(1)");

    const pairs = buildSpreadPairs(makeProject().pages);
    expect(pairs.map((p) => p.map((x) => x.page_number))).toEqual([
      [1],
      [2, 3],
      [4],
    ]);
  });

  it("renders ComicPlayerModal theater controls and voice switches", () => {
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={makeProject()}
        cacheBust={1}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
      />
    );
    expect(html).toContain('data-testid="comic-player-modal"');
    expect(html).toContain('data-testid="player-mode-cinema"');
    expect(html).toContain('data-testid="player-mode-spread"');
    expect(html).toContain('data-testid="player-voice-cast"');
    expect(html).toContain('data-testid="player-voice-single"');
    expect(html).toContain('data-testid="player-play-pause"');
    expect(html).toContain('data-testid="player-autoadvance-toggle"');
    expect(html).toContain('role="toolbar"');
  });

  it("renders TopBar Play Comic button and CastBibleModal Voice Design + Auto-Cast + Audition controls", () => {
    const project = makeProject();
    const topHtml = renderToStaticMarkup(
      <TopBar
        project={project}
        studioView="canvas"
        onChangeView={vi.fn()}
        dotStatus="online"
        onOpenProjects={vi.fn()}
        onOpenEngines={vi.fn()}
        onOpenPlayer={vi.fn()}
      />
    );
    expect(topHtml).toContain('data-testid="topbar-play-comic-btn"');

    const castHtml = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        onSaveCast={vi.fn(async () => {})}
        onGenerateCastSheet={vi.fn(async () => {})}
        onRemoveCastSheet={vi.fn(async () => {})}
      />
    );
    expect(castHtml).toContain('data-testid="cast-modal-autocast-voices"');
    expect(castHtml).toContain('data-testid="cast-voice-desc-rue"');
    expect(castHtml).toContain('data-testid="cast-voice-audition-rue"');
    expect(castHtml).toContain("Raspy mid-low detective drawl");
  });

  it("renders SlotSheet Auto-Fix Defects button when QA fails or scores below 92", () => {
    const project = makeProject();
    const slotWithLowQa: Slot = {
      slot_id: "s1",
      panel_id: "p2_s1",
      panel_type: "character",
      shot_scale: "medium_shot",
      chunks: ["Rue detective", "trenchcoat", "rainy alley", "noir shadows"],
      negative_prompt: "",
      character_profile_ids: ["rue"],
      reference_images: [],
      lora_name: null,
      lora_strength: 0.75,
      loras: [],
      crop_center: [0.5, 0.4],
      approval_state: "draft",
      locked: false,
      active_render_id: "ren_1",
      renders: [
        {
          render_id: "ren_1",
          image_path: "renders/p2_s1.png",
          crop_512_path: null,
          width: 896,
          height: 832,
          engine_id: "blueprint-local",
          model: "blueprint",
          sampler: "dpmpp_2m",
          is_inpaint: false,
          seed: 123,
          steps: 24,
          cfg_scale: 5.5,
          created_at: "2026-12-12T00:00:00Z",
          qa_report: {
            passed: false,
            score: 55,
            vlm_mode: "tiiny_vlm",
            vlm_model: "test-vlm",
            vlm_warning: null,
            finger_anatomy_ok: false,
            facial_coherence_ok: true,
            prompt_adherence_ok: true,
            identity_match_ok: false,
            width: 896,
            height: 832,
            latent_aligned_64px: true,
            mean_luma: 120.0,
            std_luma: 28.0,
            edge_energy: 14.5,
            face_bbox: null,
            eye_band_bbox: null,
            all_face_bboxes: [],
            all_eye_band_bboxes: [],
            tail_target: null,
            face_detection_method: null,
            face_confidence: null,
            recommended_crop_center: [0.5, 0.35],
            defects: ["muddled fingers"],
            reroll_recommended: true,
            notes: "needs repair",
          },
        },
      ],
      balloons: [],
      captions: [],
      sfx: [],
      seed: 123,
      engine_id: null,
      model: null,
      sampler: null,
      steps: 24,
      cfg_scale: 5.5,
      clip_skip: null,
      shift: null,
    };
    const slotHtml = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={2}
        slot={slotWithLowQa}
        slotRole="Hero panel"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        onClose={vi.fn()}
        onSaveSlot={vi.fn(async () => {})}
        onToggleLock={vi.fn(async () => {})}
        onRenderSlot={vi.fn(async () => {})}
        onRecenterCrop={vi.fn(async () => {})}
        onAutofixSlot={vi.fn(async () => {})}
      />
    );
    expect(slotHtml).toContain('data-testid="slot-autofix-btn"');
    expect(slotHtml).toContain("Auto-Fix Defects");
  });

  it("renders Wave 4 Starter Cards in ProjectModal and Live Step + Quick-Reply Chips in DirectorChatPane", () => {
    const project = makeProject();
    // Give page 2 slot 1 a dialogue balloon so Play Comic chip activates
    project.pages[1].slots.s1 = {
      slot_id: "s1",
      panel_id: "p2_s1",
      panel_type: "character",
      shot_scale: "medium_shot",
      chunks: ["Rue detective", "trenchcoat", "rainy street", "noir"],
      negative_prompt: "",
      character_profile_ids: ["rue"],
      reference_images: [],
      lora_name: null,
      lora_strength: 0.75,
      loras: [],
      crop_center: [0.5, 0.4],
      approval_state: "draft",
      locked: false,
      active_render_id: null,
      renders: [],
      balloons: [
        {
          id: "b1",
          speaker: "Rue",
          text: "Where's the portafilter?",
          style: "speech",
          position: "top_left",
          coords: null,
          lock_coords: false,
          tail_target: [0.5, 0.4],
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

    const modalHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={vi.fn()}
        projects={[]}
        activeProject={null}
        templates={{} as never}
        engines={[]}
        onSelectProject={vi.fn()}
        onCreateProject={vi.fn(async () => {})}
        onPatchProject={vi.fn(async () => {})}
      />
    );
    expect(STYLE_STARTER_CARDS).toHaveLength(4);
    expect(modalHtml).toContain('data-testid="starter-card-color_shonen"');
    expect(modalHtml).toContain('data-testid="starter-card-bw_noir_manga"');
    expect(modalHtml).toContain('data-testid="starter-card-cyberpunk_hyperreal"');
    expect(modalHtml).toContain('data-testid="starter-card-indie_graphic_novel"');
    expect(modalHtml).toContain('data-testid="new-project-render-mode"');
    expect(modalHtml).toContain('data-testid="new-project-reading-direction"');

    const chatHtml = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={2}
        activeSlotId="s1"
        lastPlanPreview={null}
        showrunnerStream={{
          active: true,
          currentStep: 2,
          stepLabel: "Running write_page_panels",
          stepPhase: "tool_call",
          thoughts: [],
          tokens: "",
          toolCalls: [],
          latestPlan: null,
          autoApplied: false,
        }}
        onChangeAutonomy={vi.fn(async () => {})}
        onChangeWriterEngine={vi.fn(async () => {})}
        onSendChat={vi.fn(async () => {})}
        onPlayComic={vi.fn()}
      />
    );
    expect(chatHtml).toContain('data-testid="showrunner-live-step-label"');
    expect(chatHtml).toContain("Running write_page_panels");
    expect(chatHtml).toContain('data-testid="director-quick-replies"');
    expect(chatHtml).toContain('data-testid="director-chip-write-render-page"');
    expect(chatHtml).toContain('data-testid="director-chip-play-comic"');
  });
});

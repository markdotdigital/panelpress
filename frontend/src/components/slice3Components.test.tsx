import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { B5Canvas } from "./B5Canvas";
import { CanvasToolbar } from "./CanvasToolbar";
import { CastBibleModal } from "./CastBibleModal";
import { DirectorChatPane } from "./DirectorChatPane";
import { EnginesDrawer } from "./EnginesDrawer";
import { pickDefaultImageEngineId, ProjectModal } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import type {
  ActionPlan,
  CastMember,
  EngineEntry,
  KomaTemplateMeta,
  Page,
  ProjectState,
  Slot,
  VlmQaReport,
} from "../types/api";

function makeQaReport(overrides: Partial<VlmQaReport> = {}): VlmQaReport {
  return {
    passed: true,
    score: 88,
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
    mean_luma: 128.4,
    std_luma: 42.1,
    edge_energy: 19.7,
    face_bbox: null,
    eye_band_bbox: null,
    all_face_bboxes: [],
    all_eye_band_bboxes: [],
    tail_target: null,
    face_detection_method: null,
    face_confidence: null,
    recommended_crop_center: [0.5, 0.4],
    defects: [],
    reroll_recommended: false,
    notes: "Clean anatomy and strong linework.",
    ...overrides,
  };
}

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["heroine", "dark trenchcoat", "looking left", "rainy alley"],
    negative_prompt: "extra fingers",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.7,
    crop_center: [0.5, 0.5],
    approval_state: "draft",
    locked: false,
    active_render_id: "r1",
    renders: [
      {
        render_id: "r1",
        image_path: "renders/p1_s1_r1.png",
        crop_512_path: "renders/p1_s1_r1_512.png",
        width: 1024,
        height: 1024,
        seed: 42,
        engine_id: "blueprint-local",
        model: "sdxl",
        sampler: "DPM++ 2M",
        steps: 24,
        cfg_scale: 5.5,
        is_inpaint: false,
        qa_report: makeQaReport(),
        created_at: "2026-12-01T00:00:00Z",
      },
    ],
    balloons: [],
    captions: [],
    sfx: [],
    seed: 42,
    engine_id: "blueprint-local",
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
    ...overrides,
  };
}

function makeProject(overrides: Partial<ProjectState> = {}): ProjectState {
  const slot1 = makeSlot();
  const page1: Page = {
    page_number: 1,
    template_id: "turning_point_4panel",
    scene_header: "Scene 1",
    cover_meta: null,
    composite_path: null,
    slots: { s1: slot1 },
    snapshots: [],
  };
  return {
    schema_version: 1,
    slug: "demo-comic",
    title: "Demo Comic",
    subtitle: "Issue 1",
    issue_badge: "#1",
    synopsis: "Test project",
    autonomy_level: 3,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    cast: {},
    pages: [page1],
    chat_history: [],
    action_plans: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
    ...overrides,
  };
}

const TEMPLATE_META: KomaTemplateMeta = {
  description: "4-panel page",
  is_cover: false,
  cover_role: null,
  slot_count: 1,
  inset_slots: [],
  slots: [
    {
      slot_id: "s1",
      role: "Establishing Hero",
      bbox: [40, 40, 620, 880],
      polygon: [
        [40, 40],
        [620, 40],
        [620, 880],
        [40, 880],
      ],
      is_inset: false,
      native_size: [1024, 1024],
    },
  ],
};

describe("Slice 3 components SSR rendering", () => {
  it("renders DirectorChatPane live stream, tool_trace, and interactive ActionPlan cards", () => {
    const plan: ActionPlan = {
      plan_id: "plan_99",
      summary: "Update P1 S1 prompt and render",
      autonomy_level: 3,
      actions: [
        {
          action_id: "act_a",
          kind: "edit_text_prompt",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: true,
          requires_protected_node: false,
          summary: "Sharpen rain contrast in chunk 4",
          diff_preview: { chunk_3: "heavy neon rain" },
          tool_name: "update_panel_slot",
          tool_args: {},
        },
        {
          action_id: "act_b",
          kind: "render_empty_or_draft",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: true,
          summary: "Render updated P1 S1",
          diff_preview: {},
          tool_name: "render_panel",
          tool_args: {},
        },
      ],
      requires_approval: true,
      approval_reasons: ["Touches locked slot", "Requires Protected Node"],
      status: "proposed",
      created_at: "2026-12-01T00:00:00Z",
    };

    const project = makeProject({
      chat_history: [
        {
          turn_id: "t1",
          role: "assistant",
          content: "Proposed prompt polish and render.",
          model: "local-writer",
          engine_id: "writer-1",
          mode: "showrunner",
          elapsed_sec: 1.2,
          reasoning: "Checked slot lock",
          tool_trace: [{ name: "inspect_page", ok: true, summary: "Read P1" }],
          plan_id: "plan_99",
          created_at: "2026-12-01T00:00:00Z",
        },
      ],
      action_plans: [plan],
    });

    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={1}
        activeSlotId="s1"
        lastPlanPreview={null}
        showrunnerStream={{
          active: true,
          currentStep: 2,
          thoughts: [{ step: 2, thought: "Checking page layout" }],
          tokens: "Evaluating panel 1",
          toolCalls: [
            {
              step: 2,
              tool_name: "inspect_page",
              arguments: { page_number: 1 },
              ok: true,
              summary: "Page 1 loaded",
              kind: "read",
            },
          ],
          latestPlan: null,
          autoApplied: false,
        }}
        onChangeAutonomy={async () => {}}
        onChangeWriterEngine={async () => {}}
        onSendChat={async () => {}}
        onApprovePlan={async () => ({ status: 200 })}
        onRejectPlan={async () => {}}
      />
    );

    expect(html).not.toContain("Slice 3 Preview — Manual Apply");
    expect(html).not.toContain("Non-Mutating Writer Workbench");
    expect(html).toContain('data-testid="showrunner-live-stream"');
    expect(html).toContain("Assistant · Step 2");
    expect(html).toContain("Working Live · Step 2");
    expect(html).toContain('data-testid="turn-tool-trace-t1"');
    expect(html).toContain("Activity (1)");
    expect(html).toContain('data-testid="plan-preview-card"');
    expect(html).toContain('data-testid="action-plan-plan_99"');
    expect(html).toContain("LOCKED");
    expect(html).toContain("PROTECTED");
    expect(html).toContain("Include locked/approved panels");
    expect(html).toContain('type="checkbox"');
    expect(html).toContain('data-testid="plan-approve-plan_99"');
    expect(html).toContain('data-testid="plan-reject-plan_99"');
  });

  it("renders SlotSheet VLM QA report, defects, warning, and QA controls on initial render", () => {
    const slotWithFailingQa = makeSlot({
      renders: [
        {
          render_id: "r1",
          image_path: "renders/p1_s1_r1.png",
          crop_512_path: null,
          width: 1024,
          height: 1024,
          seed: 42,
          engine_id: "blueprint-local",
          model: "sdxl",
          sampler: "DPM++ 2M",
          steps: 24,
          cfg_scale: 5.5,
          is_inpaint: false,
          qa_report: makeQaReport({
            passed: false,
            score: 54,
            vlm_warning: "Fallback CV mode active",
            finger_anatomy_ok: false,
            defects: ["extra_finger_left_hand"],
            reroll_recommended: true,
            notes: "Hand anatomy degraded.",
          }),
          created_at: "2026-12-01T00:00:00Z",
        },
      ],
    });

    const html = renderToStaticMarkup(
      <SlotSheet
        slug="demo-comic"
        pageNumber={1}
        slot={slotWithFailingQa}
        slotRole="Establishing Hero"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={false}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
        onRunSlotQa={async () => {}}
      />
    );

    expect(html).toContain('data-testid="slot-sheet-mobile"');
    expect(html).toContain('data-testid="slot-run-qa-toggle"');
    expect(html).toContain('data-testid="slot-run-qa-btn"');
    expect(html).toContain('data-testid="slot-qa-reroll-btn"');
    expect(html).toContain('data-testid="slot-qa-report"');
    expect(html).toContain('data-testid="slot-qa-score"');
    expect(html).toContain("54/100");
    expect(html).toContain("FAIL");
    expect(html).toContain("Fallback CV mode active");
    expect(html).toContain("extra_finger_left_hand");
    expect(html).toContain("Redraw Suggested");
    expect(html).toContain("Hand anatomy degraded.");
  });

  it("renders B5Canvas subtle QA badge and hit-target attributes", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );

    expect(html).toContain("QA 88");
    expect(html).toContain('data-qa-score="88"');
    expect(html).toContain('data-qa-passed="true"');
    expect(html).toContain('data-testid="qa-badge-s1"');
  });

  it("places QA badge without overlapping LOCKED badge on harem_ensemble_spread s2-s5 (290-292px wide)", () => {
    const haremMeta: KomaTemplateMeta = {
      description: "Harem ensemble spread",
      is_cover: false,
      cover_role: null,
      slot_count: 5,
      inset_slots: [],
      slots: [
        {
          slot_id: "s1",
          role: "top_panoramic_anchor",
          bbox: [32, 68, 1248, 920],
          polygon: [
            [32, 68],
            [1248, 68],
            [1248, 896],
            [32, 920],
          ],
          is_inset: false,
          native_size: [1024, 704],
        },
        {
          slot_id: "s2",
          role: "bottom_col_1",
          bbox: [32, 932, 322, 1784],
          polygon: [
            [32, 938],
            [322, 932],
            [322, 1784],
            [32, 1784],
          ],
          is_inset: false,
          native_size: [640, 1152],
        },
        {
          slot_id: "s3",
          role: "bottom_col_2",
          bbox: [340, 924, 630, 1784],
          polygon: [
            [340, 930],
            [630, 924],
            [630, 1784],
            [340, 1784],
          ],
          is_inset: false,
          native_size: [640, 1152],
        },
        {
          slot_id: "s4",
          role: "bottom_col_3",
          bbox: [648, 916, 938, 1784],
          polygon: [
            [648, 922],
            [938, 916],
            [938, 1784],
            [648, 1784],
          ],
          is_inset: false,
          native_size: [640, 1152],
        },
        {
          slot_id: "s5",
          role: "bottom_col_4",
          bbox: [956, 908, 1248, 1784],
          polygon: [
            [956, 914],
            [1248, 908],
            [1248, 1784],
            [956, 1784],
          ],
          is_inset: false,
          native_size: [640, 1152],
        },
      ],
    };

    const slots: Record<string, Slot> = {};
    for (const meta of haremMeta.slots) {
      slots[meta.slot_id] = makeSlot({
        slot_id: meta.slot_id,
        panel_id: `p1_${meta.slot_id}`,
        locked: true,
        renders: [
          {
            render_id: `r_${meta.slot_id}`,
            image_path: `renders/p1_${meta.slot_id}.png`,
            crop_512_path: null,
            width: 640,
            height: 1152,
            seed: 42,
            engine_id: "blueprint-local",
            model: "sdxl",
            sampler: "DPM++ 2M",
            steps: 24,
            cfg_scale: 5.5,
            is_inpaint: false,
            qa_report: makeQaReport({ score: 88 }),
            created_at: "2026-12-01T00:00:00Z",
          },
        ],
      });
    }

    const page: Page = {
      page_number: 1,
      template_id: "harem_ensemble_spread",
      scene_header: "Ensemble",
      cover_meta: null,
      composite_path: null,
      slots,
      snapshots: [],
    };

    const html = renderToStaticMarkup(
      <B5Canvas
        slug="demo-comic"
        page={page}
        templateMeta={haremMeta}
        mode="view"
        activeSlotId="s2"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );

    interface RectBox {
      x: number;
      y: number;
      width: number;
      height: number;
    }

    const parseRect = (attrs: string): RectBox => {
      const num = (name: string) => {
        const m = attrs.match(new RegExp(`${name}="([\\d.]+)"`));
        return m ? Number(m[1]) : NaN;
      };
      return {
        x: num("x"),
        y: num("y"),
        width: num("width"),
        height: num("height"),
      };
    };

    const lockedRects = Array.from(
      html.matchAll(/<g><rect([^>]+?)(?:\/>|><\/rect>)<text[^>]*>LOCKED<\/text><\/g>/g)
    ).map((m) => parseRect(m[1]));

    const qaRects = Array.from(
      html.matchAll(/<g><rect([^>]+?)(?:\/>|><\/rect>)<text[^>]*>QA 88<\/text><\/g>/g)
    ).map((m) => parseRect(m[1]));

    expect(lockedRects).toHaveLength(5);
    expect(qaRects).toHaveLength(5);

    const intersects = (a: RectBox, b: RectBox) =>
      a.x < b.x + b.width &&
      a.x + a.width > b.x &&
      a.y < b.y + b.height &&
      a.y + a.height > b.y;

    for (let i = 0; i < 5; i++) {
      expect(intersects(lockedRects[i], qaRects[i])).toBe(false);
    }

    // s2..s5 (indices 1..4) drop QA below row 1 at y0 + 54 so it never overlaps LOCKED
    for (let i = 1; i <= 4; i++) {
      const slotMeta = haremMeta.slots[i];
      expect(qaRects[i].x).toBe(slotMeta.bbox[0] + 12);
      expect(qaRects[i].y).toBe(slotMeta.bbox[1] + 54);
    }
  });

  it("renders static muted indicator and Showrunner Trace label when stream.active is false", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={1}
        activeSlotId="s1"
        lastPlanPreview={null}
        showrunnerStream={{
          active: false,
          currentStep: 2,
          thoughts: [{ step: 2, thought: "Completed step 2" }],
          tokens: "",
          toolCalls: [
            {
              step: 2,
              tool_name: "inspect_page",
              arguments: { page_number: 1 },
              ok: true,
              summary: "Page 1 loaded",
              kind: "read",
            },
          ],
          latestPlan: null,
          autoApplied: false,
        }}
        onChangeAutonomy={async () => {}}
        onChangeWriterEngine={async () => {}}
        onSendChat={async () => {}}
        onApprovePlan={async () => ({ status: 200 })}
        onRejectPlan={async () => {}}
      />
    );

    expect(html).toContain('data-testid="showrunner-live-stream"');
    expect(html).toContain("Assistant Activity · Step 2");
    expect(html).not.toContain("Working Live");
    expect(html).not.toContain("animate-pulse");
  });

  it("renders honest TECH OK / TECH ! badges for deterministic QA and renders Audit Page toolbar button", () => {
    const project = makeProject();
    const techPassReport = makeQaReport({
      passed: true,
      score: 91,
      vlm_mode: "deterministic_local",
      vlm_model: null,
    });
    const slotS1 = project.pages[0].slots.s1;
    slotS1.renders[0].qa_report = techPassReport;

    const canvasHtml = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(canvasHtml).toContain("TECH OK");
    expect(canvasHtml).not.toContain("QA 91");

    const sheetHtml = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={slotS1}
        slotRole="Establishing Hero"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={false}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
        onRunSlotQa={async () => {}}
      />
    );
    expect(sheetHtml).toContain("CV CHECK ONLY");
    expect(sheetHtml).toContain("Local check only (AI visual check not run)");

    const toolbarHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl="/pdf"
        continuityUrl="/cont"
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onAuditPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
      />
    );
    expect(toolbarHtml).toContain('data-testid="toolbar-audit-page-btn"');
    expect(toolbarHtml).toContain("Audit Page");
  });

  it("hides SVG corner badges in clean View mode when showViewBadges=false except on failing, empty, or locked slots", () => {
    const projectClean = makeProject();
    const cleanHtml = renderToStaticMarkup(
      <B5Canvas
        slug={projectClean.slug}
        page={projectClean.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        showViewBadges={false}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    // SVG badge elements are omitted on rendered unlocked passing slots
    expect(cleanHtml).not.toContain(">QA 88</text>");
    expect(cleanHtml).not.toContain(">S1</text>");
    // Accessible sr-only metadata badge stays present
    expect(cleanHtml).toContain('data-testid="qa-badge-s1"');

    // Failing QA slot still displays its SVG badge visibly
    const projectFail = makeProject();
    projectFail.pages[0].slots.s1.renders[0].qa_report = makeQaReport({
      passed: false,
      score: 45,
      vlm_mode: "vision_critic",
      vlm_model: "qwen-vl",
    });
    const failHtml = renderToStaticMarkup(
      <B5Canvas
        slug={projectFail.slug}
        page={projectFail.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        showViewBadges={false}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(failHtml).toContain(">QA 45</text>");
    expect(failHtml).toContain(">S1</text>");

    // Empty / unrendered slot still shows slot tag
    const projectEmpty = makeProject();
    projectEmpty.pages[0].slots.s1.active_render_id = null;
    projectEmpty.pages[0].slots.s1.renders = [];
    const emptyHtml = renderToStaticMarkup(
      <B5Canvas
        slug={projectEmpty.slug}
        page={projectEmpty.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        showViewBadges={false}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(emptyHtml).toContain(">S1</text>");

    // Locked passing slot still shows slot tag, LOCKED, and QA badge
    const projectLocked = makeProject();
    projectLocked.pages[0].slots.s1.locked = true;
    const lockedHtml = renderToStaticMarkup(
      <B5Canvas
        slug={projectLocked.slug}
        page={projectLocked.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        showViewBadges={false}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(lockedHtml).toContain(">LOCKED</text>");
    expect(lockedHtml).toContain(">QA 88</text>");

    // CanvasToolbar renders badge toggle button
    const toolbarHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        showBadges={false}
        pdfPath={null}
        continuityPath={null}
        pdfUrl="/pdf"
        continuityUrl="/cont"
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
        onToggleBadges={() => {}}
      />
    );
    expect(toolbarHtml).toContain('data-testid="toolbar-toggle-badges-btn"');
    expect(toolbarHtml).toContain("Badges");
  });

  it("Track A: ProjectModal picks enabled non-blueprint engine by default on New Project tab", () => {
    const makeProbe = (engineId: string, adapter: EngineEntry["adapter"]): EngineEntry["last_probe"] => ({
      engine_id: engineId,
      adapter,
      status: "online",
      online: true,
      url: null,
      protocol: null,
      active_model: null,
      models: [],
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
      probed_at: "2026-12-02T00:00:00Z",
    });

    const bpOnly: EngineEntry[] = [
      {
        id: "blueprint-local",
        name: "Blueprint",
        role: "image",
        adapter: "blueprint",
        enabled: true,
        endpoint: null,
        secret_env: null,
        api_key_env: null,
        default_model: null,
        npu_cap_pct: 88,
        device_limits: null,
        guard_policy: null,
        extra: {},
        last_probe: makeProbe("blueprint-local", "blueprint"),
        approval: null,
      },
    ];
    expect(pickDefaultImageEngineId(bpOnly)).toBe("blueprint-local");

    const withDt: EngineEntry[] = [
      ...bpOnly,
      {
        id: "mac-drawthings",
        name: "Mac Draw Things",
        role: "image",
        adapter: "draw_things_grpc",
        enabled: true,
        endpoint: "workstation.local:7859",
        secret_env: null,
        api_key_env: null,
        default_model: "qwen.ckpt",
        npu_cap_pct: 88,
        device_limits: null,
        guard_policy: null,
        extra: {},
        last_probe: makeProbe("mac-drawthings", "draw_things_grpc"),
        approval: null,
      },
    ];
    expect(pickDefaultImageEngineId(withDt)).toBe("mac-drawthings");

    const modalHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[]}
        activeProject={null}
        templates={{
          establishing_5panel: TEMPLATE_META,
          turning_point_4panel: TEMPLATE_META,
          escalation_hero_insets: TEMPLATE_META,
          climax_resolution_spread: TEMPLATE_META,
          chapter_cover_splash: TEMPLATE_META,
          dialogue_duel_5panel: TEMPLATE_META,
          domino_contagion_insets: TEMPLATE_META,
          harem_ensemble_spread: TEMPLATE_META,
          front_cover_hero: TEMPLATE_META,
          back_cover_dossier: TEMPLATE_META,
          widescreen_3tier_cinema: TEMPLATE_META,
          splash_hero_2beat: TEMPLATE_META,
          asymmetric_6panel_grid: TEMPLATE_META,
          vertical_drop_3panel: TEMPLATE_META,
          silent_decompression_4panel: TEMPLATE_META,
          inset_bleed_reveal_3panel: TEMPLATE_META,
          full_bleed_splash_1panel: TEMPLATE_META,
          manga_4koma_strip: TEMPLATE_META,
          diagonal_shonen_clash_5panel: TEMPLATE_META,
          cinematic_9panel_grid: TEMPLATE_META,
          l_shape_anchor_4panel: TEMPLATE_META,
          panorama_and_beats_5panel: TEMPLATE_META,
          dual_parallel_split_6panel: TEMPLATE_META,
          spotlight_center_5panel: TEMPLATE_META,
          manga_action_slash_4panel: TEMPLATE_META,
          character_spotlight_3panel: TEMPLATE_META,
          dramatic_reveal_triptych_3panel: TEMPLATE_META,
          kinetic_shatter_6panel: TEMPLATE_META,
          golden_spiral_5panel: TEMPLATE_META,
          cinematic_flashback_4panel: TEMPLATE_META,
          cinema_anamorphic_4tier: TEMPLATE_META,
          radial_impact_5panel: TEMPLATE_META,
        }}
        engines={withDt}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(modalHtml).toContain('data-testid="new-project-image-engine"');
    expect(modalHtml).toContain("Mac Draw Things (draw_things_grpc)");
  });

  it("Track E: SlotSheet renders Inspect/Director tabs, Fix w/ Director, and Cast & Visual References card", () => {
    const project = makeProject({
      cast: {
        papa_bear: {
          id: "papa_bear",
          name: "Papa Bear",
          canonical_hair_lock: "large brown grizzly bear",
          negative_hair_bans: [],
          default_wardrobe: "blue plaid vest",
          accessories: "",
          lora_name: null,
          lora_strength: 0,
          sheet_paths: ["cast/papa_bear_sheet_1.png"],
          variant_sheets: {},
        },
      },
    });
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={project.pages[0].slots.s1}
        slotRole="Hero Panel"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        directorChatProps={{
          project,
          engines: [],
          lastPlanPreview: null,
          onChangeAutonomy: async () => {},
          onChangeWriterEngine: async () => {},
          onSendChat: async () => {},
        }}
        onPinCastSheet={async () => {}}
        onGenerateCastSheet={async () => {}}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
      />
    );
    expect(html).toContain('data-testid="slot-tab-inspect"');
    expect(html).toContain('data-testid="slot-tab-director"');
    expect(html).toContain('data-testid="slot-open-director-btn"');
    expect(html).toContain('data-testid="slot-references-card"');
    expect(html).toContain('data-testid="slot-cast-pill-papa_bear"');
    expect(html).toContain('data-testid="pin-panel-to-papa_bear"');
    expect(html).toContain('data-testid="slot-add-ref-panel-select"');

    // Missing sheet indicators when bound cast member has no rendered sheet
    const missingProj = makeProject({
      cast: {
        papa_bear: {
          ...project.cast.papa_bear,
          sheet_paths: [],
        },
      },
    });
    missingProj.pages[0].slots.s1.character_profile_ids = ["papa_bear"];
    const missingHtml = renderToStaticMarkup(
      <SlotSheet
        slug={missingProj.slug}
        pageNumber={1}
        slot={missingProj.pages[0].slots.s1}
        slotRole="Hero Panel"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={missingProj}
        directorChatProps={{
          project: missingProj,
          engines: [],
          lastPlanPreview: null,
          onChangeAutonomy: async () => {},
          onChangeWriterEngine: async () => {},
          onSendChat: async () => {},
        }}
        onPinCastSheet={async () => {}}
        onGenerateCastSheet={async () => {}}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
      />
    );
    expect(missingHtml).toContain('data-testid="slot-cast-nosheet-papa_bear"');
    expect(missingHtml).toContain('data-testid="slot-missing-sheets-hint"');
  });

  it("renders CanvasToolbar Cast button, 1-tap engine selector, and CastBibleModal cards/actions", () => {
    const papaBear: CastMember = {
      id: "papa_bear",
      name: "Papa Bear",
      canonical_hair_lock: "warm brown fur, tidy ears",
      negative_hair_bans: ["blue fur"],
      default_wardrobe: "crisp blue-striped ranger uniform with brass buttons",
      accessories: "wooden clipboard",
      lora_name: null,
      lora_strength: 0.75,
      sheet_paths: [],
      variant_sheets: {},
    };
    const mamaBear: CastMember = {
      id: "mama_bear",
      name: "Mama Bear",
      canonical_hair_lock: "chestnut fur, warm expression",
      negative_hair_bans: [],
      default_wardrobe: "emerald apron over cream blouse",
      accessories: "",
      lora_name: null,
      lora_strength: 0.75,
      sheet_paths: ["assets/cast/mama_bear_sheet.png"],
      variant_sheets: {},
    };
    const project = makeProject({
      default_image_engine_id: "mac-drawthings",
      cast: {
        papa_bear: papaBear,
        mama_bear: mamaBear,
      },
    });
    const engines: EngineEntry[] = [
      {
        id: "mac-drawthings",
        name: "Mac DrawThings",
        role: "image",
        adapter: "draw_things_grpc",
        enabled: true,
        endpoint: "127.0.0.1:7859",
        secret_env: null,
        api_key_env: null,
        default_model: "flux1-schnell",
        npu_cap_pct: 100,
        device_limits: null,
        guard_policy: null,
        extra: {},
        approval: null,
        active_render: null,
        last_probe: {
          engine_id: "mac-drawthings",
          adapter: "draw_things_grpc",
          status: "online",
          online: true,
          url: "127.0.0.1:7859",
          protocol: "grpc",
          active_model: "flux1-schnell",
          models: ["flux1-schnell"],
          vlm_models: [],
          loaded_models: ["flux1-schnell"],
          inventory: {},
          samplers: ["DPM++ 2M"],
          headroom: null,
          npu_used: null,
          npu_cap: null,
          npu_headroom: null,
          shared_secret_missing: false,
          wedged: false,
          error: null,
          details: {},
          probed_at: "2026-12-01T00:00:00Z",
        },
      },
    ];

    const toolbarHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        showBadges={false}
        pdfPath={null}
        continuityPath={null}
        pdfUrl="/pdf"
        continuityUrl="/cont"
        castCount={2}
        missingCastSheetCount={1}
        imageEngines={engines}
        activeImageEngineId="mac-drawthings"
        onOpenCastBible={() => {}}
        onChangeImageEngine={() => {}}
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
        onToggleBadges={() => {}}
      />
    );
    expect(toolbarHtml).toContain('data-testid="toolbar-cast-bible-btn"');
    expect(toolbarHtml).toContain("Cast (2)");
    expect(toolbarHtml).toContain('data-testid="toolbar-cast-missing-badge"');
    expect(toolbarHtml).toContain("1 no sheet");
    expect(toolbarHtml).toContain('data-testid="toolbar-image-engine-select"');

    const modalHtml = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={project}
        engines={engines}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onGenerateMissingSheets={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(modalHtml).toContain('data-testid="cast-bible-modal"');
    expect(modalHtml).toContain('data-testid="cast-sheet-engine-select"');
    expect(modalHtml).toContain('data-testid="cast-modal-gen-missing"');
    expect(modalHtml).toContain('data-testid="cast-card-papa_bear"');
    expect(modalHtml).toContain('data-testid="cast-card-mama_bear"');
    expect(modalHtml).toContain('data-testid="cast-modal-gen-papa_bear"');
    expect(modalHtml).toContain('data-testid="cast-modal-gen-mama_bear"');
  });

  it("renders Raw Art toolbar toggle, switches B5Canvas to per-slot SVG art, and renders ProjectModal telemetry toggle", () => {
    const project = makeProject();
    project.pages[0].composite_path = "pages/page_001.png";

    const tbHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        showBadges={false}
        showRawArt={true}
        pdfPath={null}
        continuityPath={null}
        pdfUrl="/pdf"
        continuityUrl="/cont"
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
        onToggleBadges={() => {}}
        onToggleRawArt={() => {}}
      />
    );
    expect(tbHtml).toContain('data-testid="toolbar-raw-art-toggle"');
    expect(tbHtml).toContain("Lettered");

    const rawCanvasHtml = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={project.pages[0]}
        templateMeta={TEMPLATE_META}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        showRawArt={true}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(rawCanvasHtml).not.toContain("/files/pages/page_001.png");
    expect(rawCanvasHtml).toContain("/files/renders/p1_s1_r1.png");

    const pmHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[
          {
            slug: project.slug,
            title: project.title,
            subtitle: project.subtitle,
            issue_badge: project.issue_badge,
            page_count: 1,
            autonomy_level: 3,
            updated_at: project.updated_at,
            created_at: project.created_at,
          },
        ]}
        activeProject={project}
        templates={{} as Record<any, any>}
        engines={[]}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(pmHtml).toContain('data-testid="project-telemetry-toggle"');
  });

  it("renders NO CHANGES badge on empty ActionPlans and amber warning on unverified mutation turns", () => {
    const noopPlan: ActionPlan = {
      plan_id: "plan_noop_1",
      summary: "No mutations staged (tiiny_ai)",
      autonomy_level: 1,
      actions: [],
      requires_approval: false,
      approval_reasons: [],
      status: "applied",
      created_at: "2026-12-02T00:00:00Z",
    };

    const project = makeProject({
      chat_history: [
        {
          turn_id: "turn_warn_1",
          role: "assistant",
          content: "⚠️ No changes were staged or applied (Showrunner called 0 tools).\n\nFixed!",
          model: "test-writer",
          engine_id: "writer-1",
          mode: "tiiny_ai",
          elapsed_sec: 1.0,
          reasoning: null,
          tool_trace: [],
          plan_id: "plan_noop_1",
          unverified_mutation_warning:
            "No changes were staged or applied (Showrunner called 0 tools).",
          created_at: "2026-12-02T00:00:00Z",
        },
      ],
      action_plans: [noopPlan],
    });

    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={[]}
        activePageNumber={4}
        activeSlotId="s3"
        lastPlanPreview={null}
        onChangeAutonomy={async () => {}}
        onChangeWriterEngine={async () => {}}
        onSendChat={async () => {}}
      />
    );

    expect(html).toContain('data-testid="turn-unverified-warning-turn_warn_1"');
    expect(html).toContain("No changes were staged or applied (Showrunner called 0 tools).");
    expect(html).toContain('data-testid="plan-noop-badge-plan_noop_1"');
    expect(html).toContain("NO CHANGES");
    expect(html).toContain("Read-only reply — no edits or renders were staged.");
  });

  it("renders toolbar model selector, effective slot model badge, and BLUEPRINT clarity instead of QA 92", () => {
    const engines: EngineEntry[] = [
      {
        id: "mac-drawthings",
        name: "Mac Draw Things",
        role: "image",
        adapter: "draw_things_grpc",
        enabled: true,
        endpoint: "127.0.0.1:7859",
        secret_env: null,
        api_key_env: null,
        default_model: "nova_anime_xl_f16.ckpt",
        npu_cap_pct: 88,
        device_limits: null,
        guard_policy: null,
        extra: {},
        last_probe: {
          engine_id: "mac-drawthings",
          adapter: "draw_things_grpc",
          status: "online",
          online: true,
          url: null,
          protocol: null,
          active_model: "nova_anime_xl_f16.ckpt",
          models: [],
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
          probed_at: "2026-12-02T00:00:00Z",
        },
        approval: null,
      },
    ];
    const models = [
      {
        file: "nova_anime_xl_f16.ckpt",
        name: "Nova-Anime-XL",
        family: "sdxl",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: true,
        source: "installed",
      },
      {
        file: "qwen_image_2.1_turbo_q8p.ckpt",
        name: "Qwen Image 2.1 Turbo",
        family: "qwen",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: false,
        source: "installed",
      },
    ];
    const tbHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl="/pdf"
        continuityUrl="/cont"
        imageEngines={engines}
        activeImageEngineId="mac-drawthings"
        activeImageModel="nova_anime_xl_f16.ckpt"
        imageEngineModels={models}
        onChangeImageEngine={() => {}}
        onChangeImageModel={() => {}}
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
      />
    );
    expect(tbHtml).toContain('data-testid="toolbar-image-model-select"');
    expect(tbHtml).toContain("Nova-Anime-XL");
    expect(tbHtml).toContain("Qwen Image 2.1 Turbo");

    const project = makeProject();
    const bpSlot = {
      ...project.pages[0].slots.s1,
      engine_id: null,
      renders: [
        {
          ...project.pages[0].slots.s1.renders[0],
          engine_id: "blueprint-local",
          model: "blueprint-grid-v1",
          qa_report: makeQaReport({
            score: 92,
            passed: true,
            vlm_mode: "deterministic_local",
            vlm_model: null,
          }),
        },
      ],
    };
    const ssHtml = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={bpSlot}
        slotRole="Establishing"
        engines={engines}
        defaultImageEngineId="mac-drawthings"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
      />
    );
    expect(ssHtml).toContain('data-testid="slot-effective-model-badge"');
    expect(ssHtml).toContain("nova_anime_xl_f16.ckpt");
    expect(ssHtml).toContain("BLUEPRINT");
    expect(ssHtml).not.toContain("92/100");
  });

  it("renders Audit Sheet VLM QA button in CastBibleModal when a cast member has a reference sheet", () => {
    const projectWithCast = makeProject({
      cast: {
        lyra: {
          id: "lyra",
          name: "Captain Lyra",
          canonical_hair_lock: "auburn ponytail, green eyes",
          default_wardrobe: "crimson pilot jacket",
          accessories: "cybernetic left arm",
          negative_hair_bans: [],
          art_style: "graphic novel",
          sheet_layout: "turnaround",
          sheet_pose: "a_pose",
          sheet_notes: "",
          lora_name: null,
          lora_strength: 0.7,
          sheet_paths: ["cast/lyra_turnaround.png"],
          variant_sheets: {},
          sheet_generation_count: 1,
        },
      },
    });
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={projectWithCast}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(html).toContain('data-testid="cast-modal-audit-lyra"');
    expect(html).toContain("Audit Sheet");
  });

  it("displays persisted latest_sheet_qa verdict and Auto-Healed badge immediately in CastBibleModal", () => {
    const projectWithPersistedQa = makeProject({
      cast: {
        barnaby: {
          id: "barnaby",
          name: "Barnaby Pig",
          canonical_hair_lock: "plump pink piglet",
          default_wardrobe: "blue overalls",
          accessories: "yellow hard hat",
          negative_hair_bans: [],
          art_style: "graphic novel",
          sheet_layout: "portrait",
          sheet_pose: "a_pose",
          sheet_notes: "",
          lora_name: null,
          lora_strength: 0.7,
          sheet_paths: ["cast/barnaby_sheet_healed.png"],
          variant_sheets: {},
          sheet_generation_count: 1,
          latest_sheet_qa: {
            passed: true,
            score: 94,
            vlm_mode: "tiiny_vlm",
            vlm_model: "abliterated-vlm",
            effective_layout: "portrait",
            figure_count: 1,
            row_count: 1,
            layout_ok: true,
            studio_background_ok: true,
            full_body_ok: true,
            trait_adherence_ok: true,
            view_consistency_ok: true,
            art_quality_ok: true,
            width: 832,
            height: 1216,
            studio_bg_cv_ok: true,
            defects: [],
            reroll_recommended: false,
            notes: "Clean single full-body portrait on pure white studio backdrop.",
            sheet_path: "cast/barnaby_sheet_healed.png",
            auto_healed: true,
            heal_action: "fallback_portrait (replaced failed initial 2x3 grid)",
          },
        },
      },
    });
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={projectWithPersistedQa}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(html).toContain('data-testid="cast-sheet-qa-barnaby"');
    expect(html).toContain('data-testid="cast-sheet-healed-barnaby"');
    expect(html).toContain("Auto-Healed");
    expect(html).toContain("94/100");
    expect(html).toContain("fallback_portrait");
  });

  it("hides stale latest_sheet_qa when active sheet_paths[0] points to a different sheet", () => {
    const projectWithStaleQa = makeProject({
      cast: {
        barnaby: {
          id: "barnaby",
          name: "Barnaby Pig",
          canonical_hair_lock: "plump pink piglet",
          default_wardrobe: "blue overalls",
          accessories: "yellow hard hat",
          negative_hair_bans: [],
          art_style: "graphic novel",
          sheet_layout: "portrait",
          sheet_pose: "a_pose",
          sheet_notes: "",
          lora_name: null,
          lora_strength: 0.7,
          sheet_paths: ["cast/barnaby_new_pinned.png"],
          variant_sheets: {},
          sheet_generation_count: 2,
          latest_sheet_qa: {
            passed: true,
            score: 96,
            vlm_mode: "tiiny_vlm",
            vlm_model: "abliterated-vlm",
            effective_layout: "portrait",
            figure_count: 1,
            row_count: 1,
            layout_ok: true,
            studio_background_ok: true,
            full_body_ok: true,
            trait_adherence_ok: true,
            view_consistency_ok: true,
            art_quality_ok: true,
            width: 832,
            height: 1216,
            studio_bg_cv_ok: true,
            defects: [],
            reroll_recommended: false,
            notes: "Old sheet report.",
            sheet_path: "cast/barnaby_old_sheet.png",
            auto_healed: true,
            heal_action: "fallback_portrait",
          },
        },
      },
    });
    const html = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={projectWithStaleQa}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(html).not.toContain('data-testid="cast-sheet-qa-barnaby"');
    expect(html).not.toContain("Old sheet report.");
  });

  it("excludes chat LLMs and semantic router services from CanvasToolbar image model dropdown", () => {
    const html = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl=""
        continuityUrl=""
        activeImageEngineId="local-tiiny"
        activeImageModel="huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo"
        imageEngineModels={[
          {
            file: "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            name: "huihui-ai/Huihui-Ornith-1.5-35B-A3B-abliterated-Turbo",
            family: "vlm",
            asset_kind: "checkpoint",
            media_type: "text",
            installed: true,
            loaded: true,
            source: "installed",
          },
          {
            file: "vllm-sr/d3-lite",
            name: "vllm-sr/d3-lite",
            family: "tiiny",
            asset_kind: "checkpoint",
            media_type: "image",
            installed: true,
            loaded: true,
            source: "installed",
          },
          {
            file: "Tongyi-MAI/Z-Image-Turbo",
            name: "Tongyi-MAI/Z-Image-Turbo",
            family: "tiiny",
            asset_kind: "checkpoint",
            media_type: "image",
            installed: true,
            loaded: true,
            source: "installed",
          },
          {
            file: "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            name: "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
            family: "tiiny",
            asset_kind: "checkpoint",
            media_type: "image",
            installed: true,
            loaded: false,
            source: "installed",
          },
        ]}
        onChangeImageModel={() => {}}
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
      />
    );
    expect(html).toContain('data-testid="toolbar-image-model-select"');
    expect(html).toContain("Engine Auto Model");
    expect(html).toContain("Tongyi-MAI/Z-Image-Turbo");
    expect(html).toContain("abenzerps/Qwen-Image-2.1-Uncensored-Quantized");
    expect(html).not.toContain("Huihui-Ornith");
    expect(html).not.toContain("vllm-sr/d3-lite");
  });

  it("renders stackable +60m and 24h Protected Node lease controls in EnginesDrawer", () => {
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[
          {
            id: "protected-gpu",
            name: "Protected GPU Node",
            role: "image",
            adapter: "draw_things_grpc",
            enabled: true,
            endpoint: "127.0.0.1:7859",
            secret_env: null,
            api_key_env: null,
            default_model: "qwen_image_2.1_turbo_q8p.ckpt",
            npu_cap_pct: 88,
            device_limits: null,
            guard_policy: {
              headroom_url: "http://127.0.0.1:7865/status",
              min_free_gb: 6,
              safety_margin_gb: 6,
              require_ac: true,
              require_lid_open: true,
              reject_large_llm_gb: 4,
              require_human_approval: true,
              max_lease_minutes: 1440,
            },
            extra: {},
            last_probe: {
              engine_id: "protected-gpu",
              adapter: "draw_things_grpc",
              status: "online",
              online: true,
              url: "grpc+tls://127.0.0.1:7859",
              protocol: "grpc",
              active_model: "qwen_image_2.1_turbo_q8p.ckpt",
              models: ["qwen_image_2.1_turbo_q8p.ckpt"],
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
              probed_at: "2026-12-11T15:00:00Z",
            },
            approval: {
              approved: true,
              scope: "window",
              panel_id: null,
              job_id: null,
              expires_at: null,
              granted_at: null,
              granted_by: "human_ui",
              revoked_at: null,
              revoked_reason: "",
              seconds_remaining: 300 * 60,
              cancelled_streams: null,
            },
            active_render: null,
          },
        ]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(html).toContain('data-testid="approve-window-protected-gpu"');
    expect(html).toContain("+60m");
    expect(html).toContain('data-testid="approve-window-8h-protected-gpu"');
    expect(html).toContain('data-testid="approve-window-max-protected-gpu"');
    expect(html).toContain("24h");
    expect(html).toContain("5h / 24h max");
  });
});

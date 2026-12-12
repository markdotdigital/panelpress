import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CanvasToolbar } from "./CanvasToolbar";
import { ChapterStudioModal } from "./ChapterStudioModal";
import type { ChapterProductionJob, ProjectState } from "../types/api";

function makeChapterProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "neon-ch1",
    title: "Neon Meridian",
    subtitle: "Chapter 1",
    issue_badge: "CH #01",
    synopsis: "A cyber-noir courier run across 8 pages.",
    autonomy_level: 5,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: "tiiny-writer",
    render_mode: "color",
    reading_direction: "ltr",
    cast: {},
    locations: {
      canal_dock: {
        id: "canal_dock",
        name: "Canal Nine Dock",
        visual_description: "Wet concrete seawall with holographic koi banners",
        lighting_mood: "cyan and magenta neon rain",
        art_style: "35mm cyberpunk film still",
        sheet_paths: ["locations/canal_dock_plate_1.png"],
        notes: "",
      },
    },
    chapter_outline: [
      {
        scene_id: "sc_1",
        act: 1,
        title: "Rain on Canal Nine",
        page_start: 2,
        page_end: 3,
        location_id: "canal_dock",
        character_ids: ["vex"],
        dramatic_goal: "Deliver the encrypted drive intact",
        pacing_mode: "decompressed",
        beat_summary: "",
      },
    ],
    continuity: {
      current_time_of_day: "02:15 AM",
      weather: "heavy rain",
      active_location_id: "canal_dock",
      character_states: { vex: "soaked coat, holding glass drive" },
      plot_facts: ["Tracer detected inside drive"],
      last_updated_page: 2,
    },
    pages: [
      {
        page_number: 1,
        template_id: "front_cover_hero",
        scene_header: "COVER",
        cover_meta: null,
        composite_path: null,
        slots: {},
        snapshots: [],
      },
      {
        page_number: 2,
        template_id: "establishing_5panel",
        scene_header: "CANAL NINE",
        cover_meta: null,
        composite_path: null,
        slots: {},
        snapshots: [],
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:00:00Z",
  };
}

function makePausedApprovalJob(): ChapterProductionJob {
  return {
    job_id: "chjob_abc123",
    slug: "neon-ch1",
    status: "paused_approval",
    stage: "render_pages",
    routing_mode: "hybrid",
    engine_id: null,
    run_qa: true,
    max_autofix_per_slot: 1,
    run_audio: true,
    export_pdf: true,
    force_rerender: false,
    page_start: null,
    page_end: null,
    total_steps: 24,
    completed_steps: 10,
    current_page: 3,
    current_slot_id: "s2",
    current_model: "flux_3_klein_q8p.ckpt",
    current_message: "Waiting for human engine approval",
    completed_slots: ["p1_s1", "p2_s1"],
    qa_audited_slots: [],
    qa_autofixed_slots: [],
    qa_warnings: [],
    paused_reason: "Approval lease expired",
    paused_engine_id: "mac-drawthings",
    error: null,
    started_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:10:00Z",
    finished_at: null,
  };
}

describe("ChapterStudioModal & Toolbar Chapter Controls", () => {
  it("renders ChapterStudioModal production progress and paused_approval banner", () => {
    const html = renderToStaticMarkup(
      <ChapterStudioModal
        open={true}
        onClose={vi.fn()}
        project={makeChapterProject()}
        engines={[]}
        chapterJob={makePausedApprovalJob()}
        cacheBust={123}
        onChapterJobChange={vi.fn()}
        onProjectUpdated={vi.fn()}
        onOpenEngineApproval={vi.fn()}
        onToast={vi.fn()}
      />
    );
    expect(html).toContain("PanelPress Chapters");
    expect(html).toContain("paused_approval");
    expect(html).toContain("10 / 24 (42%)");
    expect(html).toContain("Approval lease expired");
    expect(html).toContain("Resume Checkpoint");
    expect(html).toContain("Outline &amp; Continuity (1)");
    expect(html).toContain("Location Bible (1)");
  });

  it("renders Chapters button badge on CanvasToolbar when chapter job needs approval", () => {
    const html = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl=""
        continuityUrl=""
        onComposite={vi.fn()}
        onBlueprintPage={vi.fn()}
        onRenderPage={vi.fn()}
        onExportPdf={vi.fn()}
        onExportContinuity={vi.fn()}
        onOpenCoverMeta={vi.fn()}
        onOpenChapterStudio={vi.fn()}
        chapterJob={makePausedApprovalJob()}
      />
    );
    expect(html).toContain("Chapters");
    expect(html).toContain("APPROVAL");
  });
});

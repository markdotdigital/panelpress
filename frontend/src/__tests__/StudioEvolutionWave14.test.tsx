import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import {
  EnginesDrawer,
  OPEN_DIFFUSERS_WORKER_MODELS,
  resolveAdapterSelectionDefaults,
  resolveOpenDiffusersPreset,
} from "../components/EnginesDrawer";
import { TelemetryDrawer } from "../components/TelemetryDrawer";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import { TopBar } from "../components/TopBar";
import type { EngineEntry, ProjectState, ProjectSummary } from "../types/api";

function makeProject(slug = "wave14-cockpit-demo", title = "Zero Meridian"): ProjectState {
  return {
    schema_version: 1,
    slug,
    title,
    subtitle: "Issue #15",
    issue_badge: "ISSUE #15",
    synopsis: "A rooftop dialogue showdown.",
    chat_history: [],
    autonomy_level: 2,
    writing_pacing: "co_write",
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    default_tts_engine_id: "local-chatterbox",
    cast: {},
    locations: {},
    chapter_outline: [],
    continuity: {
      current_time_of_day: "midnight",
      weather: "neon rain",
      active_location_id: null,
      character_states: {},
      plot_facts: ["The spire gate is sealed."],
      last_updated_page: 1,
    },
    pages: [
      {
        page_number: 1,
        template_id: "escalation_hero_insets",
        scene_header: "Rooftop Standoff",
        cover_meta: null,
        composite_path: null,
        critic_report: null,
        slots: {
          s1: {
            slot_id: "s1",
            panel_id: "p1_s1",
            panel_type: "character",
            shot_scale: "medium_shot",
            chunks: ["Nova stands on wet neon rooftop", "", "", ""],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.75,
            crop_center: [0.5, 0.35],
            approval_state: "draft",
            locked: false,
            active_render_id: null,
            renders: [],
            balloons: [
              {
                id: "b1",
                speaker: "Nova",
                text: "You're late.",
                style: "speech",
                position: "auto",
                coords: [0.1, 0.1, 0.5, 0.3],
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
          },
        },
        snapshots: [],
      },
    ],
    director_notes: "",
    worldbook: [],
    worldbook_max_chars: 3000,
    authors_note: { content: "", depth: 2, enabled: true, plain_text_only: true },
    suggest_story_options: true,
    render_mode: "color",
    reading_direction: "ltr",
    telemetry_enabled: true,
    dialogue_font: "comic_neue",
    sfx_font: "luckiest_guy",
    title_font: "bangers",
    style_preset: "vaporwave_dreamscape",
    pdf_path: null,
    cbz_path: null,
    webtoon_zip_path: null,
    continuity_sheet_path: null,
    updated_at: "2026-12-29T13:30:00Z",
    created_at: "2026-12-29T13:30:00Z",
  };
}

describe("Wave 14: Studio Cockpit, Open Diffusers Preset & Enhanced Episode Reel", () => {
  it("resolveOpenDiffusersPreset configures clean-room openai_image defaults while keeping human approval guard ON", () => {
    const preset = resolveOpenDiffusersPreset();
    expect(preset.adapter).toBe("openai_image");
    expect(preset.role).toBe("image");
    expect(preset.endpoint).toBe("http://127.0.0.1:8000/v1");
    expect(preset.defaultModel).toBe("Alpha-VLLM/Lumina-Image-2.0");
    // Protected Node human-only invariant: guard stays enabled by default
    expect(preset.showGuard).toBe(true);
    expect(preset.requireApproval).toBe(true);
    expect(preset.rejectLargeLlmGb).toBe(0);
    expect(preset.maxLeaseMinutes).toBe(240);

    // Deduplicates engine ID when open-diffusers-worker already exists
    const deduped = resolveOpenDiffusersPreset(undefined, [
      "open-diffusers-worker",
      "open-diffusers-worker-2",
    ]);
    expect(deduped.id).toBe("open-diffusers-worker-3");

    // Switching adapter away from Open Diffusers preset clears localhost endpoint & HF model ID
    const switchedToFal = resolveAdapterSelectionDefaults("fal_ai", {
      endpoint: preset.endpoint,
      apiKeyEnv: preset.apiKeyEnv,
      defaultModel: preset.defaultModel,
    });
    expect(switchedToFal.endpoint).toBe("https://queue.fal.run");
    expect(switchedToFal.defaultModel).toBe("fal-ai/flux-pro/kontext");

    const sanaPreset = resolveOpenDiffusersPreset(
      "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    );
    expect(sanaPreset.defaultModel).toBe(
      "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    );
    expect(OPEN_DIFFUSERS_WORKER_MODELS.some((m) => m.id.includes("SANA1.5"))).toBe(true);
  });

  it("renders Studio Cockpit tabs (Activity, Diagnostics, Live Stream) with accessible tablist and live SSE events", () => {
    const project = makeProject();
    const htmlActivity = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={vi.fn()}
        activeProject={project}
        sseConnected={true}
        liveEvents={[
          {
            id: "ev_1",
            event: "page.critic_completed",
            ts: "2026-12-29T13:40:00Z",
            data: { page_number: 1, qa_score: 98 },
          },
        ]}
        onJumpToPage={vi.fn()}
        onAutoPolishPage={vi.fn()}
      />
    );
    expect(htmlActivity).toContain('role="tablist"');
    expect(htmlActivity).toContain('data-testid="cockpit-tab-activity"');
    expect(htmlActivity).toContain('data-testid="cockpit-tab-diagnostics"');
    expect(htmlActivity).toContain('data-testid="cockpit-tab-live"');
    // Default activity tab remains backwards-compatible
    expect(htmlActivity).toContain('data-testid="telemetry-scope-project"');
    expect(htmlActivity).toContain('data-testid="telemetry-clear-btn"');

    const htmlLive = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={vi.fn()}
        activeProject={project}
        initialTab="live"
        sseConnected={true}
        liveEvents={[
          {
            id: "ev_2",
            event: "video.export.progress",
            ts: "2026-12-29T13:41:00Z",
            data: { stage: "encoding_mp4", progress_pct: 64 },
          },
          {
            id: "ev_3",
            event: "page.critic_completed",
            ts: "2026-12-29T13:41:05Z",
            data: { page_number: 1, score: 96, passed: true },
          },
          {
            id: "ev_4",
            event: "render.signpost",
            ts: "2026-12-29T13:41:10Z",
            data: { slot_id: "s2", step: 8, total_steps: 20 },
          },
        ]}
        onClearLiveEvents={vi.fn()}
      />
    );
    expect(htmlLive).toContain("Live SSE Connected");
    expect(htmlLive).toContain('data-testid="cockpit-live-event-row"');
    expect(htmlLive).toContain("video.export.progress");
    expect(htmlLive).toContain("64%");
    expect(htmlLive).toContain("Score 96");
    expect(htmlLive).toContain("step 8/20");

    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={project}
        studioView="canvas"
        onChangeView={vi.fn()}
        dotStatus="online"
        liveEventCount={3}
        onOpenProjects={vi.fn()}
        onOpenEngines={vi.fn()}
        onOpenActivity={vi.fn()}
      />
    );
    expect(topBarHtml).toContain('data-testid="topbar-live-dot"');
  });

  it("renders Enhanced Episode Reel with chapter sequence numbers, bumper controls, and EnginesDrawer preset hook", () => {
    const project = makeProject("chapter-1", "Chapter One");
    const projects: ProjectSummary[] = [
      {
        slug: "chapter-1",
        title: "Chapter One",
        subtitle: "",
        issue_badge: "ISSUE #1",
        page_count: 1,
        autonomy_level: 2,
        updated_at: "2026-12-29T13:30:00Z",
        created_at: "2026-12-29T13:30:00Z",
      },
      {
        slug: "chapter-2",
        title: "Chapter Two",
        subtitle: "",
        issue_badge: "ISSUE #2",
        page_count: 1,
        autonomy_level: 2,
        updated_at: "2026-12-29T13:31:00Z",
        created_at: "2026-12-29T13:31:00Z",
      },
    ];
    const playerHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={project}
        projects={projects}
        engines={[]}
        cacheBust={1}
        pdfUrl="/api/projects/chapter-1/files/exports/chapter-1.pdf"
        onProjectUpdated={vi.fn()}
      />
    );
    expect(playerHtml).toContain('data-testid="episode-reel-section"');
    expect(playerHtml).toContain('data-testid="reel-chapter-row-chapter-1"');
    expect(playerHtml).toContain("#1");
    expect(playerHtml).toContain('data-testid="reel-bumpers-toggle"');
    expect(playerHtml).toContain('data-testid="reel-bumper-sec"');

    const engines: EngineEntry[] = [];
    const enginesHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={vi.fn()}
        engines={engines}
        onProbeEngine={vi.fn()}
        onToggleEnabled={vi.fn()}
        onDeleteEngine={vi.fn()}
        onCreateEngine={vi.fn()}
        onApproveEngine={vi.fn()}
        onRevokeApproval={vi.fn()}
      />
    );
    expect(enginesHtml).toContain('data-testid="engines-drawer"');
  });
});

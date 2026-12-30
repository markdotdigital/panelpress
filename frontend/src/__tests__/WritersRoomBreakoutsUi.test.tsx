import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import * as api from "../api/client";
import { CastBibleModal } from "../components/CastBibleModal";
import { ChapterStudioModal } from "../components/ChapterStudioModal";
import { ComicPlayerModal } from "../components/ComicPlayerModal";
import { EnginesDrawer, resolveAdapterSelectionDefaults } from "../components/EnginesDrawer";
import { PageStrip } from "../components/PageStrip";
import { SlotSheet } from "../components/SlotSheet";
import { TelemetryDrawer } from "../components/TelemetryDrawer";
import type { KomaTemplateId, KomaTemplateMeta, ProjectState, Slot } from "../types/api";

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p2_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Nova leans forward", "trench coat", "tight expression", "ink"],
    negative_prompt: "",
    character_profile_ids: ["nova"],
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
    balloons: [
      {
        id: "b1",
        speaker: "Nova",
        text: "Check the lock.",
        style: "speech",
        position: "auto",
        coords: null,
        lock_coords: false,
        tail_target: null,
        cross_gutter: true,
      },
    ],
    captions: [
      {
        id: "c1",
        text: "02:14 AM.",
        position: "auto",
        coords: null,
        lock_coords: false,
        cross_gutter: false,
      },
    ],
    sfx: [
      {
        id: "x1",
        text: "KRAK!",
        position: "auto",
        coords: null,
        color: "#E5484D",
        outline_color: "#10131A",
        cross_gutter: true,
      },
    ],
    breakout_edges: ["top"],
    breakout_strength: 0.72,
    ...overrides,
  };
}

function makeProject(): ProjectState {
  const s1 = makeSlot();
  return {
    schema_version: 1,
    slug: "writers-room-ui",
    title: "THE GLASS OBSERVATORY",
    subtitle: "Issue #01",
    issue_badge: "ISSUE #01",
    synopsis: "A mystery.",
    chat_history: [],
    autonomy_level: 2,
    writing_pacing: "co_write",
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    default_tts_engine_id: "gemini-tts",
    cast: {
      nova: {
        id: "nova",
        name: "Nova Lin",
        canonical_hair_lock: "black bob",
        negative_hair_bans: [],
        default_wardrobe: "slate coat",
        accessories: "brass loupe",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
        cadence: "clipped 4-word fragments",
        subtext_avoidance: "never admits fear; pivots to gear tolerances",
        verbal_habits: ["Look.", "Two minutes."],
        never_says: ["You dare", "Too late"],
        sample_lines: ["Check the seal. Again.", "Leave the lantern."],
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
        template_id: "establishing_5panel",
        scene_header: "ROOFTOP",
        cover_meta: null,
        composite_path: null,
        dynamic_gutter_crossing: true,
        slots: { s1 },
        snapshots: [],
      },
    ],
    render_mode: "color",
    reading_direction: "ltr",
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-30T00:00:00Z",
    updated_at: "2026-12-30T00:00:00Z",
  };
}

describe("Milestone 3: Writers' Room, Breakouts, Cross-Gutter & Gemini TTS UI", () => {
  it("guards gemini_image and gemini_tts defaults cleanly in EnginesDrawer", () => {
    const geminiImg = resolveAdapterSelectionDefaults("gemini_image", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(geminiImg).toEqual({
      role: "image",
      endpoint: "https://generativelanguage.googleapis.com/v1beta",
      apiKeyEnv: "GEMINI_API_KEY",
      defaultModel: "gemini-2.5-flash-image",
    });

    const geminiTts = resolveAdapterSelectionDefaults("gemini_tts", geminiImg);
    expect(geminiTts).toEqual({
      role: "tts",
      endpoint: "https://generativelanguage.googleapis.com/v1beta",
      apiKeyEnv: "GEMINI_API_KEY",
      defaultModel: "gemini-2.5-flash-preview-tts",
    });

    const backToGeminiImg = resolveAdapterSelectionDefaults("gemini_image", geminiTts);
    expect(backToGeminiImg).toEqual(geminiImg);

    const switchedAway = resolveAdapterSelectionDefaults("draw_things_grpc", geminiTts);
    expect(switchedAway).toEqual({
      role: "image",
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });

    const drawerHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={vi.fn()}
        engines={[]}
        onProbeEngine={vi.fn()}
        onToggleEnabled={vi.fn()}
        onDeleteEngine={vi.fn()}
        onCreateEngine={vi.fn()}
        onApproveEngine={vi.fn()}
        onRevokeApproval={vi.fn()}
      />
    );
    expect(drawerHtml).toContain("AI Engines");
  });

  it("renders Cast Voice Fingerprints inside CastBibleModal Story Persona", () => {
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
    expect(html).toContain("Voice Fingerprints (Anti-Slop Subtext)");
    expect(html).toContain('data-testid="cast-cadence-nova"');
    expect(html).toContain('data-testid="cast-subtext-avoidance-nova"');
    expect(html).toContain('data-testid="cast-verbal-habits-nova"');
    expect(html).toContain('data-testid="cast-never-says-nova"');
    expect(html).toContain('data-testid="cast-sample-lines-nova"');
    expect(html).toContain("clipped 4-word fragments");
  });

  it("renders Cross Gutter checkboxes and Panel Frame Breakout controls in SlotSheet", () => {
    const project = makeProject();
    const slot = project.pages[0].slots.s1;
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={slot}
        slotRole="Wide anchor"
        engines={[]}
        defaultImageEngineId="blueprint-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        onClose={vi.fn()}
        onSaveSlot={vi.fn()}
        onToggleLock={vi.fn()}
        onRenderSlot={vi.fn()}
        onRecenterCrop={vi.fn()}
      />
    );
    expect(html).toContain('data-testid="slot-breakout-controls"');
    for (const edge of ["top", "bottom", "left", "right"]) {
      expect(html).toContain(`data-testid="slot-breakout-edge-${edge}"`);
    }
    expect(html).toContain('data-testid="slot-breakout-strength"');
    expect(html).toContain('data-testid="balloon-cross-gutter-0"');
    expect(html).toContain('data-testid="caption-cross-gutter-0"');
    expect(html).toContain('data-testid="sfx-cross-gutter-0"');
  });

  it("renders Writers' Room Slop Audit and Rewrite Dialogue buttons in TelemetryDrawer", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={vi.fn()}
        activeProject={project}
        initialTab="diagnostics"
      />
    );
    expect(html).toContain('data-testid="cockpit-slop-audit-btn"');
    expect(html).toContain('data-testid="cockpit-story-audit-btn"');
    expect(html).toContain('data-testid="cockpit-writers-room-rewrite-btn"');
  });

  it("renders PageStrip Dynamic Gutter Crossing toggle prop type cleanly and ComicPlayerModal shell", () => {
    const project = makeProject();
    const templates = {
      establishing_5panel: {
        description: "5 panels",
        is_cover: false,
        cover_role: null,
        slot_count: 1,
        inset_slots: [],
        slots: [],
      },
    } as unknown as Record<KomaTemplateId, KomaTemplateMeta>;
    const stripHtml = renderToStaticMarkup(
      <PageStrip
        slug={project.slug}
        pages={project.pages}
        activePageNumber={1}
        templates={templates}
        cacheBust={1}
        onSelectPage={vi.fn()}
        onAddPage={vi.fn()}
        onClonePage={vi.fn()}
        onDeletePage={vi.fn()}
        onMovePage={vi.fn()}
        onSwitchTemplate={vi.fn()}
        onToggleDynamicGutter={vi.fn()}
      />
    );
    expect(stripHtml).toContain('data-testid="page-options-btn"');

    const playerHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        pdfUrl="/api/projects/writers-room-ui/files/exports/out.pdf"
      />
    );
    expect(playerHtml).toContain('data-testid="export-audio-drama-btn"');
  });

  it("calls Writers' Room slop-audit and rewrite REST endpoints from api/client", async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      if (url.endsWith("/writers-room/story-audit")) {
        return new Response(
          JSON.stringify({
            ok: true,
            slug: "demo-issue",
            used_llm: true,
            engine_id: "local-brain",
            model: "qwen-small",
            combined_score: 88,
            clarity_score: 90,
            naturalness_score: 86,
            passed: true,
            deterministic: {
              passed: true,
              coherence_score: 90,
              issue_count: 0,
              slop_issue_count: 0,
              issues: [],
              metrics: {
                interior_page_count: 5,
                balloon_count: 14,
                total_spoken_words: 120,
                avg_words_per_page: 24.0,
                median_words_per_balloon: 8.5,
                mean_words_per_balloon: 8.6,
                short_fragment_pct: 14.3,
                silent_panel_pct: 33.3,
                has_story_spine: true,
                has_page_beats: true,
                sample_line_parrots: 0,
                speaker_mismatches: 0,
                unbridged_jumps: 0,
              },
            },
            cold_reader: {
              cold_reader_summary: "Clear stakes and natural exchanges.",
              llm_score: 86,
              passed: true,
              confusions: [],
              panel_defects: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.endsWith("/writers-room/slop-audit")) {
        return new Response(
          JSON.stringify({
            ok: true,
            slug: "demo-issue",
            audit: {
              passed: true,
              slop_issue_count: 0,
              balloon_count: 8,
              caption_count: 1,
              interior_slot_count: 12,
              silent_slot_count: 4,
              silent_panel_pct: 33.3,
              median_words_per_balloon: 6.0,
              mean_words_per_balloon: 6.2,
              issues: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          ok: true,
          slug: "demo-issue",
          dry_run: true,
          deterministic_only: true,
          engine_id: null,
          model: "deterministic-line-editor",
          editor_passes_run: 0,
          updated_slots: 12,
          merged_ellipsis_splits: 1,
          converted_narrator_leaks: 0,
          before: {
            passed: false,
            slop_issue_count: 1,
            balloon_count: 9,
            caption_count: 1,
            interior_slot_count: 12,
            silent_slot_count: 4,
            silent_panel_pct: 33.3,
            median_words_per_balloon: 6.0,
            mean_words_per_balloon: 6.4,
            issues: [],
          },
          after: {
            passed: true,
            slop_issue_count: 0,
            balloon_count: 8,
            caption_count: 1,
            interior_slot_count: 12,
            silent_slot_count: 4,
            silent_panel_pct: 33.3,
            median_words_per_balloon: 6.0,
            mean_words_per_balloon: 6.0,
            issues: [],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    });
    const prevFetch = globalThis.fetch;
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    try {
      const auditRes = await api.fetchSlopAudit("demo-issue");
      expect(auditRes.audit.silent_panel_pct).toBe(33.3);
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/demo-issue/writers-room/slop-audit",
        expect.anything()
      );

      const storyRes = await api.runStoryCoherenceAudit("demo-issue", { use_llm: true });
      expect(storyRes.combined_score).toBe(88);
      expect(storyRes.clarity_score).toBe(90);
      expect(storyRes.naturalness_score).toBe(86);
      expect(storyRes.passed).toBe(true);
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/demo-issue/writers-room/story-audit",
        expect.objectContaining({ method: "POST" })
      );

      const rwRes = await api.rewriteDialogueWritersRoom("demo-issue", {
        deterministic_only: true,
        dry_run: true,
        async_mode: true,
      });
      expect(rwRes.merged_ellipsis_splits).toBe(1);
      expect(rwRes.after.passed).toBe(true);
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/demo-issue/writers-room/rewrite",
        expect.objectContaining({
          method: "POST",
          body: expect.stringContaining('"async_mode":true'),
        })
      );
    } finally {
      globalThis.fetch = prevFetch;
    }
  });

  it("ChapterStudioModal exposes the opt-in 4-Pass Writers' Room Polish toggle", () => {
    const proj = makeProject();
    const html = renderToStaticMarkup(
      <ChapterStudioModal
        open={true}
        onClose={() => {}}
        project={proj}
        engines={[]}
        chapterJob={null}
        cacheBust={1}
        onChapterJobChange={() => {}}
        onProjectUpdated={() => {}}
        onToast={() => {}}
      />
    );
    expect(html).toContain('data-testid="chapter-writers-room-toggle"');
    expect(html).toContain("4-Pass Writers&#x27; Room Polish");
  });

  it("getPlaybackScript forwards dynamic_page_scores and patchPage forwards music_theme", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.includes("/playback/script")) {
        return new Response(
          JSON.stringify({
            ok: true,
            slug: "demo-issue",
            title: "Demo",
            voice_mode: "cast",
            reading_direction: "ltr",
            tts_model: "gemini-2.5-flash-preview-tts",
            beat_count: 0,
            spoken_count: 0,
            cached_count: 0,
            estimated_duration_sec: 0,
            dynamic_page_scores: false,
            page_music_themes: { "1": "noir_detective" },
            beats: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({ ok: true, page: makeProject().pages[0], project: makeProject() }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    });
    const prevFetch = globalThis.fetch;
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    try {
      const pb = await api.getPlaybackScript("demo-issue", {
        dynamicPageScores: false,
        musicTheme: "noir_detective",
      });
      expect(pb.dynamic_page_scores).toBe(false);
      expect(pb.page_music_themes?.["1"]).toBe("noir_detective");
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("dynamic_page_scores=false"),
        expect.anything()
      );

      await api.patchPage("demo-issue", 1, { music_theme: "tense_thriller" });
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/projects/demo-issue/pages/1",
        expect.objectContaining({
          method: "PATCH",
          body: expect.stringContaining('"music_theme":"tense_thriller"'),
        })
      );
    } finally {
      globalThis.fetch = prevFetch;
    }
  });
});

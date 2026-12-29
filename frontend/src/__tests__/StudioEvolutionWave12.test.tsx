import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { DEFAULT_STYLE_PRESETS } from "../components/ProjectModal";
import { StylePresetGallery } from "../components/StylePresetGallery";
import { StoryboardWizardModal } from "../components/StoryboardWizardModal";
import {
  ComicPlayerModal,
  MUSIC_SCORE_VOLUME,
  MUSIC_THEME_OPTIONS,
  syncMusicAudio,
  type AmbientAudioTarget,
} from "../components/ComicPlayerModal";
import { TopBar } from "../components/TopBar";
import type { KomaTemplateMeta, ProjectState, ProjectSummary } from "../types/api";

function makeProject(overrides: Partial<ProjectState> = {}): ProjectState {
  return {
    schema_version: 1,
    slug: "wave12-demo",
    title: "Meridian Echoes",
    subtitle: "Chapter 1",
    issue_badge: "SHOWCASE #11",
    synopsis: "An Art Deco noir mystery.",
    autonomy_level: 2,
    default_image_engine_id: "local-drawthings",
    default_writer_engine_id: "local-writer",
    default_tts_engine_id: "local-tts",
    style_preset: "art_deco_gilded_noir",
    cast: {},
    pages: [
      {
        page_number: 1,
        template_id: "cinema_anamorphic_4tier",
        scene_header: "Opening",
        composite_path: "pages/page_001.png",
        slots: {
          s1: {
            slot_id: "s1",
            panel_id: "p1_s1",
            panel_type: "character",
            shot_scale: "medium_shot",
            chunks: ["Detective in gilded lobby", "trenchcoat", "noir rays", "ink lineart"],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.75,
            crop_center: [0.5, 0.35],
            balloons: [
              {
                id: "b1",
                speaker: "Nora",
                text: "Three minutes before the eclipse.",
                style: "speech",
                position: "auto",
                coords: null,
                lock_coords: false,
                tail_target: null,
              },
            ],
            captions: [],
            sfx: [],
            renders: [],
            active_render_id: null,
            approval_state: "draft",
            locked: false,
            loras: [],
            seed: null,
            engine_id: null,
            model: null,
            sampler: null,
            steps: null,
            cfg_scale: null,
            clip_skip: null,
            shift: null,
            location_id: null,
          },
        },
        snapshots: [],
        cover_meta: null,
        critic_report: null,
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-29T00:00:00Z",
    updated_at: "2026-12-29T00:00:00Z",
    ...overrides,
  };
}

const SAMPLE_TEMPLATES: Record<string, KomaTemplateMeta> = {
  cinema_anamorphic_4tier: {
    description: "Four stacked ultra-widescreen strips.",
    is_cover: false,
    cover_role: null,
    slot_count: 4,
    inset_slots: [],
    slots: [
      { slot_id: "s1", role: "top_anamorphic_strip", bbox: [32, 68, 1248, 479], polygon: [[32, 68], [1248, 68], [1248, 479], [32, 479]], is_inset: false, native_size: [1280, 512] },
    ],
  },
  radial_impact_5panel: {
    description: "Four chevron shards with central impact inset.",
    is_cover: false,
    cover_role: null,
    slot_count: 5,
    inset_slots: ["s5"],
    slots: [
      { slot_id: "s5", role: "center_radial_impact_inset", bbox: [384, 640, 896, 1216], polygon: [[384, 640], [896, 640], [896, 1216], [384, 1216]], is_inset: true, native_size: [768, 832] },
    ],
  },
};

describe("Wave 12 Studio UI/UX upgrades", () => {
  it("renders all 31 style presets including vaporwave_dreamscape and botanical_illuminated_codex", () => {
    expect(DEFAULT_STYLE_PRESETS).toHaveLength(31);
    for (const p of DEFAULT_STYLE_PRESETS) {
      expect(p.page_chrome.gutter_color.toUpperCase()).toBe("#F4F5F8");
    }
    const html = renderToStaticMarkup(
      <StylePresetGallery
        presets={DEFAULT_STYLE_PRESETS}
        selectedId="vaporwave_dreamscape"
        onSelect={() => {}}
      />
    );
    expect(html).toContain('data-testid="style-card-vaporwave_dreamscape"');
    expect(html).toContain('data-testid="style-card-botanical_illuminated_codex"');
    expect(html).toContain("vhs chromatic bloom");
    expect(html).toContain("gilded parchment");
  });

  it("renders StoryboardWizardModal with native <dialog>, semantic form, and preview/build actions", () => {
    const html = renderToStaticMarkup(
      <StoryboardWizardModal
        open={true}
        onClose={() => {}}
        project={makeProject()}
        templates={SAMPLE_TEMPLATES}
        stylePresets={DEFAULT_STYLE_PRESETS}
        onProjectUpdated={() => {}}
      />
    );
    expect(html).toContain("<dialog");
    expect(html).not.toContain('role="dialog"');
    expect(html).not.toContain('aria-modal="true"');
    expect(html).toContain('data-testid="storyboard-wizard-modal"');
    expect(html).toContain('data-testid="storyboard-script-textarea"');
    expect(html).toContain('data-testid="storyboard-style-select"');
    expect(html).toContain('data-testid="storyboard-preview-btn"');
    expect(html).toContain('data-testid="storyboard-build-submit-btn"');
    expect(html).toContain("Vaporwave Dreamscape");
    expect(html).toContain("Illuminated Botanical Codex");
  });

  it("renders 4-channel Watch Mode mixer (Music Score + 10 themes) and Episode Reel stitcher", () => {
    expect(MUSIC_THEME_OPTIONS).toHaveLength(11); // Auto + 10 themes
    const project = makeProject();
    const projects: ProjectSummary[] = [
      {
        slug: "wave12-demo",
        title: "Meridian Echoes",
        subtitle: "Ch 1",
        issue_badge: "CH 1",
        page_count: 1,
        autonomy_level: 2,
        created_at: "2026-12-29T00:00:00Z",
        updated_at: "2026-12-29T00:00:00Z",
      },
      {
        slug: "wave12-ch2",
        title: "Meridian Echoes II",
        subtitle: "Ch 2",
        issue_badge: "CH 2",
        page_count: 1,
        autonomy_level: 2,
        created_at: "2026-12-29T00:00:00Z",
        updated_at: "2026-12-29T00:00:00Z",
      },
    ];
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={() => {}}
        project={project}
        projects={projects}
        cacheBust={1}
        pdfUrl="/api/projects/wave12-demo/files/exports/out.pdf"
      />
    );
    expect(html).toContain('data-testid="music-score-audio"');
    expect(html).toContain('data-testid="player-music-toggle"');
    expect(html).toContain('data-testid="mixer-music-gain"');
    expect(html).toContain('data-testid="mixer-music-theme-select"');
    expect(html).toContain("Art Deco Jazz Lounge");
    expect(html).toContain("Edo Shamisen &amp; Flute");
    expect(html).toContain('data-testid="episode-reel-section"');
    expect(html).toContain('data-testid="export-episode-reel-btn"');
  });

  it("syncMusicAudio ducks live musical score volume under speech and resets cleanly on close", () => {
    const play = vi.fn(() => Promise.resolve());
    const pause = vi.fn();
    const el: AmbientAudioTarget = {
      src: "",
      volume: 1,
      muted: false,
      paused: true,
      currentTime: 0,
      play,
      pause,
    };
    const srcRef = { current: "" };

    syncMusicAudio(el, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_abc.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: false,
      cacheBust: 7,
      currentSrcRef: srcRef,
    });
    expect(el.volume).toBeCloseTo(MUSIC_SCORE_VOLUME, 4);
    expect(el.src).toContain("score_abc.wav?cb=7");
    expect(play).toHaveBeenCalledTimes(1);

    // Speech active -> ducks to 34%
    syncMusicAudio(el, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_abc.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: true,
      cacheBust: 7,
      currentSrcRef: srcRef,
    });
    expect(el.volume).toBeCloseTo(MUSIC_SCORE_VOLUME * 0.34, 4);

    // Closed -> pauses and clears source ref
    syncMusicAudio(el, {
      open: false,
      isPlaying: false,
      musicBedUrl: "/api/projects/demo/files/audio/score_abc.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: false,
      cacheBust: 7,
      currentSrcRef: srcRef,
    });
    expect(pause).toHaveBeenCalled();
    expect(srcRef.current).toBe("");
  });

  it("renders TopBar Storyboard Wizard button on all viewports including mobile", () => {
    const html = renderToStaticMarkup(
      <TopBar
        project={makeProject()}
        studioView="canvas"
        onChangeView={() => {}}
        dotStatus="online"
        onOpenProjects={() => {}}
        onOpenEngines={() => {}}
        onOpenPlayer={() => {}}
        onOpenStoryboard={() => {}}
      />
    );
    expect(html).toContain('data-testid="topbar-storyboard-btn"');
    expect(html).toContain("Storyboard");
    expect(html).not.toMatch(/data-testid="topbar-storyboard-btn"[^>]*hidden sm:flex/);
  });

  it("renders Episode Reel picker for >12 projects with active project pinned first", () => {
    const active = makeProject({ slug: "proj-15", title: "Active Project Fifteen" });
    const manyProjects: ProjectSummary[] = Array.from({ length: 15 }, (_, idx) => ({
      slug: `proj-${idx + 1}`,
      title: idx === 14 ? "Active Project Fifteen" : `Chapter ${idx + 1}`,
      subtitle: "",
      issue_badge: `CH ${idx + 1}`,
      page_count: 1,
      autonomy_level: 2,
      created_at: "2026-12-29T00:00:00Z",
      updated_at: "2026-12-29T00:00:00Z",
    }));
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={() => {}}
        project={active}
        projects={manyProjects}
        cacheBust={1}
        pdfUrl="/api/projects/proj-15/files/exports/out.pdf"
      />
    );
    expect(html).toContain("1/12 selected");
    expect(html).toContain("Active Project Fifteen");
    expect(html).toContain("Chapter 14");
    expect(html.indexOf("Active Project Fifteen")).toBeLessThan(html.indexOf("Chapter 1"));
  });
});

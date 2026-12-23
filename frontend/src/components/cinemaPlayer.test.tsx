import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  AMBIENT_BED_VOLUME,
  buildSpreadPairs,
  ComicPlayerModal,
  computeCinemaCameraTransform,
  formatBeatDisplay,
  humanizeAmbientMood,
  shouldAutoHideWatchHud,
  startBeatAudioElement,
  syncAmbientAudio,
  type AmbientAudioTarget,
  type PrimaryAudioTarget,
} from "./ComicPlayerModal";
import { CastBibleModal } from "./CastBibleModal";
import { DirectorChatPane } from "./DirectorChatPane";
import { ProjectModal, STYLE_STARTER_CARDS } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import { TopBar } from "./TopBar";
import type { Page, PlaybackBeat, ProjectState, Slot } from "../types/api";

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
    expect(html).toContain('data-testid="ambient-bed-audio"');
    expect(html).toContain("loop");
    expect(html).toContain('data-testid="player-mode-cinema"');
    expect(html).toContain('data-testid="player-mode-spread"');
    expect(html).toContain('data-testid="player-voice-cast"');
    expect(html).toContain('data-testid="player-voice-single"');
    expect(html).toContain('data-testid="player-play-pause"');
    expect(html).toContain('data-testid="player-autoadvance-toggle"');
    expect(html).toContain('data-testid="player-ambient-toggle"');
    expect(html).toContain('role="toolbar"');
  });

  it("defaults to Watch Mode with floating HUD, collapsed settings drawer, and clean silent panels", () => {
    expect(
      shouldAutoHideWatchHud({
        open: true,
        isPlaying: true,
        settingsOpen: false,
        hudInteracting: false,
      })
    ).toBe(true);
    expect(
      shouldAutoHideWatchHud({
        open: true,
        isPlaying: false,
        settingsOpen: false,
        hudInteracting: false,
      })
    ).toBe(false);
    expect(
      shouldAutoHideWatchHud({
        open: true,
        isPlaying: true,
        settingsOpen: true,
        hudInteracting: false,
      })
    ).toBe(false);
    expect(
      shouldAutoHideWatchHud({
        open: true,
        isPlaying: true,
        settingsOpen: false,
        hudInteracting: true,
      })
    ).toBe(false);
    expect(
      shouldAutoHideWatchHud({
        open: false,
        isPlaying: true,
        settingsOpen: false,
        hudInteracting: false,
      })
    ).toBe(false);

    const silentBeat: PlaybackBeat = {
      beat_id: "b_silent",
      kind: "silent_panel",
      page_number: 2,
      template_id: "establishing_5panel",
      is_cover: false,
      cover_role: null,
      slot_id: "s1",
      panel_id: "p2_s1",
      speaker: "",
      cast_id: null,
      style: "speech",
      text: "",
      voice_instruct: "",
      cache_key: "silent_1",
      cached: true,
      audio_url: null,
      duration_sec: 2.0,
      panel_bbox: [0.02, 0.04, 0.48, 0.48],
      item_coords: null,
      page_image_url: "/api/projects/demo-noir/files/pages/page_2.png",
      panel_image_url: "/api/projects/demo-noir/files/renders/p2_s1.png",
    };

    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={makeProject()}
        cacheBust={1}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
        initialBeats={[silentBeat]}
      />
    );
    expect(html).toContain('data-testid="player-watch-hud"');
    expect(html).toContain('data-testid="player-settings-toggle"');
    expect(html).toContain('aria-expanded="false"');
    expect(html).toContain('data-testid="player-fullscreen-toggle"');
    expect(html).toContain('data-testid="player-captions-toggle"');
    expect(html).toContain('data-testid="player-mute-toggle"');
    expect(html).toMatch(/data-testid="player-settings-panel"[^>]*hidden=""/);
    expect(html).not.toContain('data-testid="player-panel-guide"');
    expect(html).not.toContain("(Silent dramatic beat)");
    expect(html).not.toContain('data-testid="player-active-line"');
    expect(html).toContain('data-testid="player-clips-status"');
    expect(html).toContain('data-testid="player-generate-missing-clips"');
    expect(html).toContain('data-testid="player-regenerate-clip"');
    expect(html).toMatch(/data-testid="player-browser-fallback-toggle"[^>]*aria-pressed="false"/);
    expect(html).toContain('data-testid="player-copy-watch-link"');

    const uncachedBeat: PlaybackBeat = {
      ...silentBeat,
      beat_id: "b_uncached",
      kind: "balloon",
      speaker: "Elena",
      text: "Check the gear ratio.",
      audio_url: null,
      cached: false,
    };
    const missingHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={makeProject()}
        cacheBust={1}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
        initialBeats={[uncachedBeat]}
      />
    );
    expect(missingHtml).toContain('data-testid="player-missing-clips-banner"');
    expect(missingHtml).toContain("0/1 voice clips ready");
    expect(missingHtml).toContain("Generate 1 missing clip");
    expect(missingHtml).toContain('data-testid="player-tts-engine-select"');

    const rtlProject = {
      ...makeProject(),
      reading_direction: "rtl" as const,
      locations: {
        skybridge_nine: {
          id: "skybridge_nine",
          name: "Sector Nine Skybridge",
          visual_description: "Wet bridge",
          lighting_mood: "Neon",
          ambient_mood: "rain_night",
          art_style: "",
          sheet_paths: [],
          notes: "",
        },
      },
    };
    const locBeat: PlaybackBeat = {
      ...silentBeat,
      location_id: "skybridge_nine",
      ambient_mood: "rain_night",
    };
    const rtlHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={rtlProject}
        engines={[
          {
            id: "openai-tts",
            name: "OpenAI TTS",
            role: "tts",
            adapter: "openai_tts",
            enabled: true,
            endpoint: "https://api.openai.com/v1",
            secret_env: "OPENAI_API_KEY",
            api_key_env: "OPENAI_API_KEY",
            default_model: "gpt-4o-mini-tts",
            npu_cap_pct: 100,
            device_limits: null,
            guard_policy: null,
            extra: {},
            last_probe: {
              engine_id: "openai-tts",
              adapter: "openai_tts",
              status: "online",
              online: true,
              url: "https://api.openai.com/v1",
              protocol: "https",
              active_model: "gpt-4o-mini-tts",
              models: ["gpt-4o-mini-tts"],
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
              probed_at: "2026-12-22T00:00:00Z",
            },
            approval: null,
          },
        ]}
        cacheBust={1}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
        initialBeats={[locBeat]}
      />
    );
    expect(rtlHtml).toContain('data-testid="player-rtl-badge"');
    expect(rtlHtml).toContain("Sector Nine Skybridge · Rain Night");
    expect(rtlHtml).toContain("OpenAI TTS (openai_tts)");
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
    expect(slotHtml).toContain("Repair &amp; Re-check (Keep Best)");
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
    expect(modalHtml).toContain('data-testid="starter-card-vice_sunset_gta"');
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

  it("renders SFX beats (speaker === ''), non-speech style cue pills, and ambient location badges", () => {
    const project = makeProject();
    const sfxBeat: PlaybackBeat = {
      beat_id: "b_0001",
      kind: "sfx",
      page_number: 2,
      template_id: "establishing_5panel",
      is_cover: false,
      cover_role: null,
      slot_id: "s1",
      panel_id: "p2_s1",
      speaker: "",
      cast_id: null,
      style: "speech",
      text: "Krak!",
      sfx_text: "KRAK",
      voice_instruct: "",
      cache_key: "sfx_abc123",
      cached: true,
      audio_url: "/api/projects/demo-noir/files/audio/sfx_abc123.wav",
      duration_sec: 0.52,
      location_id: "canal_dock",
      ambient_mood: "rainy neon dock",
      ambient_bed_url: "/api/projects/demo-noir/files/audio/amb_rain.wav",
      panel_bbox: [0.02, 0.04, 0.48, 0.48],
      item_coords: null,
      page_image_url: "/api/projects/demo-noir/files/pages/page_2.png",
      panel_image_url: "/api/projects/demo-noir/files/renders/p2_s1.png",
    };

    const sfxHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={7}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
        initialBeats={[sfxBeat]}
      />
    );
    expect(sfxHtml).toContain('data-testid="ambient-bed-audio"');
    expect(sfxHtml).toContain('data-testid="player-sfx-badge"');
    expect(sfxHtml).toContain("SFX · KRAK");
    expect(sfxHtml).toContain('data-testid="player-ambient-badge"');
    expect(sfxHtml).toContain("canal_dock · rainy neon dock");
    expect(sfxHtml).not.toContain('data-testid="player-style-cue"');

    const whisperBeat: PlaybackBeat = {
      ...sfxBeat,
      beat_id: "b_0002",
      kind: "balloon",
      speaker: "Rue",
      cast_id: "rue",
      style: "whisper",
      text: "Keep your head down.",
      sfx_text: undefined,
      cache_key: "tts_whisper",
      audio_url: "/api/projects/demo-noir/files/audio/tts_whisper.wav",
    };

    const whisperHtml = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={7}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
        initialBeats={[whisperBeat]}
      />
    );
    expect(whisperHtml).toContain('data-testid="player-style-cue"');
    expect(whisperHtml).toContain(">whisper<");
    expect(whisperHtml).not.toContain('data-testid="player-sfx-badge"');

    const speechDisplay = formatBeatDisplay({ ...whisperBeat, style: "speech" });
    expect(speechDisplay.styleCue).toBeNull();
    const shoutDisplay = formatBeatDisplay({ ...whisperBeat, style: "shout" });
    expect(shoutDisplay.styleCue).toBe("shout");
    const thoughtDisplay = formatBeatDisplay({ ...whisperBeat, style: "thought" });
    expect(thoughtDisplay.styleCue).toBe("thought");

    expect(humanizeAmbientMood("noir_interior")).toBe("Noir Interior");
    expect(humanizeAmbientMood("rainy neon dock")).toBe("rainy neon dock");
    const slugDisplay = formatBeatDisplay({
      ...whisperBeat,
      location_id: null,
      ambient_mood: "noir_interior",
    });
    expect(slugDisplay.ambientLabel).toBe("Noir Interior");
  });

  it("syncs ambient bed audio volume, mute, pause, close, and location source swaps without glitching", async () => {
    const playSpy = vi.fn(async () => {
      ambientEl.paused = false;
    });
    const pauseSpy = vi.fn(() => {
      ambientEl.paused = true;
    });
    const ambientEl: AmbientAudioTarget = {
      src: "",
      volume: 1,
      muted: false,
      paused: true,
      currentTime: 0,
      play: playSpy,
      pause: pauseSpy,
    };
    const currentSrcRef = { current: "" };

    // 1. Start playing in location A (unmuted -> volume 0.10)
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: true,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_dock.wav",
      muted: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.src).toBe("/api/projects/demo-noir/files/audio/amb_dock.wav?cb=12");
    expect(ambientEl.volume).toBe(AMBIENT_BED_VOLUME);
    expect(ambientEl.volume).toBe(0.1);
    expect(ambientEl.muted).toBe(false);
    expect(playSpy).toHaveBeenCalledTimes(1);

    // 2. Advance to a silent action panel or SFX beat in the SAME location: no src swap or replay glitch
    ambientEl.paused = false;
    ambientEl.currentTime = 1.8;
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: true,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_dock.wav",
      muted: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.currentTime).toBe(1.8);
    expect(playSpy).toHaveBeenCalledTimes(1);

    // 3. Mute -> volume drops to 0, muted true
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: true,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_dock.wav",
      muted: true,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.volume).toBe(0);
    expect(ambientEl.muted).toBe(true);

    // 4. Transition to location B (unmuted) -> swaps src cleanly & restarts bed
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: true,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_alley.wav",
      muted: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.src).toBe("/api/projects/demo-noir/files/audio/amb_alley.wav?cb=12");
    expect(ambientEl.currentTime).toBe(0);
    expect(ambientEl.volume).toBe(0.1);
    expect(playSpy).toHaveBeenCalledTimes(2);

    // 4b. Ambient toggle OFF -> pauses ambient bed and sets volume to 0
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: true,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_alley.wav",
      muted: false,
      enabled: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.volume).toBe(0);
    expect(pauseSpy).toHaveBeenCalledTimes(1);

    // 5. Pause -> pauses without clearing currentSrcRef
    syncAmbientAudio(ambientEl, {
      open: true,
      isPlaying: false,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_alley.wav",
      muted: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(pauseSpy).toHaveBeenCalledTimes(2);
    expect(currentSrcRef.current).toBe("/api/projects/demo-noir/files/audio/amb_alley.wav?cb=12");

    // 6. Close -> pauses, resets currentTime, clears src tracker
    ambientEl.currentTime = 2.4;
    syncAmbientAudio(ambientEl, {
      open: false,
      isPlaying: false,
      ambientBedUrl: "/api/projects/demo-noir/files/audio/amb_alley.wav",
      muted: false,
      cacheBust: 12,
      currentSrcRef,
    });
    expect(ambientEl.currentTime).toBe(0);
    expect(currentSrcRef.current).toBe("");

    // 7. SFX stinger WAV playback via startBeatAudioElement
    const stingerPlay = vi.fn(async () => {});
    const primaryEl: PrimaryAudioTarget = {
      src: "",
      playbackRate: 1,
      muted: false,
      duration: 0.52,
      currentTime: 0.26,
      onended: null,
      ontimeupdate: null,
      play: stingerPlay,
      pause: vi.fn(),
    };
    const onEnded = vi.fn();
    const onProgressPct = vi.fn();
    const ok = await startBeatAudioElement(
      primaryEl,
      "/api/projects/demo-noir/files/audio/sfx_abc123.wav",
      {
        cacheBust: 12,
        speed: 1.15,
        muted: false,
        onEnded,
        onProgressPct,
      }
    );
    expect(ok).toBe(true);
    expect(primaryEl.src).toBe("/api/projects/demo-noir/files/audio/sfx_abc123.wav?cb=12");
    expect(primaryEl.playbackRate).toBe(1.15);
    expect(stingerPlay).toHaveBeenCalledTimes(1);
    primaryEl.ontimeupdate?.call(undefined as never, {} as Event);
    expect(onProgressPct).toHaveBeenCalledWith(50);
    primaryEl.onended?.call(undefined as never, {} as Event);
    expect(onEnded).toHaveBeenCalledTimes(1);
  });
});

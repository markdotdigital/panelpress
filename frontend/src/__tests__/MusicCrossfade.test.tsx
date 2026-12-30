import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ComicPlayerModal,
  MUSIC_CROSSFADE_MS,
  MUSIC_SCORE_VOLUME,
  createMusicCrossfadeState,
  stopMusicCrossfade,
  syncMusicAudio,
  type AmbientAudioTarget,
} from "../components/ComicPlayerModal";
import type { ProjectState } from "../types/api";

function makeFakeDeck(): AmbientAudioTarget & {
  playMock: ReturnType<typeof vi.fn>;
  pauseMock: ReturnType<typeof vi.fn>;
} {
  const deck = {
    src: "",
    volume: 0,
    muted: false,
    paused: true,
    currentTime: 0,
    playMock: vi.fn(),
    pauseMock: vi.fn(),
    play() {
      deck.paused = false;
      deck.playMock();
      return Promise.resolve();
    },
    pause() {
      deck.paused = true;
      deck.pauseMock();
    },
  };
  return deck;
}

function makeMinimalProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "crossfade-demo",
    title: "Crossfade Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    reading_direction: "ltr",
    default_image_engine_id: null,
    default_writer_engine_id: null,
    default_tts_engine_id: null,
    cast: {},
    locations: {},
    pages: [
      {
        page_number: 1,
        template_id: "full_bleed_splash_1panel",
        scene_header: "PAGE 1",
        cover_meta: null,
        composite_path: null,
        snapshots: [],
        slots: {
          s1: {
            slot_id: "s1",
            panel_id: "p1_s1",
            panel_type: "character",
            shot_scale: "medium_shot",
            chunks: ["", "", "", ""],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.75,
            crop_center: [0.5, 0.5],
            location_id: null,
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
          },
        },
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-30T00:00:00Z",
    updated_at: "2026-12-30T00:00:00Z",
  };
}

describe("ComicPlayerModal dual-deck equal-power music crossfade", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders both primary and secondary hidden music score audio decks", () => {
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={() => {}}
        project={makeMinimalProject()}
        cacheBust={1}
        pdfUrl="/api/projects/crossfade-demo/pdf"
      />
    );
    expect(MUSIC_SCORE_VOLUME).toBeCloseTo(0.55, 5);
    expect(html).toContain('data-testid="music-score-audio"');
    expect(html).toContain('data-testid="music-score-audio-b"');
    expect(html).toContain('data-testid="compose-lyria-score-btn"');
  });

  it("crossfades equal-power (cos/sin) across two decks on page music theme changes and alternates decks", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    // 1. Start initial track on Deck A
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_noir.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.activeDeck).toBe(0);
    expect(cfState.fading).toBe(false);
    expect(deckA.paused).toBe(false);
    expect(deckA.volume).toBeCloseTo(MUSIC_SCORE_VOLUME, 5);
    expect(deckB.paused).toBe(true);

    // 2. Turn page to a new theme -> starts 1.2s equal-power crossfade Deck A -> Deck B
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_thriller.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.activeDeck).toBe(1);
    expect(cfState.fading).toBe(true);
    expect(cfState.timerId).not.toBeNull();
    expect(deckB.paused).toBe(false);
    expect(deckB.src).toContain("score_thriller.wav?cb=1");
    expect(deckB.volume).toBe(0);
    expect(deckA.volume).toBeCloseTo(MUSIC_SCORE_VOLUME, 5);

    // Midpoint (600ms): cos(pi/4)^2 + sin(pi/4)^2 === 1 -> equal-power sum
    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    const expectedMid = MUSIC_SCORE_VOLUME * Math.SQRT1_2;
    expect(deckA.volume).toBeCloseTo(expectedMid, 3);
    expect(deckB.volume).toBeCloseTo(expectedMid, 3);
    const powerRatio =
      (deckA.volume / MUSIC_SCORE_VOLUME) ** 2 + (deckB.volume / MUSIC_SCORE_VOLUME) ** 2;
    expect(powerRatio).toBeCloseTo(1.0, 3);
    expect(deckA.paused).toBe(false);
    expect(deckB.paused).toBe(false);

    // Complete fade (another 600ms)
    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    expect(cfState.fading).toBe(false);
    expect(cfState.timerId).toBeNull();
    expect(deckB.volume).toBeCloseTo(MUSIC_SCORE_VOLUME, 5);
    expect(deckB.paused).toBe(false);
    expect(deckA.paused).toBe(true);
    expect(deckA.volume).toBe(0);
    expect(deckA.currentTime).toBe(0);

    // 3. Turn page again -> alternates back from Deck B -> Deck A
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_melancholy.wav",
      muted: false,
      enabled: true,
      volume: MUSIC_SCORE_VOLUME,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.activeDeck).toBe(0);
    expect(cfState.fading).toBe(true);
    expect(deckA.src).toContain("score_melancholy.wav?cb=1");
    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS);
    expect(cfState.fading).toBe(false);
    expect(deckA.volume).toBeCloseTo(MUSIC_SCORE_VOLUME, 5);
    expect(deckA.paused).toBe(false);
    expect(deckB.paused).toBe(true);
    expect(deckB.volume).toBe(0);
  });

  it("applies live speech ducking and mute smoothly mid-crossfade without aborting the transition", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_a.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_b.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });

    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    // Speech starts mid-crossfade -> ducks both decks to 52% while crossfade continues
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_b.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: true,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.fading).toBe(true);
    const duckedMid = 0.2 * 0.52 * Math.SQRT1_2;
    expect(deckA.volume).toBeCloseTo(duckedMid, 3);
    expect(deckB.volume).toBeCloseTo(duckedMid, 3);

    // Finish crossfade -> settled at ducked target volume
    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    expect(cfState.fading).toBe(false);
    expect(deckB.volume).toBeCloseTo(0.2 * 0.52, 4);

    // Mute toggles cleanly
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_b.wav",
      muted: true,
      enabled: true,
      volume: 0.2,
      ducking: true,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(deckB.muted).toBe(true);
    expect(deckB.volume).toBe(0);
  });

  it("handles rapid track changes mid-crossfade without jumping volume or leaking timers", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_1.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_2.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    vi.advanceTimersByTime(400);
    const deckBVolBeforeFlip = deckB.volume;
    expect(deckBVolBeforeFlip).toBeGreaterThan(0);
    expect(deckBVolBeforeFlip).toBeLessThan(0.2);

    // Flip to track 3 mid-crossfade -> Deck B fades down from its current volume without jumping up
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_3.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.activeDeck).toBe(0);
    expect(deckB.volume).toBeCloseTo(deckBVolBeforeFlip, 4);
    expect(deckA.src).toContain("score_3.wav?cb=1");

    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS);
    expect(cfState.fading).toBe(false);
    expect(cfState.timerId).toBeNull();
    expect(deckA.volume).toBeCloseTo(0.2, 4);
    expect(deckB.paused).toBe(true);
    expect(deckB.volume).toBe(0);
  });

  it("cleans up timers and pauses both decks cleanly on pause, close, and unmount teardown", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_1.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_2.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    vi.advanceTimersByTime(300);
    expect(cfState.fading).toBe(true);
    expect(cfState.timerId).not.toBeNull();

    // Pause mid-crossfade -> cancels timer, stops outgoing deck A, pauses incoming deck B
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: false,
      musicBedUrl: "/api/projects/demo/files/audio/score_2.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.fading).toBe(false);
    expect(cfState.timerId).toBeNull();
    expect(deckA.paused).toBe(true);
    expect(deckA.volume).toBe(0);
    expect(deckB.paused).toBe(true);
    expect(vi.getTimerCount()).toBe(0);

    // Resume on same track -> resumes Deck B cleanly at full volume
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_2.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(deckB.paused).toBe(false);
    expect(deckB.volume).toBeCloseTo(0.2, 4);

    // Close modal -> resets both decks & clears currentSrcRef
    syncMusicAudio(deckA, {
      open: false,
      isPlaying: false,
      musicBedUrl: "/api/projects/demo/files/audio/score_2.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(deckA.paused).toBe(true);
    expect(deckB.paused).toBe(true);
    expect(deckB.currentTime).toBe(0);
    expect(srcRef.current).toBe("");
    expect(cfState.activeDeck).toBe(0);
    expect(vi.getTimerCount()).toBe(0);

    // Direct stopMusicCrossfade unmount teardown safety check
    stopMusicCrossfade([deckA, deckB], cfState, { resetTime: true, clearSrcs: true });
    expect(cfState.timerId).toBeNull();
    expect(cfState.fading).toBe(false);
  });

  it("pauses and zeroes both decks on unmount or open=false even after React detaches DOM refs to null", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_noir.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    deckA.currentTime = 3.5;
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_thriller.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    vi.advanceTimersByTime(360);
    deckB.currentTime = 0.36;
    expect(deckA.paused).toBe(false);
    expect(deckB.paused).toBe(false);
    expect(deckA.volume).toBeGreaterThan(0);
    expect(deckB.volume).toBeGreaterThan(0);

    // Simulate React unmount / open=false where refs are already detached to null before passive effect runs
    syncMusicAudio(null, {
      open: false,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_thriller.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: null,
      crossfadeState: cfState,
    });

    expect(deckA.paused).toBe(true);
    expect(deckA.volume).toBe(0);
    expect(deckA.currentTime).toBe(0);
    expect(deckB.paused).toBe(true);
    expect(deckB.volume).toBe(0);
    expect(deckB.currentTime).toBe(0);
    expect(cfState.timerId).toBeNull();
    expect(cfState.fading).toBe(false);
    expect(cfState.deckEls).toEqual([null, null]);
    expect(srcRef.current).toBe("");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("seamlessly reverses A -> B -> A mid-crossfade without pausing or resetting Deck A", () => {
    vi.useFakeTimers();
    const deckA = makeFakeDeck();
    const deckB = makeFakeDeck();
    const srcRef = { current: "" };
    const cfState = createMusicCrossfadeState();

    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_a.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    deckA.currentTime = 4.2;

    // Start crossfade A -> B
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_b.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    vi.advanceTimersByTime(400);
    const deckAVolBeforeReverse = deckA.volume;
    const deckBVolBeforeReverse = deckB.volume;
    const deckAPauseCallsBefore = deckA.pauseMock.mock.calls.length;
    expect(deckAVolBeforeReverse).toBeGreaterThan(0.15);
    expect(deckBVolBeforeReverse).toBeGreaterThan(0.05);

    // Flip back to Track A while Deck A is still actively playing -> seamless ramp back up, no cut/restart
    syncMusicAudio(deckA, {
      open: true,
      isPlaying: true,
      musicBedUrl: "/api/projects/demo/files/audio/score_a.wav",
      muted: false,
      enabled: true,
      volume: 0.2,
      ducking: false,
      cacheBust: 1,
      currentSrcRef: srcRef,
      secondaryEl: deckB,
      crossfadeState: cfState,
    });
    expect(cfState.activeDeck).toBe(0);
    expect(deckA.pauseMock.mock.calls.length).toBe(deckAPauseCallsBefore);
    expect(deckA.currentTime).toBe(4.2);
    expect(deckA.volume).toBeCloseTo(deckAVolBeforeReverse, 4);
    expect(deckB.volume).toBeCloseTo(deckBVolBeforeReverse, 4);

    // Mid-reversal volume climbs smoothly from deckAVolBeforeReverse toward 0.2
    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    expect(deckA.volume).toBeGreaterThan(deckAVolBeforeReverse);
    expect(deckA.volume).toBeLessThanOrEqual(0.2);
    expect(deckB.volume).toBeLessThan(deckBVolBeforeReverse);

    vi.advanceTimersByTime(MUSIC_CROSSFADE_MS / 2);
    expect(cfState.fading).toBe(false);
    expect(deckA.volume).toBeCloseTo(0.2, 4);
    expect(deckA.paused).toBe(false);
    expect(deckB.paused).toBe(true);
    expect(deckB.volume).toBe(0);
  });
});

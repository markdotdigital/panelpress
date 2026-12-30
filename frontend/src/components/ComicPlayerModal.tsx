import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  FileDown,
  Film,
  Layers,
  Link2,
  Maximize,
  Maximize2,
  Mic,
  Minimize,
  Minimize2,
  Music,
  Pause,
  Play,
  RefreshCw,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Sparkles,
  Subtitles,
  Users,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type {
  EngineEntry,
  ExportEpisodeReelResponse,
  ExportMotionComicResponse,
  MixAnalysis,
  MotionAspectRatio,
  NormRect,
  Page,
  PlaybackBeat,
  PlaybackVoiceMode,
  ProjectState,
  ProjectSummary,
  ReadingDirection,
  SynthesizeBeatResult,
} from "../types/api";
import {
  autoCastVoices,
  cancelBackgroundJob,
  exportAudioDrama,
  exportEpisodeReel,
  exportMotionComicVideo,
  fetchJobStatus,
  fetchProjectDiagnostics,
  generateLyriaScore,
  getPlaybackScript,
  projectFileUrl,
  synthesizePlaybackBeats,
} from "../api/client";

export const MUSIC_THEME_OPTIONS: Array<{ id: string; label: string }> = [
  { id: "", label: "Auto (match style)" },
  { id: "noir_detective", label: "Noir Detective" },
  { id: "art_deco_jazz", label: "Art Deco Jazz Lounge" },
  { id: "shonen_heroic", label: "Shonen Heroic Drive" },
  { id: "cyber_synthwave", label: "Cyber Synthwave" },
  { id: "edo_shamisen", label: "Edo Shamisen & Flute" },
  { id: "whimsical_storybook", label: "Whimsical Storybook Waltz" },
  { id: "gothic_cathedral", label: "Gothic Cathedral Chorale" },
  { id: "chiptune_16bit", label: "16-Bit RPG Adventure" },
  { id: "quiet_melancholy", label: "Quiet Felt Piano" },
  { id: "tense_thriller", label: "Tense Thriller Ostinato" },
];
import { buildStudioUrl } from "../utils/urlState";

export const NARRATOR_VOICE_PRESETS: Array<{ label: string; instruct: string }> = [
  {
    label: "Noir Storyteller",
    instruct: "Cool composed noir graphic-novel storyteller, low steady cadence and crisp studio diction.",
  },
  {
    label: "Warm Fairy-Tale",
    instruct: "Warm, expressive fairy-tale narrator with gentle wonder and rhythmic clarity.",
  },
  {
    label: "Shonen Announcer",
    instruct: "Energetic, punchy manga narrator with brisk dramatic intensity and crisp pacing.",
  },
  {
    label: "Deadpan Sci-Fi",
    instruct: "Measured, calm, dryly ironic sci-fi observer with crisp articulation.",
  },
];

export type CinemaViewMode = "cinema" | "spread";

export function computeCinemaCameraTransform(bbox: NormRect, zoomEnabled = true): string {
  if (!zoomEnabled) {
    return "translate3d(0%, 0%, 0) scale(1)";
  }
  const [x0, y0, x1, y1] = bbox;
  const bw = Math.max(0.14, x1 - x0);
  const bh = Math.max(0.14, y1 - y0);
  if (bw >= 0.9 && bh >= 0.9) {
    return "translate3d(0%, 0%, 0) scale(1)";
  }
  const cx = (x0 + x1) * 0.5;
  const cy = (y0 + y1) * 0.5;
  const rawScale = Math.min(0.88 / bw, 0.88 / bh);
  const scale = Math.max(1.08, Math.min(2.15, Number(rawScale.toFixed(3))));
  const maxShift = Math.max(0, (scale - 1) / (2 * scale)) * 100;
  const dx = Math.max(-maxShift, Math.min(maxShift, (0.5 - cx) * 100));
  const dy = Math.max(-maxShift, Math.min(maxShift, (0.5 - cy) * 100));
  return `scale(${scale}) translate3d(${dx.toFixed(2)}%, ${dy.toFixed(2)}%, 0)`;
}

export function buildSpreadPairs(
  pages: Page[],
  opts?: { singlePage?: boolean }
): Page[][] {
  const sorted = [...pages].sort((a, b) => a.page_number - b.page_number);
  if (opts?.singlePage) {
    return sorted.map((p) => [p]);
  }
  const pairs: Page[][] = [];
  let idx = 0;
  if (sorted.length > 0 && sorted[0].template_id === "front_cover_hero") {
    pairs.push([sorted[0]]);
    idx = 1;
  }
  while (idx < sorted.length) {
    const p = sorted[idx];
    if (p.template_id === "back_cover_dossier") {
      pairs.push([p]);
      idx += 1;
      continue;
    }
    const nextP = sorted[idx + 1];
    if (nextP && nextP.template_id !== "back_cover_dossier") {
      pairs.push([p, nextP]);
      idx += 2;
    } else {
      pairs.push([p]);
      idx += 1;
    }
  }
  return pairs;
}

export function orderSpreadForDisplay(
  pair: Page[],
  readingDirection: ReadingDirection
): Page[] {
  if (pair.length <= 1) return pair;
  return readingDirection === "rtl" ? [...pair].reverse() : pair;
}

export function formatSpreadLabel(pair: Page[], compact = false): string {
  if (pair.length === 0) return "";
  if (pair.length === 1) {
    const pg = pair[0];
    if (pg.template_id === "front_cover_hero") return compact ? "FC" : "Front Cover";
    if (pg.template_id === "back_cover_dossier") return compact ? "BC" : "Back Cover";
    return compact ? `P${pg.page_number}` : `Page ${pg.page_number}`;
  }
  const first = pair[0].page_number;
  const last = pair[pair.length - 1].page_number;
  return compact ? `${first}–${last}` : `Pages ${first}–${last}`;
}

interface ComicPlayerModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  projects?: ProjectSummary[];
  engines?: EngineEntry[];
  cacheBust: number;
  initialPageNumber?: number;
  initialViewMode?: CinemaViewMode;
  pdfUrl: string;
  onProjectUpdated?: (proj: ProjectState) => void;
  initialBeats?: PlaybackBeat[];
}

export const AMBIENT_BED_VOLUME = 0.1;
export const MUSIC_SCORE_VOLUME = 0.55;
export const BEAT_GAP_MS = 320;
export const WATCH_HUD_IDLE_MS = 2500;

export function shouldAutoHideWatchHud(opts: {
  open: boolean;
  isPlaying: boolean;
  settingsOpen: boolean;
  hudInteracting: boolean;
}): boolean {
  return opts.open && opts.isPlaying && !opts.settingsOpen && !opts.hudInteracting;
}

export interface AmbientAudioTarget {
  src: string;
  volume: number;
  muted: boolean;
  paused: boolean;
  currentTime: number;
  play: () => Promise<void> | void;
  pause: () => void;
}

export interface PrimaryAudioTarget {
  src: string;
  playbackRate: number;
  muted: boolean;
  duration: number;
  currentTime: number;
  onended: HTMLAudioElement["onended"];
  ontimeupdate: HTMLAudioElement["ontimeupdate"];
  play: () => Promise<void> | void;
  pause: () => void;
}

export function appendCacheBust(url: string, cacheBust: number): string {
  return `${url}${url.includes("?") ? "&" : "?"}cb=${cacheBust}`;
}

export function syncAmbientAudio(
  ambientEl: AmbientAudioTarget | null,
  opts: {
    open: boolean;
    isPlaying: boolean;
    ambientBedUrl: string | null | undefined;
    muted: boolean;
    enabled?: boolean;
    volume?: number;
    cacheBust: number;
    currentSrcRef: { current: string };
  }
): void {
  if (!ambientEl) return;
  const ambientOn = opts.enabled !== false;
  const targetVol = typeof opts.volume === "number" ? Math.max(0, Math.min(1, opts.volume)) : AMBIENT_BED_VOLUME;
  ambientEl.volume = opts.muted || !ambientOn ? 0 : targetVol;
  ambientEl.muted = opts.muted;

  if (!opts.open) {
    ambientEl.pause();
    ambientEl.currentTime = 0;
    opts.currentSrcRef.current = "";
    return;
  }

  if (!ambientOn || !opts.isPlaying || !opts.ambientBedUrl) {
    ambientEl.pause();
    if (!opts.ambientBedUrl) {
      ambientEl.currentTime = 0;
      opts.currentSrcRef.current = "";
    }
    return;
  }

  const resolvedUrl = appendCacheBust(opts.ambientBedUrl, opts.cacheBust);
  if (opts.currentSrcRef.current !== resolvedUrl) {
    opts.currentSrcRef.current = resolvedUrl;
    ambientEl.src = resolvedUrl;
    ambientEl.currentTime = 0;
    try {
      const maybePromise = ambientEl.play();
      if (maybePromise && typeof maybePromise.catch === "function") {
        void maybePromise.catch(() => {});
      }
    } catch {
      // Ignore autoplay restrictions for background ambient bed
    }
    return;
  }

  if (ambientEl.paused) {
    try {
      const maybePromise = ambientEl.play();
      if (maybePromise && typeof maybePromise.catch === "function") {
        void maybePromise.catch(() => {});
      }
    } catch {
      // Ignore autoplay restrictions for background ambient bed
    }
  }
}

export const MUSIC_CROSSFADE_MS = 1200;
export const MUSIC_CROSSFADE_STEP_MS = 40;

export interface MusicCrossfadeState {
  activeDeck: 0 | 1;
  deckSrcs: [string, string];
  deckEls: [AmbientAudioTarget | null, AmbientAudioTarget | null];
  timerId: ReturnType<typeof globalThis.setInterval> | null;
  fading: boolean;
  progress: number;
  outStartScale: number;
  inStartScale: number;
  targetVol: number;
  muted: boolean;
}

export function createMusicCrossfadeState(): MusicCrossfadeState {
  return {
    activeDeck: 0,
    deckSrcs: ["", ""],
    deckEls: [null, null],
    timerId: null,
    fading: false,
    progress: 1,
    outStartScale: 1,
    inStartScale: 0,
    targetVol: MUSIC_SCORE_VOLUME,
    muted: false,
  };
}

function safePlayAudio(el: AmbientAudioTarget): void {
  try {
    const maybePromise = el.play();
    if (maybePromise && typeof maybePromise.catch === "function") {
      void maybePromise.catch(() => {});
    }
  } catch {
    // Ignore autoplay restrictions for background musical underscore
  }
}

export function stopMusicCrossfade(
  decks: readonly [AmbientAudioTarget | null, AmbientAudioTarget | null],
  state: MusicCrossfadeState,
  opts?: { resetTime?: boolean; clearSrcs?: boolean }
): void {
  if (state.timerId !== null) {
    globalThis.clearInterval(state.timerId);
    state.timerId = null;
  }
  const activeIdx = state.activeDeck;
  const inactiveIdx: 0 | 1 = activeIdx === 0 ? 1 : 0;
  const resetTime = Boolean(opts?.resetTime);
  const clearSrcs = Boolean(opts?.clearSrcs);

  const resolvedDecks: [AmbientAudioTarget | null, AmbientAudioTarget | null] = [
    decks[0] ?? state.deckEls[0],
    decks[1] ?? state.deckEls[1],
  ];

  const inactiveEl = resolvedDecks[inactiveIdx];
  if (inactiveEl) {
    inactiveEl.pause();
    inactiveEl.currentTime = 0;
    inactiveEl.volume = 0;
  }
  state.deckSrcs[inactiveIdx] = "";

  const activeEl = resolvedDecks[activeIdx];
  if (activeEl) {
    activeEl.pause();
    if (resetTime) {
      activeEl.currentTime = 0;
    }
    if (clearSrcs) {
      activeEl.volume = 0;
    }
  }
  if (clearSrcs) {
    state.deckSrcs = ["", ""];
    state.deckEls = [null, null];
    state.activeDeck = 0;
  }
  state.fading = false;
  state.progress = 1;
  state.outStartScale = 1;
  state.inStartScale = 0;
}

export function syncMusicAudio(
  musicEl: AmbientAudioTarget | null,
  opts: {
    open: boolean;
    isPlaying: boolean;
    musicBedUrl: string | null | undefined;
    muted: boolean;
    enabled?: boolean;
    volume?: number;
    ducking?: boolean;
    cacheBust: number;
    currentSrcRef: { current: string };
    secondaryEl?: AmbientAudioTarget | null;
    crossfadeState?: MusicCrossfadeState | null;
    crossfadeMs?: number;
    stepMs?: number;
  }
): void {
  const musicOn = opts.enabled !== false;
  const baseVol = typeof opts.volume === "number" ? Math.max(0, Math.min(1, opts.volume)) : MUSIC_SCORE_VOLUME;
  const effVol = opts.ducking ? baseVol * 0.52 : baseVol;
  const targetVol = opts.muted || !musicOn ? 0 : effVol;

  const state = opts.crossfadeState ?? null;
  const secondaryEl = opts.secondaryEl ?? null;

  // Dual-deck equal-power crossfade path when state is supplied and any deck or prior state exists
  if (
    state &&
    (musicEl ||
      secondaryEl ||
      state.timerId !== null ||
      state.deckEls[0] !== null ||
      state.deckEls[1] !== null)
  ) {
    if (musicEl) state.deckEls[0] = musicEl;
    if (secondaryEl) state.deckEls[1] = secondaryEl;
    const decks: [AmbientAudioTarget | null, AmbientAudioTarget | null] = [
      musicEl ?? state.deckEls[0],
      secondaryEl ?? state.deckEls[1],
    ];
    state.targetVol = targetVol;
    state.muted = opts.muted;
    if (decks[0]) decks[0].muted = opts.muted;
    if (decks[1]) decks[1].muted = opts.muted;

    if (!opts.open) {
      stopMusicCrossfade(decks, state, { resetTime: true, clearSrcs: true });
      opts.currentSrcRef.current = "";
      return;
    }

    if (!musicOn || !opts.isPlaying || !opts.musicBedUrl) {
      stopMusicCrossfade(decks, state, {
        resetTime: !opts.musicBedUrl,
        clearSrcs: !opts.musicBedUrl,
      });
      const curActive = decks[state.activeDeck];
      if (curActive) {
        curActive.volume = targetVol;
      }
      if (!opts.musicBedUrl) {
        opts.currentSrcRef.current = "";
      }
      return;
    }

    const resolvedUrl = appendCacheBust(opts.musicBedUrl, opts.cacheBust);
    const activeIdx = state.activeDeck;
    const inactiveIdx: 0 | 1 = activeIdx === 0 ? 1 : 0;
    const activeEl = decks[activeIdx];
    const inactiveEl = decks[inactiveIdx];

    // Same track — update volume (including mid-fade ducking/mute adjustments) or resume if paused
    if (opts.currentSrcRef.current === resolvedUrl) {
      if (state.fading) {
        const p = Math.max(0, Math.min(1, state.progress));
        const angle = p * Math.PI * 0.5;
        const v = state.muted ? 0 : state.targetVol;
        if (activeEl) {
          const inScale = state.inStartScale + (1 - state.inStartScale) * Math.sin(angle);
          activeEl.volume = Math.max(0, Math.min(1, v * inScale));
          if (activeEl.paused) safePlayAudio(activeEl);
        }
        if (inactiveEl) {
          inactiveEl.volume = Math.max(0, Math.min(1, v * Math.cos(angle) * state.outStartScale));
        }
      } else {
        if (activeEl) {
          activeEl.volume = targetVol;
          if (activeEl.paused) safePlayAudio(activeEl);
        }
        if (inactiveEl) {
          inactiveEl.volume = 0;
          if (!inactiveEl.paused) inactiveEl.pause();
        }
      }
      return;
    }

    const canCrossfade =
      Boolean(opts.currentSrcRef.current) &&
      Boolean(activeEl) &&
      Boolean(inactiveEl) &&
      Boolean(state.deckSrcs[activeIdx]) &&
      !activeEl!.paused;

    if (!canCrossfade) {
      stopMusicCrossfade(decks, state, { resetTime: true, clearSrcs: false });
      const targetIdx: 0 | 1 = activeEl ? activeIdx : inactiveIdx;
      const targetEl = decks[targetIdx];
      if (!targetEl) return;
      state.activeDeck = targetIdx;
      state.deckSrcs[targetIdx] = resolvedUrl;
      opts.currentSrcRef.current = resolvedUrl;
      targetEl.src = resolvedUrl;
      targetEl.currentTime = 0;
      targetEl.muted = opts.muted;
      targetEl.volume = targetVol;
      safePlayAudio(targetEl);
      return;
    }

    // Equal-power cos/sin crossfade from outgoing activeEl -> incoming inactiveEl
    const outIdx = activeIdx;
    const inIdx = inactiveIdx;
    const outEl = activeEl!;
    const inEl = inactiveEl!;
    const prevAngle = Math.max(0, Math.min(1, state.progress)) * Math.PI * 0.5;
    const outStartScale = state.fading
      ? state.inStartScale + (1 - state.inStartScale) * Math.sin(prevAngle)
      : 1;
    const reusingLiveDeck =
      state.fading && state.deckSrcs[inIdx] === resolvedUrl && !inEl.paused;
    const inStartScale = reusingLiveDeck
      ? Math.max(0, Math.min(1, Math.cos(prevAngle) * state.outStartScale))
      : 0;

    if (state.timerId !== null) {
      globalThis.clearInterval(state.timerId);
      state.timerId = null;
    }

    // Prepare incoming deck (preserve seamless playback if reversing back to a still-live outgoing deck)
    if (reusingLiveDeck) {
      inEl.muted = opts.muted;
      inEl.volume = Math.max(0, Math.min(1, targetVol * inStartScale));
    } else {
      inEl.pause();
      inEl.src = resolvedUrl;
      inEl.currentTime = 0;
      inEl.muted = opts.muted;
      inEl.volume = 0;
      safePlayAudio(inEl);
    }

    state.activeDeck = inIdx;
    state.deckSrcs[inIdx] = resolvedUrl;
    state.outStartScale = outStartScale;
    state.inStartScale = inStartScale;
    opts.currentSrcRef.current = resolvedUrl;

    const fadeMs = Math.max(0, opts.crossfadeMs ?? MUSIC_CROSSFADE_MS);
    if (fadeMs === 0) {
      inEl.volume = targetVol;
      outEl.pause();
      outEl.currentTime = 0;
      outEl.volume = 0;
      state.deckSrcs[outIdx] = "";
      state.fading = false;
      state.progress = 1;
      state.outStartScale = 1;
      state.inStartScale = 0;
      return;
    }

    const stepMs = Math.max(10, opts.stepMs ?? MUSIC_CROSSFADE_STEP_MS);
    const totalSteps = Math.max(1, Math.round(fadeMs / stepMs));
    let step = 0;
    state.fading = true;
    state.progress = 0;
    outEl.volume = Math.max(0, Math.min(1, targetVol * outStartScale));

    state.timerId = globalThis.setInterval(() => {
      step += 1;
      const p = Math.min(1, step / totalSteps);
      state.progress = p;
      const angle = p * Math.PI * 0.5;
      const v = state.muted ? 0 : state.targetVol;
      const inScale = state.inStartScale + (1 - state.inStartScale) * Math.sin(angle);
      inEl.muted = state.muted;
      inEl.volume = Math.max(0, Math.min(1, v * inScale));
      outEl.muted = state.muted;
      outEl.volume = Math.max(0, Math.min(1, v * Math.cos(angle) * state.outStartScale));
      if (p >= 1) {
        if (state.timerId !== null) {
          globalThis.clearInterval(state.timerId);
          state.timerId = null;
        }
        state.fading = false;
        state.progress = 1;
        state.outStartScale = 1;
        state.inStartScale = 0;
        outEl.pause();
        outEl.currentTime = 0;
        outEl.volume = 0;
        state.deckSrcs[outIdx] = "";
      }
    }, stepMs);
    return;
  }

  // Legacy single-deck fallback when no secondary deck / crossfade state is supplied
  if (!musicEl) return;
  musicEl.volume = targetVol;
  musicEl.muted = opts.muted;

  if (!opts.open) {
    musicEl.pause();
    musicEl.currentTime = 0;
    opts.currentSrcRef.current = "";
    return;
  }

  if (!musicOn || !opts.isPlaying || !opts.musicBedUrl) {
    musicEl.pause();
    if (!opts.musicBedUrl) {
      musicEl.currentTime = 0;
      opts.currentSrcRef.current = "";
    }
    return;
  }

  const resolvedUrl = appendCacheBust(opts.musicBedUrl, opts.cacheBust);
  if (opts.currentSrcRef.current !== resolvedUrl) {
    opts.currentSrcRef.current = resolvedUrl;
    musicEl.src = resolvedUrl;
    musicEl.currentTime = 0;
    safePlayAudio(musicEl);
    return;
  }

  if (musicEl.paused) {
    safePlayAudio(musicEl);
  }
}

export async function startBeatAudioElement(
  audioEl: PrimaryAudioTarget,
  url: string,
  opts: {
    cacheBust: number;
    speed: number;
    muted: boolean;
    onEnded: () => void;
    onProgressPct: (pct: number) => void;
  }
): Promise<boolean> {
  audioEl.src = appendCacheBust(url, opts.cacheBust);
  audioEl.playbackRate = opts.speed;
  audioEl.muted = opts.muted;
  audioEl.onended = opts.onEnded;
  audioEl.ontimeupdate = () => {
    if (audioEl.duration > 0) {
      opts.onProgressPct(Math.round((audioEl.currentTime / audioEl.duration) * 100));
    }
  };
  try {
    await audioEl.play();
    return true;
  } catch {
    return false;
  }
}

export interface BeatDisplayInfo {
  isSfx: boolean;
  speakerLabel: string;
  sfxBadgeText: string | null;
  styleCue: string | null;
  ambientLabel: string | null;
  lineText: string;
}

export function humanizeAmbientMood(raw: string): string {
  const trimmed = (raw || "").trim();
  if (!trimmed) return "";
  if (/^[a-z0-9]+(?:_[a-z0-9]+)+$/.test(trimmed)) {
    return trimmed
      .split("_")
      .filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(" ");
  }
  return trimmed;
}

export function formatBeatDisplay(
  beat: PlaybackBeat,
  locationNames?: Record<string, string>
): BeatDisplayInfo {
  const isSfx = beat.kind === "sfx" || (beat.speaker === "" && Boolean(beat.sfx_text));
  const sfxDisplay = (beat.sfx_text || beat.text || "SFX").trim();
  const speakerLabel = isSfx ? "SFX" : beat.speaker || "Visual Beat";
  const sfxBadgeText = isSfx ? `SFX · ${sfxDisplay}` : null;
  const styleCue =
    !isSfx && beat.kind !== "silent_panel" && beat.style && beat.style !== "speech"
      ? beat.style
      : null;
  const ambientMood = humanizeAmbientMood(beat.ambient_mood || "");
  const locationId = (beat.location_id || "").trim();
  const locationLabel = locationId
    ? (locationNames?.[locationId] || "").trim() || locationId
    : "";
  const ambientLabel = ambientMood
    ? locationLabel
      ? `${locationLabel} · ${ambientMood}`
      : ambientMood
    : null;
  const lineText = isSfx
    ? beat.text || sfxDisplay
    : beat.text || "(Silent dramatic beat)";
  return {
    isSfx,
    speakerLabel,
    sfxBadgeText,
    styleCue,
    ambientLabel,
    lineText,
  };
}

export function ComicPlayerModal({
  open,
  onClose,
  project,
  projects = [],
  engines = [],
  cacheBust,
  initialPageNumber = 1,
  initialViewMode = "cinema",
  pdfUrl,
  onProjectUpdated,
  initialBeats,
}: ComicPlayerModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ambientAudioRef = useRef<HTMLAudioElement | null>(null);
  const musicAudioRef = useRef<HTMLAudioElement | null>(null);
  const musicAudioBRef = useRef<HTMLAudioElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const pannerRef = useRef<StereoPannerNode | null>(null);
  const sourceAttachedRef = useRef(false);
  const ambientSrcRef = useRef<string>("");
  const musicSrcRef = useRef<string>("");
  const musicCrossfadeRef = useRef<MusicCrossfadeState>(createMusicCrossfadeState());
  const silentTimerRef = useRef<number | null>(null);
  const hudTimerRef = useRef<number | null>(null);
  const touchStartRef = useRef<{ x: number; y: number; time: number } | null>(null);
  const prefetchedRef = useRef<Set<string>>(new Set());
  const openRef = useRef(open);
  openRef.current = open;
  const settingsPanelId = useId();

  const [viewMode, setViewMode] = useState<CinemaViewMode>(initialViewMode);
  const [spreadOverridePage, setSpreadOverridePage] = useState<number | null>(null);
  const [spreadZoomed, setSpreadZoomed] = useState(false);
  const [isNarrowViewport, setIsNarrowViewport] = useState<boolean>(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return false;
    }
    return window.matchMedia("(max-width: 639px)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 639px)");
    setIsNarrowViewport(mq.matches);
    const onChange = (ev: MediaQueryListEvent) => setIsNarrowViewport(ev.matches);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    mq.addListener(onChange);
    return () => mq.removeListener(onChange);
  }, []);
  const [zoomFocus, setZoomFocus] = useState(true);
  const [showGuides, setShowGuides] = useState(false);
  const [showCaptions, setShowCaptions] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [hudVisible, setHudVisible] = useState(true);
  const [hudInteracting, setHudInteracting] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [allowBrowserSpeechFallback, setAllowBrowserSpeechFallback] = useState(false);
  const [voiceMode, setVoiceMode] = useState<PlaybackVoiceMode>("cast");
  const [selectedTtsEngineId, setSelectedTtsEngineId] = useState<string>(
    () => project.default_tts_engine_id ?? ""
  );
  const [activeTtsModel, setActiveTtsModel] = useState<string | null>(null);
  const [scriptReadingDir, setScriptReadingDir] = useState<"ltr" | "rtl" | null>(null);
  const [singleInstruct, setSingleInstruct] = useState(
    () => project.narrator_voice_description || NARRATOR_VOICE_PRESETS[0].instruct
  );
  const [includeSfx, setIncludeSfx] = useState(true);
  const [ambientEnabled, setAmbientEnabled] = useState(true);
  const [musicEnabled, setMusicEnabled] = useState(true);
  const [musicTheme, setMusicTheme] = useState<string>("");
  const [defaultMusicTheme, setDefaultMusicTheme] = useState<string>("");
  const [voiceGain, setVoiceGain] = useState(1.0);
  const [sfxGain, setSfxGain] = useState(0.9);
  const [ambientGain, setAmbientGain] = useState(AMBIENT_BED_VOLUME);
  const [musicGain, setMusicGain] = useState(MUSIC_SCORE_VOLUME);
  const [composingLyria, setComposingLyria] = useState(false);
  const [lyriaStatus, setLyriaStatus] = useState<string | null>(null);
  const [lyriaError, setLyriaError] = useState<string | null>(null);
  const [spatialStereo, setSpatialStereo] = useState(true);
  const [reverbAmount, setReverbAmount] = useState(0.18);
  const [reelChapters, setReelChapters] = useState<string[]>(() => [project.slug]);
  const [reelIncludeBumpers, setReelIncludeBumpers] = useState(true);
  const [reelBumperSec, setReelBumperSec] = useState(2.0);
  const [exportingReel, setExportingReel] = useState(false);
  const [exportReelJobId, setExportReelJobId] = useState<string | null>(null);
  const [exportReelProgressPct, setExportReelProgressPct] = useState<number | null>(null);
  const [exportReelStageText, setExportReelStageText] = useState<string>("");
  const reelPollSeqRef = useRef(0);
  const [exportReelUrl, setExportReelUrl] = useState<string | null>(null);
  const [exportReelSrtUrl, setExportReelSrtUrl] = useState<string | null>(null);
  const [exportReelVttUrl, setExportReelVttUrl] = useState<string | null>(null);
  const [exportReelMeta, setExportReelMeta] = useState<string | null>(null);
  const [exportReelError, setExportReelError] = useState<string | null>(null);
  const [exportingMix, setExportingMix] = useState(false);
  const [exportMixUrl, setExportMixUrl] = useState<string | null>(null);
  const [exportMixMeta, setExportMixMeta] = useState<string | null>(null);
  const [exportMixAnalysis, setExportMixAnalysis] = useState<MixAnalysis | null>(null);
  const [exportMixError, setExportMixError] = useState<string | null>(null);
  const [videoAspect, setVideoAspect] = useState<MotionAspectRatio>("landscape");
  const [videoSubtitles, setVideoSubtitles] = useState(false);
  const [videoTitleCard, setVideoTitleCard] = useState(true);
  const [videoPageScope, setVideoPageScope] = useState<"all" | "current">("all");
  const [exportingVideo, setExportingVideo] = useState(false);
  const [exportVideoJobId, setExportVideoJobId] = useState<string | null>(null);
  const [exportVideoProgressPct, setExportVideoProgressPct] = useState<number | null>(null);
  const [exportVideoStageText, setExportVideoStageText] = useState<string>("");
  const videoPollSeqRef = useRef(0);
  const [exportVideoUrl, setExportVideoUrl] = useState<string | null>(null);
  const [exportVideoPoster, setExportVideoPoster] = useState<string | null>(null);
  const [exportVideoSrtUrl, setExportVideoSrtUrl] = useState<string | null>(null);
  const [exportVideoVttUrl, setExportVideoVttUrl] = useState<string | null>(null);
  const [exportVideoCueCount, setExportVideoCueCount] = useState<number>(0);
  const [exportVideoPageSuffix, setExportVideoPageSuffix] = useState<string>("");
  const [exportVideoAspect, setExportVideoAspect] = useState<MotionAspectRatio>("landscape");
  const [exportVideoMeta, setExportVideoMeta] = useState<string | null>(null);
  const [exportVideoDims, setExportVideoDims] = useState<{ w: number; h: number }>({ w: 1280, h: 720 });
  const [exportVideoError, setExportVideoError] = useState<string | null>(null);

  useEffect(() => {
    setScriptReadingDir(null);
  }, [project.slug, project.reading_direction]);

  useEffect(() => {
    if (open) {
      setViewMode(initialViewMode);
      setSpreadOverridePage(null);
      setSpreadZoomed(false);
    } else {
      videoPollSeqRef.current += 1;
      reelPollSeqRef.current += 1;
      setExportingVideo(false);
      setExportingReel(false);
    }
    return () => {
      videoPollSeqRef.current += 1;
      reelPollSeqRef.current += 1;
    };
  }, [open, initialViewMode]);

  useEffect(() => {
    videoPollSeqRef.current += 1;
    reelPollSeqRef.current += 1;
    setExportingVideo(false);
    setExportingReel(false);
    setExportMixUrl(null);
    setExportMixMeta(null);
    setExportMixAnalysis(null);
    setExportMixError(null);
    setExportVideoJobId(null);
    setExportVideoProgressPct(null);
    setExportVideoStageText("");
    setExportVideoUrl(null);
    setExportVideoPoster(null);
    setExportVideoSrtUrl(null);
    setExportVideoVttUrl(null);
    setExportVideoCueCount(0);
    setExportVideoPageSuffix("");
    setExportVideoMeta(null);
    setExportVideoError(null);
    setReelChapters([project.slug]);
    setExportReelJobId(null);
    setExportReelProgressPct(null);
    setExportReelStageText("");
    setExportReelUrl(null);
    setExportReelSrtUrl(null);
    setExportReelVttUrl(null);
    setExportReelMeta(null);
    setExportReelError(null);
  }, [project.slug]);

  // Auto-hydrate latest saved Episode Reel (if already stitched in exports/) for immediate inline playback
  useEffect(() => {
    if (!open || !project.slug) return;
    let cancelled = false;
    void fetchProjectDiagnostics(project.slug)
      .then((diag) => {
        if (cancelled) return;
        const items = diag?.exports?.video_export_items ?? [];
        const reels = items
          .filter((it) => it.is_reel && Boolean(it.url))
          .sort((a, b) => (b.mtime ?? 0) - (a.mtime ?? 0));
        if (reels.length === 0) return;
        const latest = reels[0];
        const bust = Math.round((latest.mtime || Date.now() / 1000) * 1000);
        setExportReelUrl((prev) => prev ?? appendCacheBust(latest.url, bust));
        if (latest.srt_url) {
          setExportReelSrtUrl((prev) => prev ?? appendCacheBust(latest.srt_url!, bust));
        }
        if (latest.vtt_url) {
          setExportReelVttUrl((prev) => prev ?? appendCacheBust(latest.vtt_url!, bust));
        }
        setExportReelMeta(
          (prev) => prev ?? `Saved · ${(latest.size_bytes / (1024 * 1024)).toFixed(1)}MB`
        );
      })
      .catch(() => {
        // Non-fatal: reel preview still populates on demand when user clicks Stitch
      });
    return () => {
      cancelled = true;
    };
  }, [open, project.slug]);
  const [autoAdvance, setAutoAdvance] = useState(true);
  const [speed, setSpeed] = useState(1.0);
  const [muted, setMuted] = useState(false);

  const [loadingScript, setLoadingScript] = useState(false);
  const [beats, setBeats] = useState<PlaybackBeat[]>(() => initialBeats ?? []);
  const [audioUrls, setAudioUrls] = useState<Record<string, string>>(() => {
    const init: Record<string, string> = {};
    for (const b of initialBeats ?? []) {
      if (b.audio_url) init[b.beat_id] = b.audio_url;
    }
    return init;
  });
  const [clipBusts, setClipBusts] = useState<Record<string, number>>({});
  const [fallbackModes, setFallbackModes] = useState<Record<string, string | null>>({});
  const [activeIndex, setActiveIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [synthBusyId, setSynthBusyId] = useState<string | null>(null);
  const [batchSynthProgress, setBatchSynthProgress] = useState<{ done: number; total: number } | null>(null);
  const [regenBusyBeatId, setRegenBusyBeatId] = useState<string | null>(null);
  const [clipError, setClipError] = useState<string | null>(null);
  const [copiedWatchLink, setCopiedWatchLink] = useState(false);
  const [statusMessage, setStatusMessage] = useState("Ready to play comic.");
  const [autoCastBusy, setAutoCastBusy] = useState(false);
  const [progressPct, setProgressPct] = useState(0);

  const stopBeatAudio = useCallback(() => {
    if (silentTimerRef.current !== null && typeof window !== "undefined") {
      window.clearTimeout(silentTimerRef.current);
      silentTimerRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const stopAllAudio = useCallback(() => {
    stopBeatAudio();
    if (ambientAudioRef.current) {
      ambientAudioRef.current.pause();
      ambientAudioRef.current.currentTime = 0;
    }
    ambientSrcRef.current = "";
    stopMusicCrossfade(
      [musicAudioRef.current, musicAudioBRef.current],
      musicCrossfadeRef.current,
      { resetTime: true, clearSrcs: true }
    );
    musicSrcRef.current = "";
  }, [stopBeatAudio]);

  const clearHudTimer = useCallback(() => {
    if (hudTimerRef.current !== null && typeof window !== "undefined") {
      window.clearTimeout(hudTimerRef.current);
      hudTimerRef.current = null;
    }
  }, []);

  const wakeHud = useCallback(() => {
    clearHudTimer();
    setHudVisible(true);
    if (
      typeof window !== "undefined" &&
      shouldAutoHideWatchHud({ open, isPlaying, settingsOpen, hudInteracting })
    ) {
      hudTimerRef.current = window.setTimeout(() => {
        setHudVisible(false);
        hudTimerRef.current = null;
      }, WATCH_HUD_IDLE_MS);
    }
  }, [clearHudTimer, open, isPlaying, settingsOpen, hudInteracting]);

  const toggleFullscreen = useCallback(() => {
    if (typeof document === "undefined") return;
    if (document.fullscreenElement) {
      void document.exitFullscreen?.().catch(() => {});
      return;
    }
    const dlg = dialogRef.current;
    if (dlg && typeof dlg.requestFullscreen === "function") {
      void dlg.requestFullscreen().catch(() => {});
    }
  }, []);

  const handleClose = useCallback(() => {
    stopAllAudio();
    clearHudTimer();
    setIsPlaying(false);
    setSettingsOpen(false);
    setHudVisible(true);
    if (
      typeof document !== "undefined" &&
      document.fullscreenElement &&
      document.fullscreenElement === dialogRef.current
    ) {
      void document.exitFullscreen?.().catch(() => {});
    }
    onClose();
  }, [stopAllAudio, clearHudTimer, onClose]);

  useEffect(() => {
    if (!open || typeof document === "undefined") return;
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    onFsChange();
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, [open]);

  useEffect(() => {
    if (!shouldAutoHideWatchHud({ open, isPlaying, settingsOpen, hudInteracting })) {
      clearHudTimer();
      setHudVisible(true);
      return;
    }
    if (typeof window === "undefined") return;
    clearHudTimer();
    hudTimerRef.current = window.setTimeout(() => {
      setHudVisible(false);
      hudTimerRef.current = null;
    }, WATCH_HUD_IDLE_MS);
    return () => {
      clearHudTimer();
    };
  }, [open, isPlaying, settingsOpen, hudInteracting, clearHudTimer]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open) {
      if (!dlg.open) {
        if (typeof dlg.showModal === "function") {
          dlg.showModal();
        } else {
          dlg.setAttribute("open", "");
        }
      }
    } else if (dlg.open && typeof dlg.close === "function") {
      dlg.close();
    }
  }, [open]);

  useEffect(() => {
    setSelectedTtsEngineId(project.default_tts_engine_id ?? "");
  }, [project.slug, project.default_tts_engine_id]);

  const ttsEngines = useMemo(
    () => engines.filter((e) => e.enabled && (e.role === "tts" || e.adapter === "tiiny_ai")),
    [engines]
  );

  const locationNames = useMemo(() => {
    const map: Record<string, string> = {};
    for (const [id, loc] of Object.entries(project.locations ?? {})) {
      if (loc?.name) map[id] = loc.name;
    }
    return map;
  }, [project.locations]);

  const scriptReqSeqRef = useRef(0);

  const loadScript = useCallback(
    async (keepCurrentBeat = false) => {
      if (!open) return;
      const reqSeq = ++scriptReqSeqRef.current;
      setLoadingScript(true);
      try {
        const res = await getPlaybackScript(project.slug, {
          voiceMode,
          singleVoiceInstruct: voiceMode === "single" ? singleInstruct : "",
          includeSfx,
          engineId: selectedTtsEngineId || null,
          musicTheme: musicTheme || null,
        });
        if (scriptReqSeqRef.current !== reqSeq) return;
        setBeats(res.beats ?? []);
        setActiveTtsModel(res.tts_model ?? null);
        if (res.default_music_theme) {
          setDefaultMusicTheme(res.default_music_theme);
        }
        if (res.reading_direction === "rtl" || res.reading_direction === "ltr") {
          setScriptReadingDir(res.reading_direction);
        }
        const nextUrls: Record<string, string> = {};
        for (const b of res.beats ?? []) {
          if (b.audio_url) nextUrls[b.beat_id] = b.audio_url;
        }
        setAudioUrls(nextUrls);
        prefetchedRef.current.clear();
        if (!keepCurrentBeat) {
          const firstOnPage = (res.beats ?? []).findIndex((b) => b.page_number >= initialPageNumber);
          setActiveIndex(firstOnPage >= 0 ? firstOnPage : 0);
        }
        setStatusMessage(
          res.beat_count > 0
            ? `Loaded ${res.beat_count} beats (${res.cached_count}/${res.spoken_count} voiced lines cached).`
            : "No panels or dialogue found yet on this issue."
        );
      } catch (err) {
        if (scriptReqSeqRef.current !== reqSeq) return;
        setStatusMessage(
          err instanceof Error ? err.message : "Failed to load playback script."
        );
      } finally {
        if (scriptReqSeqRef.current === reqSeq) {
          setLoadingScript(false);
        }
      }
    },
    [open, project.slug, voiceMode, singleInstruct, includeSfx, initialPageNumber, selectedTtsEngineId, musicTheme]
  );

  const musicThemePrevRef = useRef<string>(musicTheme);

  useEffect(() => {
    if (!open) {
      scriptReqSeqRef.current += 1;
      stopAllAudio();
      if (audioCtxRef.current) {
        void audioCtxRef.current.close?.().catch(() => {});
        audioCtxRef.current = null;
        pannerRef.current = null;
        sourceAttachedRef.current = false;
      }
      clearHudTimer();
      setIsPlaying(false);
      setSettingsOpen(false);
      setHudVisible(true);
      if (
        typeof document !== "undefined" &&
        document.fullscreenElement &&
        document.fullscreenElement === dialogRef.current
      ) {
        void document.exitFullscreen?.().catch(() => {});
      }
      return;
    }
    void loadScript(false);
    return () => {
      stopAllAudio();
      clearHudTimer();
    };
  }, [open, project.slug, voiceMode, includeSfx, selectedTtsEngineId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Swapping musical score theme refreshes music_bed_url in place without resetting activeIndex or stopping playback
  useEffect(() => {
    if (musicThemePrevRef.current === musicTheme) return;
    musicThemePrevRef.current = musicTheme;
    if (!open) return;
    void loadScript(true);
  }, [open, musicTheme, loadScript]);

  const activeBeat = beats[activeIndex] ?? null;

  const prefetchUpcoming = useCallback(
    async (startIdx: number, beatList: PlaybackBeat[], currentUrls: Record<string, string>) => {
      const lookahead: string[] = [];
      for (let i = startIdx; i < Math.min(beatList.length, startIdx + 3); i++) {
        const b = beatList[i];
        if (!b || b.kind === "silent_panel") continue;
        if (currentUrls[b.beat_id] || prefetchedRef.current.has(b.beat_id)) continue;
        lookahead.push(b.beat_id);
        prefetchedRef.current.add(b.beat_id);
      }
      if (lookahead.length === 0) return;
      try {
        const res = await synthesizePlaybackBeats(project.slug, {
          beat_ids: lookahead,
          voice_mode: voiceMode,
          single_voice_instruct: voiceMode === "single" ? singleInstruct : "",
          include_sfx: includeSfx,
          engine_id: selectedTtsEngineId || null,
          music_theme: musicTheme || null,
        });
        const items: SynthesizeBeatResult[] = res.results ?? [res];
        setAudioUrls((prev) => {
          const next = { ...prev };
          for (const item of items) {
            if (item.audio_url) next[item.beat_id] = item.audio_url;
          }
          return next;
        });
        setFallbackModes((prev) => {
          const next = { ...prev };
          for (const item of items) {
            next[item.beat_id] = item.fallback_mode ?? null;
          }
          return next;
        });
      } catch {
        for (const bid of lookahead) prefetchedRef.current.delete(bid);
      }
    },
    [project.slug, voiceMode, singleInstruct, includeSfx, selectedTtsEngineId, musicTheme]
  );

  const advanceBeat = useCallback(
    (delta: number) => {
      stopBeatAudio();
      setProgressPct(0);
      setSpreadOverridePage(null);
      setActiveIndex((cur) => {
        const next = cur + delta;
        if (next < 0) return 0;
        if (next >= beats.length) {
          setIsPlaying(false);
          setStatusMessage("Reached end of issue.");
          return cur;
        }
        return next;
      });
    },
    [beats.length, stopBeatAudio]
  );

  const jumpPage = useCallback(
    (delta: number) => {
      if (beats.length === 0) return;
      const curPage = activeBeat?.page_number ?? initialPageNumber;
      const pageNums = Array.from(new Set(beats.map((b) => b.page_number))).sort((a, b) => a - b);
      const curPos = pageNums.indexOf(curPage);
      const targetPage = pageNums[Math.max(0, Math.min(pageNums.length - 1, curPos + delta))];
      if (targetPage === undefined) return;
      const nextIdx = beats.findIndex((b) => b.page_number === targetPage);
      if (nextIdx >= 0) {
        stopBeatAudio();
        setProgressPct(0);
        setSpreadOverridePage(null);
        setActiveIndex(nextIdx);
      }
    },
    [beats, activeBeat, initialPageNumber, stopBeatAudio]
  );

  // Playback engine effect
  useEffect(() => {
    if (!open || !isPlaying || !activeBeat) return;
    let cancelled = false;
    stopBeatAudio();
    setProgressPct(0);

    const playCurrent = async () => {
      if (activeBeat.kind === "silent_panel") {
        setStatusMessage(
          `Visual beat — Page ${activeBeat.page_number} ${activeBeat.slot_id}${
            activeBeat.ambient_mood ? ` (${activeBeat.ambient_mood})` : ""
          }`
        );
        void prefetchUpcoming(activeIndex + 1, beats, audioUrls);
        if (autoAdvance && typeof window !== "undefined") {
          const baseMs = activeBeat.duration_sec > 0 ? activeBeat.duration_sec * 1000 : 2400;
          const waitMs = Math.round(baseMs / speed);
          silentTimerRef.current = window.setTimeout(() => {
            if (!cancelled) advanceBeat(1);
          }, waitMs);
        }
        return;
      }

      const isSfxBeat = activeBeat.kind === "sfx";
      let url: string | null = audioUrls[activeBeat.beat_id] ?? activeBeat.audio_url ?? null;
      let fbMode: string | null = fallbackModes[activeBeat.beat_id] ?? null;
      setClipError(null);
      if (!url && (allowBrowserSpeechFallback ? fbMode !== "browser_speech" : true)) {
        setSynthBusyId(activeBeat.beat_id);
        setStatusMessage(
          isSfxBeat
            ? `Synthesizing SFX · ${activeBeat.sfx_text || activeBeat.text}...`
            : `Generating clip for ${activeBeat.speaker || "Narrator"}...`
        );
        try {
          const res = await synthesizePlaybackBeats(project.slug, {
            beat_id: activeBeat.beat_id,
            voice_mode: voiceMode,
            single_voice_instruct: voiceMode === "single" ? singleInstruct : "",
            include_sfx: includeSfx,
            engine_id: selectedTtsEngineId || null,
            music_theme: musicTheme || null,
          });
          if (cancelled) return;
          url = res.audio_url ?? null;
          fbMode = res.fallback_mode ?? null;
          if (url) {
            setAudioUrls((prev) => ({ ...prev, [activeBeat.beat_id]: url! }));
          }
          setFallbackModes((prev) => ({ ...prev, [activeBeat.beat_id]: fbMode }));
        } catch (err) {
          fbMode = "browser_speech";
          setStatusMessage(
            err instanceof Error ? err.message : "Studio voice clip failed to generate."
          );
        } finally {
          if (!cancelled) setSynthBusyId(null);
        }
      }

      if (cancelled) return;
      void prefetchUpcoming(activeIndex + 1, beats, {
        ...audioUrls,
        ...(url ? { [activeBeat.beat_id]: url } : {}),
      });

      if (url && audioRef.current) {
        const styleSuffix =
          !isSfxBeat && activeBeat.style && activeBeat.style !== "speech"
            ? ` (${activeBeat.style})`
            : "";
        setStatusMessage(
          isSfxBeat
            ? `SFX · ${activeBeat.sfx_text || activeBeat.text}`
            : `${activeBeat.speaker || "Narrator"}${styleSuffix} — Studio voice clip`
        );
        const started = await startBeatAudioElement(audioRef.current, url, {
          cacheBust: cacheBust + (clipBusts[activeBeat.beat_id] ?? 0),
          speed,
          muted,
          onEnded: () => {
            if (!cancelled && autoAdvance) {
              const gapMs = Math.round(BEAT_GAP_MS / speed);
              if (typeof window !== "undefined") {
                silentTimerRef.current = window.setTimeout(() => {
                  if (!cancelled) advanceBeat(1);
                }, gapMs);
              } else {
                advanceBeat(1);
              }
            } else if (!cancelled) {
              setIsPlaying(false);
            }
          },
          onProgressPct: (pct) => {
            setProgressPct(pct);
          },
        });
        if (!started && !cancelled) {
          setIsPlaying(false);
          setStatusMessage("Click Play to resume browser audio playback.");
        }
        return;
      }

      if (isSfxBeat) {
        setStatusMessage(`SFX · ${activeBeat.sfx_text || activeBeat.text}`);
        if (autoAdvance && typeof window !== "undefined") {
          const sfxMs = Math.round(((activeBeat.duration_sec || 0.55) * 1000) / speed);
          silentTimerRef.current = window.setTimeout(() => {
            if (!cancelled) advanceBeat(1);
          }, sfxMs);
        }
        return;
      }

      if (
        allowBrowserSpeechFallback &&
        typeof window !== "undefined" &&
        "speechSynthesis" in window &&
        typeof SpeechSynthesisUtterance !== "undefined"
      ) {
        const utt = new SpeechSynthesisUtterance(activeBeat.text);
        utt.rate = speed;
        utt.volume = muted ? 0 : 1;
        utt.onend = () => {
          if (!cancelled && autoAdvance) {
            const gapMs = Math.round(BEAT_GAP_MS / speed);
            silentTimerRef.current = window.setTimeout(() => {
              if (!cancelled) advanceBeat(1);
            }, gapMs);
          } else if (!cancelled) {
            setIsPlaying(false);
          }
        };
        setStatusMessage(`${activeBeat.speaker || "Narrator"} — Browser Speech fallback`);
        window.speechSynthesis.speak(utt);
      } else {
        setClipError(
          "Studio voice clip unavailable — click Retry clip or Generate missing clips."
        );
        setIsPlaying(false);
        wakeHud();
      }
    };

    void playCurrent();
    return () => {
      cancelled = true;
    };
  }, [
    open,
    isPlaying,
    activeIndex,
    activeBeat?.beat_id, // eslint-disable-line react-hooks/exhaustive-deps
  ]);

  useEffect(() => {
    if (!isPlaying) {
      stopBeatAudio();
    }
  }, [isPlaying, stopBeatAudio]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = speed;
      audioRef.current.muted = muted;
    }
  }, [speed, muted]);

  useEffect(() => {
    syncAmbientAudio(ambientAudioRef.current, {
      open,
      isPlaying,
      ambientBedUrl: activeBeat?.ambient_bed_url,
      muted,
      enabled: ambientEnabled,
      volume: ambientGain,
      cacheBust,
      currentSrcRef: ambientSrcRef,
    });
  }, [open, isPlaying, activeBeat?.ambient_bed_url, muted, ambientEnabled, ambientGain, cacheBust]);

  useEffect(() => {
    const isSpeechBeat =
      Boolean(activeBeat) &&
      activeBeat?.kind !== "silent_panel" &&
      activeBeat?.kind !== "sfx";
    syncMusicAudio(musicAudioRef.current, {
      open,
      isPlaying,
      musicBedUrl: activeBeat?.music_bed_url ?? null,
      muted,
      enabled: musicEnabled,
      volume: musicGain,
      ducking: isSpeechBeat,
      cacheBust,
      currentSrcRef: musicSrcRef,
      secondaryEl: musicAudioBRef.current,
      crossfadeState: musicCrossfadeRef.current,
    });
  }, [open, isPlaying, activeBeat?.music_bed_url, activeBeat?.kind, muted, musicEnabled, musicGain, cacheBust]);

  // Guarantee crossfade timers & dual decks are torn down on unmount
  useEffect(() => {
    const cfState = musicCrossfadeRef.current;
    return () => {
      stopMusicCrossfade([musicAudioRef.current, musicAudioBRef.current], cfState, {
        resetTime: true,
        clearSrcs: true,
      });
      musicSrcRef.current = "";
    };
  }, []);

  useEffect(() => {
    if (!audioRef.current) return;
    const isSfx = activeBeat?.kind === "sfx";
    audioRef.current.volume = Math.max(0, Math.min(1, isSfx ? sfxGain : voiceGain));
  }, [activeBeat?.kind, sfxGain, voiceGain]);

  // Live Web Audio StereoPannerNode for real-time Watch Mode spatial panning (graceful fallback if unavailable)
  useEffect(() => {
    const panVal = spatialStereo
      ? Math.max(-1, Math.min(1, typeof activeBeat?.pan === "number" ? activeBeat.pan : 0))
      : 0;
    if (
      open &&
      isPlaying &&
      audioRef.current &&
      !sourceAttachedRef.current &&
      typeof window !== "undefined"
    ) {
      const AudioCtxCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (typeof AudioCtxCtor === "function") {
        try {
          const ctx = new AudioCtxCtor();
          if (
            typeof ctx.createMediaElementSource === "function" &&
            typeof ctx.createStereoPanner === "function"
          ) {
            const src = ctx.createMediaElementSource(audioRef.current);
            const panner = ctx.createStereoPanner();
            panner.pan.value = panVal;
            src.connect(panner);
            panner.connect(ctx.destination);
            audioCtxRef.current = ctx;
            pannerRef.current = panner;
            sourceAttachedRef.current = true;
          } else {
            void ctx.close?.().catch(() => {});
          }
        } catch {
          // Graceful fallback to unpanned native HTMLAudioElement
        }
      }
    }
    if (pannerRef.current) {
      try {
        pannerRef.current.pan.value = panVal;
      } catch {
        // Ignore panner range errors
      }
    }
    if (open && isPlaying && audioCtxRef.current?.state === "suspended") {
      void audioCtxRef.current.resume().catch(() => {});
    }
  }, [open, isPlaying, activeBeat?.pan, spatialStereo]);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        void audioCtxRef.current.close?.().catch(() => {});
        audioCtxRef.current = null;
        pannerRef.current = null;
        sourceAttachedRef.current = false;
      }
    };
  }, []);

  const effectiveReadingDir: ReadingDirection =
    scriptReadingDir ?? project.reading_direction ?? "ltr";
  const spreadPairs = useMemo(
    () => buildSpreadPairs(project.pages, { singlePage: isNarrowViewport }),
    [project.pages, isNarrowViewport]
  );
  const activePageNum = spreadOverridePage ?? activeBeat?.page_number ?? initialPageNumber;
  const activeSpreadIndex = useMemo(() => {
    const found = spreadPairs.findIndex((pair) =>
      pair.some((pg) => pg.page_number === activePageNum)
    );
    return found >= 0 ? found : 0;
  }, [spreadPairs, activePageNum]);
  const activeSpread = useMemo(() => {
    return spreadPairs[activeSpreadIndex] ?? [];
  }, [spreadPairs, activeSpreadIndex]);
  const orderedActiveSpread = useMemo(
    () => orderSpreadForDisplay(activeSpread, effectiveReadingDir),
    [activeSpread, effectiveReadingDir]
  );

  const jumpToSpreadIndex = useCallback(
    (targetIdx: number) => {
      if (spreadPairs.length === 0) return;
      const clamped = Math.max(0, Math.min(spreadPairs.length - 1, targetIdx));
      const targetPair = spreadPairs[clamped];
      if (!targetPair || targetPair.length === 0) return;
      const targetPageNum = targetPair[0].page_number;
      const targetPageSet = new Set(targetPair.map((p) => p.page_number));
      stopBeatAudio();
      setProgressPct(0);
      const beatIdx = beats.findIndex((b) => targetPageSet.has(b.page_number));
      if (beatIdx >= 0) {
        setSpreadOverridePage(null);
        setActiveIndex(beatIdx);
      } else {
        setSpreadOverridePage(targetPageNum);
      }
      wakeHud();
    },
    [spreadPairs, beats, stopBeatAudio, wakeHud]
  );

  const jumpSpread = useCallback(
    (delta: number) => {
      jumpToSpreadIndex(activeSpreadIndex + delta);
    },
    [activeSpreadIndex, jumpToSpreadIndex]
  );

  // Clear spreadOverridePage whenever activeIndex moves naturally during playback
  useEffect(() => {
    if (isPlaying) {
      setSpreadOverridePage(null);
    }
  }, [isPlaying, activeIndex]);

  // Keyboard navigation
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          Boolean(target.isContentEditable))
      ) {
        return;
      }
      const lower = e.key.toLowerCase();
      if (e.key === " ") {
        if (target?.closest("button, a, [role='button'], summary")) return;
        e.preventDefault();
        setIsPlaying((p) => (p ? false : beats.length > 0));
        wakeHud();
      } else if (viewMode === "spread" && !isPlaying && e.key === "Home") {
        e.preventDefault();
        jumpToSpreadIndex(0);
      } else if (viewMode === "spread" && !isPlaying && e.key === "End") {
        e.preventDefault();
        jumpToSpreadIndex(spreadPairs.length - 1);
      } else if (e.key === "ArrowRight" && e.shiftKey) {
        e.preventDefault();
        if (viewMode === "spread") {
          jumpSpread(effectiveReadingDir === "rtl" ? -1 : 1);
        } else {
          jumpPage(1);
          wakeHud();
        }
      } else if (e.key === "ArrowLeft" && e.shiftKey) {
        e.preventDefault();
        if (viewMode === "spread") {
          jumpSpread(effectiveReadingDir === "rtl" ? 1 : -1);
        } else {
          jumpPage(-1);
          wakeHud();
        }
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (viewMode === "spread" && !isPlaying) {
          jumpSpread(effectiveReadingDir === "rtl" ? -1 : 1);
        } else {
          advanceBeat(1);
          wakeHud();
        }
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (viewMode === "spread" && !isPlaying) {
          jumpSpread(effectiveReadingDir === "rtl" ? 1 : -1);
        } else {
          advanceBeat(-1);
          wakeHud();
        }
      } else if (lower === "m") {
        setMuted((m) => !m);
        wakeHud();
      } else if (lower === "v") {
        setViewMode((vm) => (vm === "cinema" ? "spread" : "cinema"));
        wakeHud();
      } else if (lower === "z" && viewMode === "spread") {
        setSpreadZoomed((z) => !z);
        wakeHud();
      } else if (lower === "f") {
        e.preventDefault();
        toggleFullscreen();
        wakeHud();
      } else if (lower === "c") {
        setShowCaptions((c) => !c);
        wakeHud();
      } else if (lower === "s") {
        setSettingsOpen((s) => !s);
        wakeHud();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    open,
    beats.length,
    viewMode,
    isPlaying,
    effectiveReadingDir,
    spreadPairs.length,
    advanceBeat,
    jumpPage,
    jumpSpread,
    jumpToSpreadIndex,
    toggleFullscreen,
    wakeHud,
  ]);

  const beatDisplay = useMemo(
    () => (activeBeat ? formatBeatDisplay(activeBeat, locationNames) : null),
    [activeBeat, locationNames]
  );

  const spokenBeats = useMemo(
    () =>
      beats.filter(
        (b) => b.kind !== "silent_panel" && (b.kind === "sfx" || Boolean((b.text || "").trim()))
      ),
    [beats]
  );
  const missingClips = useMemo(
    () => spokenBeats.filter((b) => !audioUrls[b.beat_id] && !b.audio_url),
    [spokenBeats, audioUrls]
  );
  const readyClipCount = spokenBeats.length - missingClips.length;

  const generateMissingClips = useCallback(async () => {
    if (missingClips.length === 0 || batchSynthProgress) return;
    setClipError(null);
    const total = missingClips.length;
    let done = 0;
    let failed = 0;
    setBatchSynthProgress({ done: 0, total });
    setStatusMessage(`Generating ${total} missing voice clip${total === 1 ? "" : "s"}...`);
    try {
      for (let i = 0; i < missingClips.length; i += 2) {
        if (!openRef.current) break;
        const chunk = missingClips.slice(i, i + 2);
        try {
          const res = await synthesizePlaybackBeats(project.slug, {
            beat_ids: chunk.map((b) => b.beat_id),
            voice_mode: voiceMode,
            single_voice_instruct: voiceMode === "single" ? singleInstruct : "",
            include_sfx: includeSfx,
            engine_id: selectedTtsEngineId || null,
            music_theme: musicTheme || null,
          });
          const items: SynthesizeBeatResult[] = res.results ?? [res];
          setAudioUrls((prev) => {
            const next = { ...prev };
            for (const item of items) {
              if (item.audio_url) next[item.beat_id] = item.audio_url;
            }
            return next;
          });
          setFallbackModes((prev) => {
            const next = { ...prev };
            for (const item of items) {
              next[item.beat_id] = item.fallback_mode ?? null;
            }
            return next;
          });
          for (const item of items) {
            if (!item.audio_url) failed += 1;
          }
        } catch {
          failed += chunk.length;
        }
        done += chunk.length;
        if (openRef.current) {
          setBatchSynthProgress({ done: Math.min(done, total), total });
        }
      }
      if (openRef.current) {
        if (failed > 0) {
          setStatusMessage(
            `Generated ${Math.max(0, total - failed)}/${total} clips (${failed} unavailable).`
          );
        } else {
          setStatusMessage(`All ${spokenBeats.length} voice clips ready.`);
        }
      }
    } finally {
      if (openRef.current) {
        setBatchSynthProgress(null);
      }
    }
  }, [
    missingClips,
    batchSynthProgress,
    project.slug,
    voiceMode,
    singleInstruct,
    includeSfx,
    selectedTtsEngineId,
    musicTheme,
    spokenBeats.length,
  ]);

  const regenerateActiveClip = useCallback(async () => {
    if (!activeBeat || activeBeat.kind === "silent_panel") return;
    if (regenBusyBeatId) return;
    stopBeatAudio();
    setIsPlaying(false);
    setClipError(null);
    setRegenBusyBeatId(activeBeat.beat_id);
    setStatusMessage(
      activeBeat.kind === "sfx"
        ? `Regenerating SFX clip · ${activeBeat.sfx_text || activeBeat.text}...`
        : `Regenerating voice clip for ${activeBeat.speaker || "Narrator"}...`
    );
    try {
      const res = await synthesizePlaybackBeats(project.slug, {
        beat_id: activeBeat.beat_id,
        force: true,
        voice_mode: voiceMode,
        single_voice_instruct: voiceMode === "single" ? singleInstruct : "",
        include_sfx: includeSfx,
        engine_id: selectedTtsEngineId || null,
        music_theme: musicTheme || null,
      });
      const item: SynthesizeBeatResult = res.results?.[0] ?? res;
      if (item.audio_url) {
        setAudioUrls((prev) => ({ ...prev, [activeBeat.beat_id]: item.audio_url! }));
        setClipBusts((prev) => ({
          ...prev,
          [activeBeat.beat_id]: (prev[activeBeat.beat_id] ?? 0) + 1,
        }));
        setFallbackModes((prev) => ({ ...prev, [activeBeat.beat_id]: item.fallback_mode ?? null }));
        setStatusMessage(`Regenerated voice clip for ${activeBeat.speaker || "Narrator"}.`);
      } else {
        setClipError(item.warning || "Could not regenerate studio voice clip.");
        setStatusMessage(item.warning || "Could not regenerate studio voice clip.");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to regenerate clip.";
      setClipError(msg);
      setStatusMessage(msg);
    } finally {
      setRegenBusyBeatId(null);
    }
  }, [activeBeat, regenBusyBeatId, stopBeatAudio, project.slug, voiceMode, singleInstruct, includeSfx, selectedTtsEngineId, musicTheme]);

  const copyWatchLink = useCallback(async () => {
    if (typeof window === "undefined") return;
    const rel = buildStudioUrl({
      slug: project.slug,
      pageNumber: activePageNum,
      watch: true,
    });
    const fullUrl = `${window.location.origin}${rel}`;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(fullUrl);
      }
      setCopiedWatchLink(true);
      setStatusMessage("Copied direct Watch Mode link.");
      window.setTimeout(() => setCopiedWatchLink(false), 2000);
    } catch {
      setStatusMessage(fullUrl);
    }
  }, [project.slug, activePageNum]);

  if (!open) return null;

  const activeStageImg = activeBeat?.page_image_url
    ? projectFileUrl(project.slug, activeBeat.page_image_url.replace(/^\/api\/projects\/[^/]+\/files\//, ""), cacheBust)
    : activeBeat?.panel_image_url
      ? projectFileUrl(project.slug, activeBeat.panel_image_url.replace(/^\/api\/projects\/[^/]+\/files\//, ""), cacheBust)
      : null;

  const activeBbox: NormRect = activeBeat?.page_image_url
    ? activeBeat.panel_bbox
    : [0, 0, 1, 1];

  const itemCoords = activeBeat?.page_image_url ? activeBeat.item_coords : null;
  const pageItemCoords: NormRect | null = itemCoords
    ? itemCoords.length === 4
      ? [
          activeBbox[0] + itemCoords[0] * (activeBbox[2] - activeBbox[0]),
          activeBbox[1] + itemCoords[1] * (activeBbox[3] - activeBbox[1]),
          activeBbox[0] + itemCoords[2] * (activeBbox[2] - activeBbox[0]),
          activeBbox[1] + itemCoords[3] * (activeBbox[3] - activeBbox[1]),
        ]
      : [
          activeBbox[0] + Math.max(0, itemCoords[0] - 0.08) * (activeBbox[2] - activeBbox[0]),
          activeBbox[1] + Math.max(0, itemCoords[1] - 0.08) * (activeBbox[3] - activeBbox[1]),
          activeBbox[0] + Math.min(1, itemCoords[0] + 0.08) * (activeBbox[2] - activeBbox[0]),
          activeBbox[1] + Math.min(1, itemCoords[1] + 0.08) * (activeBbox[3] - activeBbox[1]),
        ]
    : null;

  const isChromeVisible = hudVisible || settingsOpen || !isPlaying;
  const shouldShowCaption = Boolean(
    showCaptions &&
      !(viewMode === "spread" && !isPlaying) &&
      activeBeat &&
      beatDisplay &&
      (beatDisplay.isSfx || Boolean((activeBeat.text || "").trim()))
  );

  return (
    <dialog
      ref={dialogRef}
      data-testid="comic-player-modal"
      aria-labelledby="comic-player-title"
      onCancel={(e) => {
        e.preventDefault();
        if (settingsOpen) {
          setSettingsOpen(false);
          wakeHud();
          return;
        }
        handleClose();
      }}
      className={`fixed inset-0 m-0 w-screen h-[100dvh] max-w-none max-h-none bg-black text-[#E6E8EC] p-0 border-0 overflow-hidden overscroll-contain open:flex flex-col z-50 relative backdrop:bg-black/95 backdrop:overflow-hidden backdrop:overscroll-contain ${
        !isChromeVisible ? "cursor-none" : ""
      }`}
    >
      {/* Hidden native audio elements (primary voice/SFX + ambient bed + adaptive musical score) */}
      <audio ref={audioRef} data-testid="primary-beat-audio" className="hidden" />
      <audio
        ref={ambientAudioRef}
        loop
        data-testid="ambient-bed-audio"
        className="hidden"
      />
      <audio
        ref={musicAudioRef}
        loop
        data-testid="music-score-audio"
        className="hidden"
      />
      <audio
        ref={musicAudioBRef}
        loop
        data-testid="music-score-audio-b"
        className="hidden"
      />

      {/* Full-bleed Theater Stage */}
      <div
        className={`flex-1 min-h-0 w-full h-full flex items-center justify-center overflow-hidden relative ${
          viewMode === "cinema" ? "p-0" : "px-2 py-4"
        }`}
        onPointerMove={(e) => {
          if (e.pointerType === "mouse") {
            wakeHud();
          }
        }}
        onPointerDown={(e) => {
          const target = e.target as HTMLElement | null;
          if (target?.closest('[data-watch-chrome="true"]')) return;
          if (e.pointerType === "touch") {
            touchStartRef.current = { x: e.clientX, y: e.clientY, time: Date.now() };
          }
        }}
        onPointerUp={(e) => {
          const target = e.target as HTMLElement | null;
          if (target?.closest('[data-watch-chrome="true"]')) {
            touchStartRef.current = null;
            return;
          }
          if (e.pointerType === "touch") {
            const start = touchStartRef.current;
            touchStartRef.current = null;
            if (start) {
              const dx = e.clientX - start.x;
              const dy = e.clientY - start.y;
              if (Math.abs(dx) >= 48 && Math.abs(dx) > Math.abs(dy) * 1.4) {
                if (viewMode === "spread" && !isPlaying) {
                  const dirMult = effectiveReadingDir === "rtl" ? -1 : 1;
                  jumpSpread((dx < 0 ? 1 : -1) * dirMult);
                } else {
                  advanceBeat(dx < 0 ? 1 : -1);
                  wakeHud();
                }
                return;
              }
            }
            if (settingsOpen) {
              setSettingsOpen(false);
              wakeHud();
              return;
            }
            if (hudVisible && isPlaying) {
              clearHudTimer();
              setHudVisible(false);
            } else {
              wakeHud();
            }
            return;
          }
          if (settingsOpen) {
            setSettingsOpen(false);
            wakeHud();
            return;
          }
          if (viewMode === "spread") {
            wakeHud();
            return;
          }
          if (isPlaying) {
            stopBeatAudio();
            ambientAudioRef.current?.pause();
            stopMusicCrossfade(
              [musicAudioRef.current, musicAudioBRef.current],
              musicCrossfadeRef.current,
              { resetTime: false, clearSrcs: false }
            );
            setIsPlaying(false);
          } else if (beats.length > 0) {
            setIsPlaying(true);
          }
          wakeHud();
        }}
      >
        {viewMode === "cinema" ? (
          <div
            className="w-full h-full flex items-center justify-center min-h-0 min-w-0"
            style={{ containerType: "size" }}
          >
            <div
              className="relative overflow-hidden bg-black"
              style={{
                width: "min(100cqw, calc(100cqh * 1280 / 1816))",
                height: "min(100cqh, calc(100cqw * 1816 / 1280))",
              }}
            >
              {activeStageImg ? (
                <div
                  data-testid="player-cinema-stage"
                  className="w-full h-full relative transition-transform duration-700 ease-out will-change-transform"
                  style={{
                    transform: computeCinemaCameraTransform(activeBbox, zoomFocus),
                    transformOrigin: "center center",
                  }}
                >
                  <img
                    src={activeStageImg}
                    alt={`Page ${activePageNum} ${activeBeat?.slot_id ?? ""}`}
                    className="w-full h-full object-contain block select-none"
                  />
                  {showGuides && zoomFocus && activeBeat?.page_image_url && (
                    <div
                      data-testid="player-panel-guide"
                      aria-hidden="true"
                      className="pointer-events-none absolute border-2 border-[#00CEC9]/75 rounded-md shadow-[0_0_24px_rgba(0,206,201,0.35)] transition-all duration-500"
                      style={{
                        left: `${activeBbox[0] * 100}%`,
                        top: `${activeBbox[1] * 100}%`,
                        width: `${(activeBbox[2] - activeBbox[0]) * 100}%`,
                        height: `${(activeBbox[3] - activeBbox[1]) * 100}%`,
                      }}
                    />
                  )}
                  {showGuides && pageItemCoords && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute border-2 border-[#E5484D] rounded-lg animate-pulse"
                      style={{
                        left: `${pageItemCoords[0] * 100}%`,
                        top: `${pageItemCoords[1] * 100}%`,
                        width: `${(pageItemCoords[2] - pageItemCoords[0]) * 100}%`,
                        height: `${(pageItemCoords[3] - pageItemCoords[1]) * 100}%`,
                      }}
                    />
                  )}
                </div>
              ) : (
                <div className="w-full h-full flex flex-col items-center justify-center p-6 text-center text-sm text-[#8C93A3]">
                  <p>No rendered image on Page {activePageNum} yet.</p>
                  {activeBeat?.text && (
                    <p className="mt-2 max-w-md text-[#E6E8EC] italic">"{activeBeat.text}"</p>
                  )}
                </div>
              )}
            </div>
          </div>
        ) : (
          <div
            data-testid="player-spread-stage"
            data-reading-direction={effectiveReadingDir}
            data-spread-layout={isNarrowViewport ? "single" : "double"}
            className="w-full h-full flex flex-col items-center justify-center relative px-2 sm:px-16 pt-14 pb-44 sm:pb-44"
          >
            {/* Left / Right Edge Page-Turn Controls (LTR/RTL aware) */}
            {spreadPairs.length > 1 && (() => {
              const leftDelta = effectiveReadingDir === "rtl" ? 1 : -1;
              const rightDelta = effectiveReadingDir === "rtl" ? -1 : 1;
              const leftDisabled =
                leftDelta < 0
                  ? activeSpreadIndex <= 0
                  : activeSpreadIndex >= spreadPairs.length - 1;
              const rightDisabled =
                rightDelta < 0
                  ? activeSpreadIndex <= 0
                  : activeSpreadIndex >= spreadPairs.length - 1;
              const leftIsNext = leftDelta > 0;
              return (
                <>
                  <button
                    type="button"
                    data-watch-chrome="true"
                    data-testid={leftIsNext ? "spread-next-btn" : "spread-prev-btn"}
                    disabled={leftDisabled}
                    aria-label={
                      leftIsNext
                        ? `Next spread (${effectiveReadingDir.toUpperCase()})`
                        : `Previous spread (${effectiveReadingDir.toUpperCase()})`
                    }
                    title={leftIsNext ? "Next spread (Left arrow)" : "Previous spread (Left arrow)"}
                    onClick={() => jumpSpread(leftDelta)}
                    className="absolute left-1.5 sm:left-4 top-1/2 -translate-y-1/2 z-20 min-h-[44px] min-w-[44px] rounded-full bg-black/60 sm:bg-black/75 hover:bg-black/90 border border-white/[0.16] text-white/90 hover:text-white disabled:opacity-25 disabled:cursor-not-allowed flex items-center justify-center shadow-xl cursor-pointer transition-colors"
                  >
                    <ChevronLeft className="w-5 h-5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    data-watch-chrome="true"
                    data-testid={leftIsNext ? "spread-prev-btn" : "spread-next-btn"}
                    disabled={rightDisabled}
                    aria-label={
                      leftIsNext
                        ? `Previous spread (${effectiveReadingDir.toUpperCase()})`
                        : `Next spread (${effectiveReadingDir.toUpperCase()})`
                    }
                    title={leftIsNext ? "Previous spread (Right arrow)" : "Next spread (Right arrow)"}
                    onClick={() => jumpSpread(rightDelta)}
                    className="absolute right-1.5 sm:right-4 top-1/2 -translate-y-1/2 z-20 min-h-[44px] min-w-[44px] rounded-full bg-black/60 sm:bg-black/75 hover:bg-black/90 border border-white/[0.16] text-white/90 hover:text-white disabled:opacity-25 disabled:cursor-not-allowed flex items-center justify-center shadow-xl cursor-pointer transition-colors"
                  >
                    <ChevronRight className="w-5 h-5" aria-hidden="true" />
                  </button>
                </>
              );
            })()}

            {/* Open Book Spread Container */}
            <div
              role={spreadZoomed ? "region" : undefined}
              aria-label={spreadZoomed ? "Zoomed comic spread" : undefined}
              tabIndex={spreadZoomed ? 0 : undefined}
              className={`w-full flex-1 min-h-0 flex ${
                spreadZoomed
                  ? "overflow-auto items-start justify-start p-2"
                  : "overflow-hidden items-center justify-center"
              }`}
            >
              <div
                data-testid="player-spread-book"
                className={`relative flex items-center justify-center transition-all duration-300 ${
                  orderedActiveSpread.length === 2 ? "gap-0.5 sm:gap-1" : "gap-0"
                } ${spreadZoomed ? "h-[115dvh] shrink-0 mx-auto" : "h-full max-w-full"}`}
              >
                {orderedActiveSpread.map((pg, idxInSpread) => {
                  const pUrl = pg.composite_path
                    ? projectFileUrl(project.slug, pg.composite_path, cacheBust)
                    : null;
                  const isCurrentPg = pg.page_number === activePageNum;
                  const isPaired = orderedActiveSpread.length === 2;
                  const isLeftLeaf = isPaired && idxInSpread === 0;
                  const isRightLeaf = isPaired && idxInSpread === 1;
                  const pgLabel =
                    pg.template_id === "front_cover_hero"
                      ? "Front Cover"
                      : pg.template_id === "back_cover_dossier"
                      ? "Back Cover"
                      : `Page ${pg.page_number}`;
                  return (
                    <button
                      key={pg.page_number}
                      type="button"
                      data-watch-chrome="true"
                      data-testid={`spread-page-${pg.page_number}`}
                      aria-label={`Select ${pgLabel}`}
                      aria-current={isCurrentPg ? "page" : undefined}
                      onClick={() => {
                        stopBeatAudio();
                        const idx = beats.findIndex((b) => b.page_number === pg.page_number);
                        if (idx >= 0) {
                          setSpreadOverridePage(null);
                          setActiveIndex(idx);
                        } else {
                          setSpreadOverridePage(pg.page_number);
                        }
                      }}
                      className={`relative aspect-[1280/1816] shrink-0 overflow-hidden border transition-all cursor-pointer bg-[#12141A] ${
                        spreadZoomed
                          ? "h-full w-auto"
                          : isPaired
                          ? "h-full w-auto max-h-full max-w-[44dvw]"
                          : isNarrowViewport
                          ? "w-[88dvw] max-h-full h-auto"
                          : "h-full w-auto max-h-full max-w-[88dvw]"
                      } ${
                        isLeftLeaf
                          ? "rounded-l-lg rounded-r-[2px]"
                          : isRightLeaf
                          ? "rounded-r-lg rounded-l-[2px]"
                          : "rounded-lg"
                      } ${
                        isCurrentPg
                          ? "border-[#E5484D]/80 shadow-[0_0_28px_rgba(229,72,77,0.28)]"
                          : "border-white/[0.1] opacity-90 hover:opacity-100"
                      }`}
                    >
                      {pUrl ? (
                        <img
                          src={pUrl}
                          alt={pgLabel}
                          className="w-full h-full object-contain block select-none"
                        />
                      ) : (
                        <div className="w-full h-full flex items-center justify-center text-xs text-[#8C93A3]">
                          {pgLabel} (Uncomposited)
                        </div>
                      )}
                      {isLeftLeaf && (
                        <span
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-y-0 right-0 w-5 bg-gradient-to-l from-black/45 to-transparent"
                        />
                      )}
                      {isRightLeaf && (
                        <span
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-y-0 left-0 w-5 bg-gradient-to-r from-black/45 to-transparent"
                        />
                      )}
                      <span className="pointer-events-none absolute bottom-1.5 left-1/2 -translate-x-1/2 px-2 py-0.5 rounded-full bg-black/75 border border-white/15 text-[10px] font-mono text-white/90 whitespace-nowrap">
                        {pgLabel}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Floating Minimal Top Overlay */}
      <header
        data-watch-chrome="true"
        onPointerEnter={() => setHudInteracting(true)}
        onPointerLeave={() => setHudInteracting(false)}
        onFocusCapture={() => setHudInteracting(true)}
        onBlurCapture={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setHudInteracting(false);
          }
        }}
        className={`absolute top-0 inset-x-0 z-20 pt-[max(0.75rem,env(safe-area-inset-top))] px-3 sm:px-5 pb-8 bg-gradient-to-b from-black/80 via-black/35 to-transparent flex items-start justify-between gap-3 transition-opacity duration-200 ${
          isChromeVisible ? "opacity-100" : "opacity-0 pointer-events-none"
        }`}
      >
        <div className="flex items-center gap-2 min-w-0 flex-1 pt-1">
          <h1
            id="comic-player-title"
            className="text-sm font-semibold text-white truncate drop-shadow"
          >
            {project.title}
          </h1>
          <span
            data-testid="player-topbar-page-badge"
            className="text-[11px] font-mono text-white/70 shrink-0 drop-shadow"
          >
            {viewMode === "spread" && activeSpread.length > 0
              ? formatSpreadLabel(activeSpread, true)
              : `P${activePageNum}`}
          </span>
          {(scriptReadingDir ?? project.reading_direction) === "rtl" && (
            <span
              data-testid="player-rtl-badge"
              className="px-1.5 py-0.5 rounded bg-black/55 backdrop-blur-sm border border-white/20 text-[10px] font-mono font-semibold text-white/90 shrink-0"
              title="Right-to-Left manga reading order"
            >
              RTL
            </span>
          )}
          {beatDisplay?.ambientLabel && (
            <span
              data-testid="player-ambient-badge"
              className="hidden sm:inline-flex px-2 py-0.5 rounded-full bg-black/55 backdrop-blur-sm border border-[#00CEC9]/35 text-[10px] text-[#00CEC9] shrink-0"
            >
              {beatDisplay.ambientLabel}
            </span>
          )}
          {synthBusyId && (
            <span className="text-[11px] text-[#00CEC9] animate-pulse shrink-0 drop-shadow">
              Synthesizing voice...
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            data-testid="player-topbar-view-toggle"
            aria-pressed={viewMode === "spread"}
            aria-label={viewMode === "spread" ? "Switch to Cinema Watch Mode" : "Switch to 2-Page Spread Reader"}
            title="Toggle Cinema / 2-Page Spread (V)"
            onClick={() => {
              setViewMode((vm) => (vm === "cinema" ? "spread" : "cinema"));
              wakeHud();
            }}
            className="min-h-[40px] px-2.5 flex items-center justify-center gap-1.5 rounded-full bg-black/60 hover:bg-black/80 backdrop-blur-md border border-white/[0.14] text-xs font-medium text-white/90 hover:text-white aria-pressed:border-[#00CEC9]/70 aria-pressed:text-[#00CEC9] cursor-pointer transition-colors"
          >
            {viewMode === "spread" ? (
              <>
                <Maximize2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Cinema</span>
              </>
            ) : (
              <>
                <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Spread</span>
              </>
            )}
          </button>

          <button
            type="button"
            data-testid="player-settings-toggle"
            aria-expanded={settingsOpen}
            aria-controls={settingsPanelId}
            aria-label="Player settings"
            title="Player settings (S)"
            onClick={() => {
              setSettingsOpen((o) => !o);
              wakeHud();
            }}
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full bg-black/60 hover:bg-black/80 backdrop-blur-md border border-white/[0.14] text-white/90 hover:text-white aria-expanded:border-[#00CEC9]/70 aria-expanded:text-[#00CEC9] cursor-pointer transition-colors"
          >
            <SlidersHorizontal className="w-4 h-4" />
          </button>

          <button
            type="button"
            data-testid="player-fullscreen-toggle"
            aria-pressed={isFullscreen}
            aria-label={isFullscreen ? "Exit fullscreen" : "Enter fullscreen"}
            title={isFullscreen ? "Exit fullscreen (F)" : "Fullscreen (F)"}
            onClick={() => {
              toggleFullscreen();
              wakeHud();
            }}
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full bg-black/60 hover:bg-black/80 backdrop-blur-md border border-white/[0.14] text-white/90 hover:text-white aria-pressed:border-[#00CEC9]/70 aria-pressed:text-[#00CEC9] cursor-pointer transition-colors"
          >
            {isFullscreen ? <Minimize className="w-4 h-4" /> : <Maximize className="w-4 h-4" />}
          </button>

          <button
            type="button"
            data-testid="player-close-btn"
            aria-label="Close Watch Mode"
            title="Close (Esc)"
            onClick={handleClose}
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-full bg-black/60 hover:bg-black/80 backdrop-blur-md border border-white/[0.14] text-white/90 hover:text-white cursor-pointer transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* On-Demand Floating Settings Drawer */}
      <section
        id={settingsPanelId}
        data-testid="player-settings-panel"
        data-watch-chrome="true"
        aria-label="Player settings"
        hidden={!settingsOpen}
        onPointerEnter={() => setHudInteracting(true)}
        onPointerLeave={() => setHudInteracting(false)}
        onFocusCapture={() => setHudInteracting(true)}
        onBlurCapture={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setHudInteracting(false);
          }
        }}
        className="absolute top-[max(3.75rem,calc(env(safe-area-inset-top)+3rem))] right-3 sm:right-5 z-30 w-[min(22rem,calc(100vw-1.5rem))] max-h-[calc(100dvh-6.5rem)] overflow-y-auto rounded-2xl bg-[#12141A]/95 backdrop-blur-xl border border-white/[0.12] shadow-2xl p-3.5 space-y-3"
      >
        {/* View */}
        <div className="space-y-1.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
            View
          </p>
          <div
            role="group"
            aria-label="Reader View Mode"
            className="grid grid-cols-2 bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08] gap-0.5"
          >
            <button
              type="button"
              data-testid="player-mode-cinema"
              aria-pressed={viewMode === "cinema"}
              onClick={() => setViewMode("cinema")}
              className="min-h-[36px] px-2.5 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer aria-pressed:bg-[#181B22] aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <Maximize2 className="w-3 h-3" />
              <span>Cinema</span>
            </button>
            <button
              type="button"
              data-testid="player-mode-spread"
              aria-pressed={viewMode === "spread"}
              onClick={() => setViewMode("spread")}
              className="min-h-[36px] px-2.5 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer aria-pressed:bg-[#181B22] aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <BookOpen className="w-3 h-3" />
              <span>Flipbook Spread</span>
            </button>
          </div>
          {viewMode === "cinema" && (
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                data-testid="player-zoom-toggle"
                aria-pressed={zoomFocus}
                onClick={() => setZoomFocus((z) => !z)}
                className="min-h-[36px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] aria-pressed:border-[#00CEC9]/60 cursor-pointer flex items-center justify-center gap-1"
              >
                {zoomFocus ? (
                  <Minimize2 className="w-3 h-3 text-[#00CEC9]" />
                ) : (
                  <Maximize2 className="w-3 h-3" />
                )}
                <span>{zoomFocus ? "Panel Focus" : "Full Page"}</span>
              </button>
              <button
                type="button"
                data-testid="player-guides-toggle"
                aria-pressed={showGuides}
                onClick={() => setShowGuides((g) => !g)}
                className="min-h-[36px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#8C93A3] aria-pressed:border-[#00CEC9]/60 aria-pressed:text-[#00CEC9] cursor-pointer flex items-center justify-center"
              >
                Panel Guides {showGuides ? "ON" : "OFF"}
              </button>
            </div>
          )}
        </div>

        {/* Voices */}
        <div className="space-y-1.5 pt-2 border-t border-white/[0.08]">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
            Voices
          </p>
          <div
            role="group"
            aria-label="Voice Mode"
            className="grid grid-cols-2 bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08] gap-0.5"
          >
            <button
              type="button"
              data-testid="player-voice-cast"
              aria-pressed={voiceMode === "cast"}
              onClick={() => {
                stopAllAudio();
                setVoiceMode("cast");
              }}
              className="min-h-[36px] px-2.5 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer aria-pressed:bg-[#E5484D]/25 aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <Users className="w-3 h-3" />
              <span>Cast Voices</span>
            </button>
            <button
              type="button"
              data-testid="player-voice-single"
              aria-pressed={voiceMode === "single"}
              onClick={() => {
                stopAllAudio();
                setVoiceMode("single");
              }}
              className="min-h-[36px] px-2.5 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer aria-pressed:bg-[#E5484D]/25 aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <Mic className="w-3 h-3" />
              <span>Single Narrator</span>
            </button>
          </div>

          {voiceMode === "single" && (
            <div className="p-2 rounded-lg bg-[#0E1015] border border-white/[0.06] space-y-2 text-[11px]">
              <span className="text-[#8C93A3] font-medium block">Narrator Style</span>
              <div className="flex flex-wrap gap-1">
                {NARRATOR_VOICE_PRESETS.map((p) => (
                  <button
                    key={p.label}
                    type="button"
                    onClick={() => {
                      setSingleInstruct(p.instruct);
                    }}
                    className={`px-2 py-1 rounded border cursor-pointer ${
                      singleInstruct === p.instruct
                        ? "bg-[#E5484D]/20 border-[#E5484D]/60 text-[#E6E8EC]"
                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <input
                type="text"
                aria-label="Single Narrator Voice Instruction"
                value={singleInstruct}
                onChange={(e) => setSingleInstruct(e.target.value)}
                className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
              />
              <button
                type="button"
                onClick={() => void loadScript(true)}
                className="w-full py-1.5 rounded bg-[#00CEC9]/15 border border-[#00CEC9]/50 text-[#00CEC9] font-medium cursor-pointer"
              >
                Apply Voice
              </button>
            </div>
          )}

          <div className="space-y-1">
            <label
              htmlFor="player-tts-engine-select"
              className="text-[10px] text-[#8C93A3] block"
            >
              Voice Engine
            </label>
            <select
              id="player-tts-engine-select"
              data-testid="player-tts-engine-select"
              value={selectedTtsEngineId}
              onChange={(e) => {
                stopAllAudio();
                setSelectedTtsEngineId(e.target.value);
              }}
              className="w-full min-h-[34px] px-2 rounded-lg bg-[#0B0C0F] border border-white/[0.1] text-[11px] text-[#E6E8EC] focus:outline-none focus:border-[#00CEC9]"
            >
              <option value="">Auto (Best Available)</option>
              {ttsEngines.map((eng) => (
                <option key={eng.id} value={eng.id}>
                  {eng.name} ({eng.adapter})
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            data-testid="player-autocast-btn"
            disabled={autoCastBusy}
            title="Design distinct, natural character voices with your active writer LLM"
            onClick={async () => {
              setAutoCastBusy(true);
              setStatusMessage("Auto-casting character voices...");
              try {
                const res = await autoCastVoices(project.slug, false);
                onProjectUpdated?.(res.project);
                await loadScript(true);
                setStatusMessage("Cast voice profiles updated!");
              } catch (err) {
                setStatusMessage(err instanceof Error ? err.message : "Auto-cast failed");
              } finally {
                setAutoCastBusy(false);
              }
            }}
            className="w-full min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <Sparkles className="w-3 h-3 text-[#00CEC9]" />
            <span>{autoCastBusy ? "Casting..." : "Auto-Cast Voices"}</span>
          </button>

          {/* Per-Line Clip Library */}
          <div className="p-2 rounded-lg bg-[#0E1015] border border-white/[0.06] space-y-1.5 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[#8C93A3]">Saved line clips</span>
              <span
                data-testid="player-clips-status"
                className={`font-mono ${
                  spokenBeats.length > 0 && missingClips.length === 0
                    ? "text-emerald-400"
                    : "text-[#E6E8EC]"
                }`}
              >
                {readyClipCount}/{spokenBeats.length} line clips ready
              </span>
            </div>
            {activeTtsModel && (
              <p
                data-testid="player-tts-model-label"
                className="text-[10px] font-mono text-[#8C93A3] truncate"
                title={activeTtsModel}
              >
                {activeTtsModel}
              </p>
            )}
            <button
              type="button"
              data-testid="player-generate-missing-clips"
              disabled={missingClips.length === 0 || Boolean(batchSynthProgress)}
              onClick={() => void generateMissingClips()}
              className="w-full min-h-[34px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-[#00CEC9] font-medium cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              {batchSynthProgress
                ? `Generating ${batchSynthProgress.done}/${batchSynthProgress.total}...`
                : missingClips.length > 0
                  ? `Generate missing clips (${missingClips.length})`
                  : "All line clips ready"}
            </button>
            <button
              type="button"
              data-testid="player-regenerate-clip"
              disabled={
                !activeBeat ||
                activeBeat.kind === "silent_panel" ||
                Boolean(regenBusyBeatId)
              }
              onClick={() => void regenerateActiveClip()}
              className="w-full min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <RefreshCw className={`w-3 h-3 ${regenBusyBeatId ? "animate-spin" : ""}`} />
              <span>{regenBusyBeatId ? "Regenerating clip..." : "Regenerate current line clip"}</span>
            </button>
            <button
              type="button"
              data-testid="player-browser-fallback-toggle"
              aria-pressed={allowBrowserSpeechFallback}
              onClick={() => setAllowBrowserSpeechFallback((v) => !v)}
              className="w-full min-h-[32px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-amber-400/50 aria-pressed:text-amber-200 cursor-pointer flex items-center justify-between"
            >
              <span>Browser Voice Fallback</span>
              <span className="font-mono text-[10px]">
                {allowBrowserSpeechFallback ? "ON" : "OFF"}
              </span>
            </button>
          </div>
        </div>

        {/* Playback */}
        <div className="space-y-1.5 pt-2 border-t border-white/[0.08]">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
            Playback
          </p>
          <div className="grid grid-cols-3 gap-1.5 text-[11px]">
            <button
              type="button"
              data-testid="player-autoadvance-toggle"
              aria-pressed={autoAdvance}
              onClick={() => setAutoAdvance((v) => !v)}
              className="min-h-[36px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-[#00CEC9]/60 aria-pressed:text-[#00CEC9] cursor-pointer"
            >
              Auto {autoAdvance ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              data-testid="player-sfx-toggle"
              aria-pressed={includeSfx}
              onClick={() => {
                stopBeatAudio();
                setIncludeSfx((v) => !v);
              }}
              className="min-h-[36px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-white/[0.25] aria-pressed:text-[#E6E8EC] cursor-pointer"
            >
              SFX {includeSfx ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              data-testid="player-ambient-toggle"
              aria-pressed={ambientEnabled}
              onClick={() => setAmbientEnabled((v) => !v)}
              className="min-h-[36px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-emerald-400/50 aria-pressed:text-emerald-200 cursor-pointer"
            >
              Ambient {ambientEnabled ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              data-testid="player-music-toggle"
              aria-pressed={musicEnabled}
              onClick={() => setMusicEnabled((v) => !v)}
              className="min-h-[36px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-fuchsia-400/50 aria-pressed:text-fuchsia-200 cursor-pointer flex items-center justify-center gap-1"
            >
              <Music className="w-3 h-3" aria-hidden="true" />
              <span>Score {musicEnabled ? "ON" : "OFF"}</span>
            </button>
          </div>
          <label className="flex items-center justify-between gap-2 text-[11px] text-[#8C93A3]">
            <span>Speed</span>
            <select
              aria-label="Playback speed"
              value={String(speed)}
              onChange={(e) => setSpeed(Number(e.target.value) || 1.0)}
              className="h-9 px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
            >
              <option value="0.85">0.85×</option>
              <option value="1">1.0×</option>
              <option value="1.15">1.15×</option>
              <option value="1.25">1.25×</option>
            </select>
          </label>
          <div data-testid="player-channel-mixer" className="space-y-1.5 pt-1.5 border-t border-white/[0.06]">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[#8C93A3]">
              Channel Mixer
            </p>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
              <span className="w-14 shrink-0">Voice</span>
              <input
                type="range"
                data-testid="mixer-voice-gain"
                aria-label="Voice channel volume"
                aria-valuetext={`${Math.round(voiceGain * 100)}%`}
                min={0}
                max={1.5}
                step={0.05}
                value={voiceGain}
                onChange={(e) => setVoiceGain(Number(e.target.value))}
                className="flex-1 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
              />
              <span className="font-mono text-[10px] w-9 text-right text-[#E6E8EC]">
                {Math.round(voiceGain * 100)}%
              </span>
            </label>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
              <span className="w-14 shrink-0">SFX</span>
              <input
                type="range"
                data-testid="mixer-sfx-gain"
                aria-label="SFX channel volume"
                aria-valuetext={`${Math.round(sfxGain * 100)}%`}
                min={0}
                max={1.5}
                step={0.05}
                value={sfxGain}
                onChange={(e) => setSfxGain(Number(e.target.value))}
                className="flex-1 accent-amber-400 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400"
              />
              <span className="font-mono text-[10px] w-9 text-right text-[#E6E8EC]">
                {Math.round(sfxGain * 100)}%
              </span>
            </label>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
              <span className="w-14 shrink-0">Ambient</span>
              <input
                type="range"
                data-testid="mixer-ambient-gain"
                aria-label="Ambient channel volume"
                aria-valuetext={`${Math.round(ambientGain * 100)}%`}
                min={0}
                max={0.6}
                step={0.02}
                value={ambientGain}
                onChange={(e) => setAmbientGain(Number(e.target.value))}
                className="flex-1 accent-emerald-400 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-400"
              />
              <span className="font-mono text-[10px] w-9 text-right text-[#E6E8EC]">
                {Math.round(ambientGain * 100)}%
              </span>
            </label>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
              <span className="w-14 shrink-0">Score</span>
              <input
                type="range"
                data-testid="mixer-music-gain"
                aria-label="Music score channel volume"
                aria-valuetext={`${Math.round(musicGain * 100)}%`}
                min={0}
                max={1.0}
                step={0.02}
                value={musicGain}
                onChange={(e) => setMusicGain(Number(e.target.value))}
                className="flex-1 accent-fuchsia-400 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-fuchsia-400"
              />
              <span className="font-mono text-[10px] w-9 text-right text-[#E6E8EC]">
                {Math.round(musicGain * 100)}%
              </span>
            </label>
            <div className="flex flex-col gap-1">
              <button
                type="button"
                data-testid="compose-lyria-score-btn"
                disabled={composingLyria}
                onClick={async () => {
                  setComposingLyria(true);
                  setLyriaError(null);
                  setLyriaStatus("Composing Lyria score...");
                  try {
                    const res = await generateLyriaScore(project.slug, {
                      dynamic_page_scores: true,
                    });
                    setLyriaStatus(
                      res.generated_count > 0
                        ? `Lyria composed ${res.generated_count} track${res.generated_count === 1 ? "" : "s"}`
                        : `Using ${res.skipped_cached_count} cached Lyria track${res.skipped_cached_count === 1 ? "" : "s"}`
                    );
                    await loadScript(true);
                  } catch (err) {
                    setLyriaStatus(null);
                    setLyriaError(err instanceof Error ? err.message : "Lyria score generation failed");
                  } finally {
                    setComposingLyria(false);
                  }
                }}
                className="w-full h-8 px-2.5 rounded-lg bg-fuchsia-500/15 hover:bg-fuchsia-500/25 border border-fuchsia-400/30 text-[10px] font-medium text-fuchsia-200 flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-wait transition-colors"
                title="Compose instrumental Google Lyria film-score loops per interior page (uses GEMINI_API_KEY)"
              >
                <Sparkles className="w-3 h-3" />
                {composingLyria ? "Composing Lyria Score..." : "Compose Lyria Film Score"}
              </button>
              {lyriaStatus && (
                <div data-testid="lyria-score-status" className="text-[10px] text-emerald-300 leading-tight">
                  {lyriaStatus}
                </div>
              )}
              {lyriaError && (
                <div data-testid="lyria-score-error" className="text-[10px] text-rose-300 leading-tight">
                  {lyriaError}
                </div>
              )}
            </div>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
              <span className="shrink-0">Theme</span>
              <select
                data-testid="mixer-music-theme-select"
                aria-label="Musical score theme"
                value={musicTheme}
                onChange={(e) => setMusicTheme(e.target.value)}
                className="flex-1 min-w-0 h-8 px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[10px] text-[#E6E8EC] cursor-pointer"
              >
                {MUSIC_THEME_OPTIONS.map((opt) => (
                  <option key={opt.id || "auto"} value={opt.id}>
                    {opt.id === "" && defaultMusicTheme
                      ? `Auto (${humanizeAmbientMood(defaultMusicTheme)})`
                      : opt.label}
                  </option>
                ))}
              </select>
            </label>
            <label
              className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]"
              title="Scene-aware room acoustics early-reflection amount applied during mastered WAV export"
            >
              <span className="w-16 shrink-0">Reverb <span className="text-[9px] text-[#8C93A3]">WAV</span></span>
              <input
                type="range"
                data-testid="mixer-reverb-amount"
                aria-label="Room acoustics reverb amount for WAV export"
                aria-valuetext={`${Math.round(reverbAmount * 100)}%`}
                min={0}
                max={0.6}
                step={0.02}
                value={reverbAmount}
                onChange={(e) => setReverbAmount(Number(e.target.value))}
                className="flex-1 accent-purple-400 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-purple-400"
              />
              <span className="font-mono text-[10px] w-9 text-right text-[#E6E8EC]">
                {Math.round(reverbAmount * 100)}%
              </span>
            </label>
            <label
              className="flex items-center justify-between gap-2 pt-0.5 text-[11px] text-[#A6ADBC] cursor-pointer"
              title="Pan character dialogue and SFX horizontally across L/R channels to match panel & balloon placement (live + WAV export)"
            >
              <span>Spatial Stereo</span>
              <input
                type="checkbox"
                data-testid="mixer-spatial-stereo"
                checked={spatialStereo}
                onChange={(e) => setSpatialStereo(e.target.checked)}
                {...({ switch: "" } as Record<string, unknown>)}
                className="h-4 w-7 rounded-full accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
              />
            </label>
            {typeof activeBeat?.pan === "number" && spatialStereo && (
              <div
                data-testid="mixer-pan-indicator"
                className="flex items-center justify-between gap-2 text-[10px] font-mono text-[#8C93A3]"
              >
                <span>L</span>
                <div className="relative flex-1 h-1.5 rounded-full bg-white/[0.08]">
                  <span
                    className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full bg-[#00CEC9]"
                    style={{ left: `${Math.round(((activeBeat.pan + 1) / 2) * 100)}%` }}
                  />
                </div>
                <span>R</span>
              </div>
            )}
          </div>
        </div>

        {/* Export & Share */}
        <div className="space-y-2 pt-2 border-t border-white/[0.08]">
          <button
            type="button"
            data-testid="export-audio-drama-btn"
            disabled={exportingMix}
            onClick={async () => {
              setExportingMix(true);
              setExportMixError(null);
              try {
                const res = await exportAudioDrama(project.slug, {
                  voice_mode: voiceMode,
                  include_sfx: includeSfx,
                  include_ambient: ambientEnabled,
                  include_music: musicEnabled,
                  voice_gain: voiceGain,
                  sfx_gain: sfxGain,
                  ambient_gain: ambientGain,
                  music_gain: musicGain,
                  music_theme: musicTheme || null,
                  stereo: spatialStereo,
                  reverb_amount: reverbAmount,
                  engine_id: selectedTtsEngineId || null,
                });
                const bust = Date.now();
                const rawDl = res.audio_url || projectFileUrl(project.slug, res.audio_path, bust);
                const dlUrl = rawDl.includes("?") ? `${rawDl}&t=${bust}` : `${rawDl}?t=${bust}`;
                setExportMixUrl(dlUrl);
                const chLabel = (res.channels ?? (spatialStereo ? 2 : 1)) === 2 ? "STEREO" : "MONO";
                setExportMixMeta(
                  `${chLabel} · ${res.duration_sec.toFixed(1)}s · ${res.spoken_count}v/${res.sfx_count}sfx`
                );
                if (res.mix_analysis) {
                  setExportMixAnalysis(res.mix_analysis);
                }
              } catch (err) {
                setExportMixError(err instanceof Error ? err.message : "Audio Drama export failed");
              } finally {
                setExportingMix(false);
              }
            }}
            className="w-full min-h-[36px] px-2.5 rounded-lg bg-[#E5484D]/20 hover:bg-[#E5484D]/30 border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <FileDown className="w-3.5 h-3.5 text-[#E5484D]" />
            <span>{exportingMix ? "Mastering WAV..." : "Export Audio Drama (.wav)"}</span>
          </button>
          {exportMixUrl && (
            <a
              data-testid="export-audio-drama-link"
              href={exportMixUrl}
              download={`${project.slug}_audio_drama.wav`}
              className="w-full min-h-[32px] px-2.5 rounded-lg bg-emerald-500/15 border border-emerald-400/40 text-[10px] text-emerald-200 flex items-center justify-between gap-2"
            >
              <span className="truncate font-medium">Download mastered WAV</span>
              <span className="font-mono shrink-0">{exportMixMeta}</span>
            </a>
          )}
          {exportMixError && (
            <p className="text-[10px] text-[#E5484D]">{exportMixError}</p>
          )}
          {exportMixAnalysis && (() => {
            const grade = String(exportMixAnalysis.quality_grade || "pass").toUpperCase();
            const lufs =
              exportMixAnalysis.ebur128_integrated_lufs ?? exportMixAnalysis.integrated_lufs;
            const dbtp =
              exportMixAnalysis.ebur128_true_peak_dbtp ?? exportMixAnalysis.true_peak_dbfs;
            const ratioDb = exportMixAnalysis.music_to_dialogue_db;
            const gradeClass =
              grade === "FAIL"
                ? "bg-[#E5484D]/20 border-[#E5484D]/50 text-[#E5484D]"
                : grade === "WARN"
                ? "bg-amber-500/20 border-amber-400/50 text-amber-200"
                : "bg-emerald-500/20 border-emerald-400/50 text-emerald-300";
            return (
              <div
                data-testid="audio-mix-telemetry"
                className="p-2 rounded-lg bg-[#12141A] border border-white/[0.08] space-y-1 text-[10px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold uppercase tracking-wider text-[#8C93A3]">
                    Mix Telemetry
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded border font-mono font-bold ${gradeClass}`}
                  >
                    {grade}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1 font-mono text-[10px]">
                  <div className="px-1.5 py-1 rounded bg-[#0B0C0F] border border-white/[0.06]">
                    <div className="text-[9px] text-[#8C93A3]">LUFS</div>
                    <div className="text-[#E6E8EC]">
                      {typeof lufs === "number" ? lufs.toFixed(1) : "—"}
                    </div>
                  </div>
                  <div className="px-1.5 py-1 rounded bg-[#0B0C0F] border border-white/[0.06]">
                    <div className="text-[9px] text-[#8C93A3]">dBTP</div>
                    <div className="text-[#E6E8EC]">
                      {typeof dbtp === "number" ? dbtp.toFixed(1) : "—"}
                    </div>
                  </div>
                  <div className="px-1.5 py-1 rounded bg-[#0B0C0F] border border-white/[0.06]">
                    <div className="text-[9px] text-[#8C93A3]">Score/Voice dB</div>
                    <div className="text-[#E6E8EC]">
                      {typeof ratioDb === "number" ? `${ratioDb.toFixed(1)} dB` : "—"}
                    </div>
                  </div>
                </div>
                {exportMixAnalysis.diagnostics?.length > 0 && (
                  <div className="text-[9.5px] text-amber-200/90 leading-snug">
                    {exportMixAnalysis.diagnostics[0]}
                  </div>
                )}
              </div>
            );
          })()}
          <div className="space-y-1.5 pt-2 border-t border-white/[0.06]" data-testid="motion-comic-export-section">
            <div className="flex items-center justify-between gap-2 text-[10px] text-[#A6ADBC]">
              <span className="font-semibold uppercase tracking-wider text-[#8C93A3]">
                Motion Comic MP4
              </span>
              <div className="inline-flex rounded-md bg-[#181B22] border border-white/[0.08] p-0.5">
                {(["landscape", "portrait", "square"] as MotionAspectRatio[]).map((ar) => (
                  <button
                    key={ar}
                    type="button"
                    data-testid={`video-aspect-${ar}`}
                    aria-pressed={videoAspect === ar}
                    onClick={() => setVideoAspect(ar)}
                    className={`px-1.5 py-0.5 rounded text-[10px] font-mono cursor-pointer transition-colors ${
                      videoAspect === ar
                        ? "bg-[#00CEC9]/25 text-[#00CEC9] font-semibold"
                        : "text-[#8C93A3] hover:text-[#E6E8EC]"
                    }`}
                  >
                    {ar === "landscape" ? "16:9" : ar === "portrait" ? "9:16" : "1:1"}
                  </button>
                ))}
              </div>
            </div>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC] cursor-pointer">
              <span>Burn cinema subtitles</span>
              <input
                type="checkbox"
                data-testid="video-burn-subtitles"
                checked={videoSubtitles}
                onChange={(e) => setVideoSubtitles(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#00CEC9] cursor-pointer"
              />
            </label>
            <label className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC] cursor-pointer">
              <span>Animated title-card intro</span>
              <input
                type="checkbox"
                data-testid="video-title-card"
                checked={videoTitleCard}
                onChange={(e) => setVideoTitleCard(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#00CEC9] cursor-pointer"
              />
            </label>
            {project.pages.length > 1 && (
              <div className="flex items-center justify-between gap-2 text-[11px] text-[#A6ADBC]">
                <span>Export Scope</span>
                <div className="flex items-center gap-1 bg-[#12141A] p-0.5 rounded-lg border border-white/[0.08]">
                  {(
                    [
                      { id: "all", label: `All (${project.pages.length}p)` },
                      { id: "current", label: `Page ${activePageNum}` },
                    ] as const
                  ).map((sc) => (
                    <button
                      key={sc.id}
                      type="button"
                      data-testid={`video-scope-${sc.id}`}
                      aria-pressed={videoPageScope === sc.id}
                      onClick={() => setVideoPageScope(sc.id)}
                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono cursor-pointer transition-colors ${
                        videoPageScope === sc.id
                          ? "bg-[#00CEC9]/25 text-[#00CEC9] font-semibold"
                          : "text-[#8C93A3] hover:text-[#E6E8EC]"
                      }`}
                    >
                      {sc.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="export-motion-comic-btn"
                disabled={exportingVideo}
                onClick={async () => {
                  setExportingVideo(true);
                  setExportVideoError(null);
                  setExportVideoProgressPct(0);
                  setExportVideoStageText("Starting Motion Comic render...");
                  const applyResult = (res: ExportMotionComicResponse) => {
                    const bust = Date.now();
                    const rawVideo = res.video_url || projectFileUrl(project.slug, res.video_path, bust);
                    const vUrl = rawVideo.includes("?") ? `${rawVideo}&t=${bust}` : `${rawVideo}?t=${bust}`;
                    const rawPoster = res.poster_url ?? null;
                    const pUrl = rawPoster
                      ? rawPoster.includes("?")
                        ? `${rawPoster}&t=${bust}`
                        : `${rawPoster}?t=${bust}`
                      : null;
                    const rawSrt = res.srt_url ?? (res.srt_path ? projectFileUrl(project.slug, res.srt_path, bust) : null);
                    const rawVtt = res.vtt_url ?? (res.vtt_path ? projectFileUrl(project.slug, res.vtt_path, bust) : null);
                    setExportVideoUrl(vUrl);
                    setExportVideoPoster(pUrl);
                    setExportVideoSrtUrl(
                      rawSrt ? (rawSrt.includes("?") ? `${rawSrt}&t=${bust}` : `${rawSrt}?t=${bust}`) : null
                    );
                    setExportVideoVttUrl(
                      rawVtt ? (rawVtt.includes("?") ? `${rawVtt}&t=${bust}` : `${rawVtt}?t=${bust}`) : null
                    );
                    setExportVideoCueCount(Number(res.subtitle_cue_count ?? 0));
                    const selPages = Array.isArray(res.page_numbers) ? res.page_numbers : null;
                    setExportVideoPageSuffix(
                      selPages && selPages.length > 0 ? `_p${selPages.slice(0, 6).join("-")}` : ""
                    );
                    const effAr =
                      res.aspect_ratio === "portrait" || res.aspect_ratio === "square"
                        ? res.aspect_ratio
                        : "landscape";
                    setExportVideoAspect(effAr);
                    setExportVideoDims({ w: res.width || 1280, h: res.height || 720 });
                    const mb = (res.size_bytes / (1024 * 1024)).toFixed(1);
                    setExportVideoMeta(
                      `${res.width}x${res.height} · ${res.duration_sec.toFixed(1)}s · ${mb}MB`
                    );
                    if (res.mix_analysis) {
                      setExportMixAnalysis(res.mix_analysis);
                    }
                  };
                  const myVideoSeq = ++videoPollSeqRef.current;
                  try {
                    const initial = await exportMotionComicVideo(project.slug, {
                      aspect_ratio: videoAspect,
                      burn_subtitles: videoSubtitles,
                      include_title_card: videoTitleCard,
                      voice_mode: voiceMode,
                      include_sfx: includeSfx,
                      include_ambient: ambientEnabled,
                      include_music: musicEnabled,
                      voice_gain: voiceGain,
                      sfx_gain: sfxGain,
                      ambient_gain: ambientGain,
                      music_gain: musicGain,
                      music_theme: musicTheme || null,
                      stereo: spatialStereo,
                      reverb_amount: reverbAmount,
                      page_numbers:
                        videoPageScope === "current" && project.pages.length > 1
                          ? [activePageNum]
                          : null,
                      engine_id: selectedTtsEngineId || null,
                      async_mode: true,
                    });
                    if (videoPollSeqRef.current !== myVideoSeq) return;
                    if (initial.video_path || initial.video_url) {
                      applyResult(initial as ExportMotionComicResponse);
                    } else if (initial.job_id) {
                      const jid = initial.job_id;
                      setExportVideoJobId(jid);
                      while (videoPollSeqRef.current === myVideoSeq) {
                        const st = await fetchJobStatus<ExportMotionComicResponse>(jid);
                        if (videoPollSeqRef.current !== myVideoSeq) break;
                        if (typeof st.progress_pct === "number") {
                          setExportVideoProgressPct(st.progress_pct);
                        }
                        setExportVideoStageText(st.detail || st.stage || "Encoding MP4...");
                        if (st.status === "completed") {
                          if (st.result) {
                            setExportVideoProgressPct(100);
                            applyResult(st.result);
                          } else {
                            setExportVideoError("Motion Comic export completed without video metadata.");
                          }
                          break;
                        }
                        if (st.status === "cancelled") {
                          setExportVideoError("Motion Comic export cancelled.");
                          break;
                        }
                        if (st.status === "approval_needed" || st.approval_needed) {
                          setExportVideoError(st.error || "Engine approval required for export.");
                          break;
                        }
                        if (st.status === "failed" || st.status !== "running") {
                          throw new Error(st.error || "Motion Comic MP4 export failed");
                        }
                        await new Promise((r) => window.setTimeout(r, 450));
                      }
                    }
                  } catch (err) {
                    if (videoPollSeqRef.current === myVideoSeq) {
                      setExportVideoError(
                        err instanceof Error ? err.message : "Motion Comic MP4 export failed"
                      );
                    }
                  } finally {
                    if (videoPollSeqRef.current === myVideoSeq) {
                      setExportingVideo(false);
                      setExportVideoJobId(null);
                    }
                  }
                }}
                className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#00CEC9]/20 hover:bg-[#00CEC9]/30 border border-[#00CEC9]/50 text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Film className="w-3.5 h-3.5 text-[#00CEC9]" />
                <span>{exportingVideo ? "Encoding MP4..." : "Export Motion Comic (.mp4)"}</span>
              </button>
              {exportingVideo && exportVideoJobId && (
                <button
                  type="button"
                  data-testid="cancel-motion-comic-btn"
                  onClick={() => void cancelBackgroundJob(exportVideoJobId)}
                  className="min-h-[36px] px-2.5 rounded-lg bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                >
                  Cancel
                </button>
              )}
            </div>
            {exportingVideo && (
              <div className="space-y-1" role="status" aria-live="polite" data-testid="motion-comic-progress">
                <progress
                  className="studio-progress w-full h-2"
                  aria-label="Motion Comic MP4 export progress"
                  max={100}
                  value={exportVideoProgressPct !== null && exportVideoProgressPct > 0 ? exportVideoProgressPct : undefined}
                />
                <div className="flex items-center justify-between text-[10px] text-[#A6ADBC]">
                  <span className="truncate">{exportVideoStageText || "Encoding..."}</span>
                  {exportVideoProgressPct !== null && (
                    <span className="font-mono shrink-0">{Math.round(exportVideoProgressPct)}%</span>
                  )}
                </div>
              </div>
            )}
            {exportVideoUrl && (
              <div className="space-y-1.5">
                <video
                  data-testid="export-motion-comic-preview"
                  controls
                  playsInline
                  preload="metadata"
                  width={exportVideoDims.w}
                  height={exportVideoDims.h}
                  poster={exportVideoPoster ?? undefined}
                  src={exportVideoUrl}
                  className="w-full max-h-44 rounded-lg bg-black border border-white/10"
                >
                  {exportVideoVttUrl && (
                    <track
                      kind="subtitles"
                      srcLang="en"
                      label="English Subtitles"
                      src={exportVideoVttUrl}
                    />
                  )}
                </video>
                <a
                  data-testid="export-motion-comic-link"
                  href={exportVideoUrl}
                  download={`${project.slug}_motion_comic_${exportVideoAspect}${exportVideoPageSuffix}.mp4`}
                  className="w-full min-h-[32px] px-2.5 rounded-lg bg-emerald-500/15 border border-emerald-400/40 text-[10px] text-emerald-200 flex items-center justify-between gap-2"
                >
                  <span className="truncate font-medium">Download Motion Comic MP4</span>
                  <span className="font-mono shrink-0">{exportVideoMeta}</span>
                </a>
                {(exportVideoSrtUrl || exportVideoVttUrl) && (
                  <div className="flex items-center gap-1.5" data-testid="export-subtitle-sidecars">
                    {exportVideoSrtUrl && (
                      <a
                        data-testid="export-motion-comic-srt-link"
                        href={exportVideoSrtUrl}
                        download={`${project.slug}_motion_comic_${exportVideoAspect}${exportVideoPageSuffix}.srt`}
                        className="flex-1 min-h-[28px] px-2 rounded bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.1] text-[10px] text-[#C5CBD8] flex items-center justify-center gap-1 font-mono"
                      >
                        <span>Subtitles (.srt)</span>
                        {exportVideoCueCount > 0 && <span>· {exportVideoCueCount}</span>}
                      </a>
                    )}
                    {exportVideoVttUrl && (
                      <a
                        data-testid="export-motion-comic-vtt-link"
                        href={exportVideoVttUrl}
                        download={`${project.slug}_motion_comic_${exportVideoAspect}${exportVideoPageSuffix}.vtt`}
                        className="flex-1 min-h-[28px] px-2 rounded bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.1] text-[10px] text-[#C5CBD8] flex items-center justify-center gap-1 font-mono"
                      >
                        <span>WebVTT (.vtt)</span>
                      </a>
                    )}
                  </div>
                )}
              </div>
            )}
            {exportVideoError && (
              <p className="text-[10px] text-[#E5484D]">{exportVideoError}</p>
            )}
          </div>
          {projects.length > 1 && (
            <div
              className="space-y-1.5 pt-2 border-t border-white/[0.06]"
              data-testid="episode-reel-section"
            >
              <div className="flex items-center justify-between gap-2 text-[10px]">
                <span className="font-semibold uppercase tracking-wider text-[#8C93A3]">
                  Multi-Chapter Episode Reel
                </span>
                <span className="font-mono text-[#00CEC9]">
                  {reelChapters.length}/12 selected
                </span>
              </div>
              <div className="max-h-36 overflow-y-auto space-y-1 pr-1" role="list" aria-label="Episode Reel chapter order">
                {(() => {
                  const bySlug = new Map(projects.map((p) => [p.slug, p]));
                  const orderedSelected = reelChapters
                    .map((s) => bySlug.get(s))
                    .filter((p): p is ProjectSummary => Boolean(p));
                  const unselected = projects.filter((p) => !reelChapters.includes(p.slug));
                  const orderedList = [...orderedSelected, ...unselected];
                  const moveChapter = (slugToMove: string, delta: -1 | 1) => {
                    setReelChapters((prev) => {
                      const idx = prev.indexOf(slugToMove);
                      if (idx < 0) return prev;
                      const nextIdx = idx + delta;
                      if (nextIdx < 0 || nextIdx >= prev.length) return prev;
                      const copy = [...prev];
                      const [moved] = copy.splice(idx, 1);
                      copy.splice(nextIdx, 0, moved);
                      return copy;
                    });
                  };
                  return orderedList.map((item) => {
                    const orderIdx = reelChapters.indexOf(item.slug);
                    const checked = orderIdx >= 0;
                    const atCap = !checked && reelChapters.length >= 12;
                    return (
                      <div
                        key={item.slug}
                        role="listitem"
                        data-testid={`reel-chapter-row-${item.slug}`}
                        className="flex items-center justify-between gap-1 rounded px-1 py-0.5 hover:bg-white/[0.03]"
                      >
                        <label
                          className={`flex items-center gap-1.5 min-w-0 flex-1 text-[10px] ${
                            atCap ? "text-[#6B7280] cursor-not-allowed" : "text-[#C5CBD8] cursor-pointer"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={atCap}
                            onChange={(e) => {
                              setReelChapters((prev) =>
                                e.target.checked
                                  ? Array.from(new Set([...prev, item.slug])).slice(0, 12)
                                  : prev.filter((s) => s !== item.slug)
                              );
                            }}
                            className="h-3.5 w-3.5 accent-[#00CEC9] cursor-pointer disabled:opacity-40 shrink-0"
                          />
                          {checked && (
                            <span className="px-1 py-0.2 rounded bg-fuchsia-500/20 border border-fuchsia-400/40 font-mono text-[9px] text-fuchsia-200 shrink-0">
                              #{orderIdx + 1}
                            </span>
                          )}
                          <span className="truncate">{item.title}</span>
                        </label>
                        {checked && reelChapters.length > 1 && (
                          <div className="flex items-center gap-0.5 shrink-0">
                            <button
                              type="button"
                              data-testid={`reel-move-up-${item.slug}`}
                              aria-label={`Move ${item.title} earlier in reel`}
                              disabled={orderIdx <= 0}
                              onClick={() => moveChapter(item.slug, -1)}
                              className="min-h-[24px] min-w-[24px] rounded bg-[#181B22] hover:bg-[#232834] border border-white/[0.08] text-[#C5CBD8] flex items-center justify-center cursor-pointer disabled:opacity-30"
                            >
                              <ArrowUp className="w-3 h-3" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              data-testid={`reel-move-down-${item.slug}`}
                              aria-label={`Move ${item.title} later in reel`}
                              disabled={orderIdx >= reelChapters.length - 1}
                              onClick={() => moveChapter(item.slug, 1)}
                              className="min-h-[24px] min-w-[24px] rounded bg-[#181B22] hover:bg-[#232834] border border-white/[0.08] text-[#C5CBD8] flex items-center justify-center cursor-pointer disabled:opacity-30"
                            >
                              <ArrowDown className="w-3 h-3" aria-hidden="true" />
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  });
                })()}
              </div>
              <div className="flex items-center justify-between gap-2 text-[10px] text-[#A6ADBC] pt-0.5">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="reel-bumpers-toggle"
                    checked={reelIncludeBumpers}
                    onChange={(e) => setReelIncludeBumpers(e.target.checked)}
                    className="h-3.5 w-3.5 accent-fuchsia-400 cursor-pointer"
                  />
                  <span>Chapter Bumpers</span>
                </label>
                <label className="flex items-center gap-1.5">
                  <span className="font-mono text-[9.5px]">
                    {reelIncludeBumpers ? `${reelBumperSec.toFixed(1)}s` : "Off"}
                  </span>
                  <input
                    type="range"
                    data-testid="reel-bumper-sec"
                    aria-label="Chapter bumper duration in seconds"
                    min={0.8}
                    max={5.0}
                    step={0.2}
                    disabled={!reelIncludeBumpers}
                    value={reelBumperSec}
                    onChange={(e) => setReelBumperSec(Number(e.target.value))}
                    className="w-20 accent-fuchsia-400 cursor-pointer disabled:opacity-35"
                  />
                </label>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  data-testid="export-episode-reel-btn"
                  disabled={exportingReel || reelChapters.length === 0}
                  onClick={async () => {
                    setExportingReel(true);
                    setExportReelError(null);
                    setExportReelProgressPct(0);
                    setExportReelStageText("Starting Episode Reel stitch...");
                    const myReelSeq = ++reelPollSeqRef.current;
                    try {
                      const initial = await exportEpisodeReel(project.slug, {
                        chapter_slugs: reelChapters,
                        aspect_ratio: videoAspect,
                        burn_subtitles: videoSubtitles,
                        include_chapter_bumpers: reelIncludeBumpers,
                        bumper_sec: reelBumperSec,
                        voice_mode: voiceMode,
                        include_sfx: includeSfx,
                        include_ambient: ambientEnabled,
                        include_music: musicEnabled,
                        voice_gain: voiceGain,
                        sfx_gain: sfxGain,
                        ambient_gain: ambientGain,
                        music_gain: musicGain,
                        music_theme: musicTheme || null,
                        stereo: spatialStereo,
                        reverb_amount: reverbAmount,
                        engine_id: selectedTtsEngineId || null,
                        async_mode: true,
                      });
                      if (reelPollSeqRef.current !== myReelSeq) return;
                      let finalRes: ExportEpisodeReelResponse | null = initial.video_url
                        ? (initial as ExportEpisodeReelResponse)
                        : null;
                      if (!finalRes && initial.job_id) {
                        const jid = initial.job_id;
                        setExportReelJobId(jid);
                        while (reelPollSeqRef.current === myReelSeq) {
                          const st = await fetchJobStatus<ExportEpisodeReelResponse>(jid);
                          if (reelPollSeqRef.current !== myReelSeq) break;
                          if (typeof st.progress_pct === "number") {
                            setExportReelProgressPct(st.progress_pct);
                          }
                          setExportReelStageText(st.detail || st.stage || "Stitching Episode Reel...");
                          if (st.status === "completed") {
                            setExportReelProgressPct(100);
                            finalRes = st.result ?? null;
                            if (!finalRes) {
                              setExportReelError("Episode Reel completed without video metadata.");
                            }
                            break;
                          }
                          if (st.status === "cancelled") {
                            setExportReelError("Episode Reel export cancelled.");
                            break;
                          }
                          if (st.status === "approval_needed" || st.approval_needed) {
                            setExportReelError(st.error || "Engine approval required for Episode Reel.");
                            break;
                          }
                          if (st.status === "failed" || st.status !== "running") {
                            throw new Error(st.error || "Episode Reel export failed");
                          }
                          await new Promise((r) => window.setTimeout(r, 500));
                        }
                      }
                      if (finalRes && reelPollSeqRef.current === myReelSeq) {
                        const bust = Date.now();
                        setExportReelUrl(appendCacheBust(finalRes.video_url, bust));
                        setExportReelSrtUrl(
                          finalRes.srt_url ? appendCacheBust(finalRes.srt_url, bust) : null
                        );
                        setExportReelVttUrl(
                          finalRes.vtt_url ? appendCacheBust(finalRes.vtt_url, bust) : null
                        );
                        setExportReelMeta(
                          `${finalRes.chapter_count}ch · ${finalRes.duration_sec.toFixed(1)}s · ${(finalRes.size_bytes / (1024 * 1024)).toFixed(1)}MB`
                        );
                        if (finalRes.mix_analysis) {
                          setExportMixAnalysis(finalRes.mix_analysis);
                        }
                      }
                    } catch (err) {
                      if (reelPollSeqRef.current === myReelSeq) {
                        setExportReelError(err instanceof Error ? err.message : "Episode Reel stitch failed");
                      }
                    } finally {
                      if (reelPollSeqRef.current === myReelSeq) {
                        setExportingReel(false);
                        setExportReelJobId(null);
                      }
                    }
                  }}
                  className="flex-1 min-h-[34px] px-2.5 rounded-lg bg-fuchsia-500/20 hover:bg-fuchsia-500/30 border border-fuchsia-400/45 text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <Layers className="w-3.5 h-3.5 text-fuchsia-300" aria-hidden="true" />
                  <span>{exportingReel ? "Stitching Episode Reel..." : "Stitch Episode Reel (.mp4)"}</span>
                </button>
                {exportingReel && exportReelJobId && (
                  <button
                    type="button"
                    data-testid="cancel-episode-reel-btn"
                    onClick={() => void cancelBackgroundJob(exportReelJobId)}
                    className="min-h-[34px] px-2.5 rounded-lg bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                  >
                    Cancel
                  </button>
                )}
              </div>
              {exportingReel && (
                <div className="space-y-1" role="status" aria-live="polite" data-testid="episode-reel-progress">
                  <progress
                    className="studio-progress w-full h-2"
                    aria-label="Episode Reel export progress"
                    max={100}
                    value={
                      exportReelProgressPct !== null && exportReelProgressPct > 0
                        ? exportReelProgressPct
                        : undefined
                    }
                  />
                  <div className="flex items-center justify-between text-[10px] text-[#A6ADBC]">
                    <span className="truncate">{exportReelStageText || "Stitching..."}</span>
                    {exportReelProgressPct !== null && (
                      <span className="font-mono shrink-0">{Math.round(exportReelProgressPct)}%</span>
                    )}
                  </div>
                </div>
              )}
              {exportReelUrl && (
                <div className="space-y-1.5">
                  <video
                    key={exportReelUrl}
                    data-testid="episode-reel-video-preview"
                    controls
                    playsInline
                    preload="metadata"
                    src={exportReelUrl}
                    className="w-full max-h-44 rounded-lg bg-black border border-white/[0.1]"
                  >
                    {exportReelVttUrl && (
                      <track
                        key={exportReelVttUrl}
                        kind="captions"
                        src={exportReelVttUrl}
                        srcLang="en"
                        label="English"
                        default
                      />
                    )}
                  </video>
                  <div className="flex items-center gap-1.5">
                    <a
                      data-testid="export-episode-reel-link"
                      href={exportReelUrl}
                      download={`${project.slug}_episode_reel_${videoAspect}.mp4`}
                      className="flex-1 min-h-[30px] px-2 rounded-lg bg-emerald-500/15 border border-emerald-400/40 text-[10px] text-emerald-200 flex items-center justify-between gap-1"
                    >
                      <span className="truncate font-medium">Download Reel MP4</span>
                      <span className="font-mono shrink-0">{exportReelMeta}</span>
                    </a>
                    {exportReelSrtUrl && (
                      <a
                        href={exportReelSrtUrl}
                        download={`${project.slug}_episode_reel_${videoAspect}.srt`}
                        className="min-h-[30px] px-2 rounded-lg bg-white/[0.05] border border-white/[0.1] text-[10px] font-mono text-[#C5CBD8] flex items-center"
                      >
                        .srt
                      </a>
                    )}
                    {exportReelVttUrl && (
                      <a
                        data-testid="export-episode-reel-vtt-link"
                        href={exportReelVttUrl}
                        download={`${project.slug}_episode_reel_${videoAspect}.vtt`}
                        className="min-h-[30px] px-2 rounded-lg bg-white/[0.05] border border-white/[0.1] text-[10px] font-mono text-[#C5CBD8] flex items-center"
                      >
                        .vtt
                      </a>
                    )}
                  </div>
                </div>
              )}
              {exportReelError && (
                <p className="text-[10px] text-[#E5484D]">{exportReelError}</p>
              )}
            </div>
          )}
          <button
            type="button"
            data-testid="player-copy-watch-link"
            onClick={() => void copyWatchLink()}
            className="w-full min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer"
          >
            {copiedWatchLink ? (
              <Check className="w-3 h-3 text-emerald-400" />
            ) : (
              <Link2 className="w-3 h-3 text-[#00CEC9]" />
            )}
            <span>{copiedWatchLink ? "Watch link copied!" : "Copy Watch Link"}</span>
          </button>
          {project.pdf_path && (
            <a
              href={pdfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="w-full min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] flex items-center justify-center gap-1.5"
            >
              <FileDown className="w-3 h-3 text-[#E5484D]" />
              <span>Download PDF</span>
            </a>
          )}
          <p role="status" className="text-[11px] text-[#8C93A3] leading-snug">
            {loadingScript ? "Compiling beats..." : statusMessage}
          </p>
        </div>
      </section>

      {/* Floating Bottom Captions + Essential Transport Bar */}
      <footer
        data-watch-chrome="true"
        onPointerEnter={() => setHudInteracting(true)}
        onPointerLeave={() => setHudInteracting(false)}
        onFocusCapture={() => setHudInteracting(true)}
        onBlurCapture={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setHudInteracting(false);
          }
        }}
        className={`absolute bottom-0 inset-x-0 z-20 pb-[max(0.75rem,env(safe-area-inset-bottom))] px-3 sm:px-5 pt-8 bg-gradient-to-t from-black/75 via-black/25 to-transparent pointer-events-none flex flex-col items-center gap-2.5 transition-[padding] duration-200 ${
          settingsOpen ? "sm:pr-80" : ""
        }`}
      >
        {clipError && (
          <div
            data-testid="player-clip-error"
            className="pointer-events-auto max-w-xl rounded-xl bg-amber-950/90 backdrop-blur-md border border-amber-400/45 px-3 py-2 text-xs text-amber-100 flex items-center gap-2.5 shadow-xl"
          >
            <span className="min-w-0 flex-1">{clipError}</span>
            <button
              type="button"
              onClick={() => {
                setClipError(null);
                if (activeBeat && activeBeat.kind !== "silent_panel") {
                  void regenerateActiveClip();
                }
              }}
              className="shrink-0 min-h-[30px] px-2.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 border border-amber-300/40 text-amber-100 font-medium cursor-pointer"
            >
              Retry clip
            </button>
          </div>
        )}

        {!loadingScript && missingClips.length > 0 && !isPlaying && viewMode !== "spread" && (
          <div
            data-testid="player-missing-clips-banner"
            className="pointer-events-auto max-w-xl rounded-full bg-[#0E1015]/90 backdrop-blur-md border border-[#00CEC9]/35 px-3 py-1.5 text-[11px] text-[#E6E8EC] flex items-center gap-2.5 shadow-xl"
          >
            <span className="text-[#8C93A3]">
              {readyClipCount}/{spokenBeats.length} voice clips ready
            </span>
            <button
              type="button"
              data-testid="player-generate-missing-clips-banner"
              disabled={Boolean(batchSynthProgress)}
              onClick={() => void generateMissingClips()}
              className="min-h-[30px] px-2.5 rounded-full bg-[#00CEC9]/20 hover:bg-[#00CEC9]/30 border border-[#00CEC9]/50 text-[#00CEC9] font-semibold cursor-pointer disabled:opacity-50"
            >
              {batchSynthProgress
                ? `Generating ${batchSynthProgress.done}/${batchSynthProgress.total}...`
                : `Generate ${missingClips.length} missing clip${missingClips.length === 1 ? "" : "s"}`}
            </button>
          </div>
        )}

        {shouldShowCaption && beatDisplay && (
          <div
            className={`pointer-events-auto max-w-2xl w-fit mx-2 rounded-2xl bg-black/75 backdrop-blur-md border border-white/[0.1] px-4 sm:px-5 py-2.5 shadow-xl transition-transform duration-200 ${
              isChromeVisible ? "translate-y-0" : "translate-y-6"
            }`}
          >
            <div className="flex items-baseline justify-center gap-x-2.5 gap-y-1 flex-wrap text-center">
              {beatDisplay.sfxBadgeText ? (
                <span
                  data-testid="player-sfx-badge"
                  className="px-2 py-0.5 rounded bg-amber-500/20 border border-amber-400/50 text-[10px] font-bold uppercase tracking-wide text-amber-200 shrink-0 motion-safe:animate-pulse"
                >
                  {beatDisplay.sfxBadgeText}
                </span>
              ) : (
                <span className="text-[11px] font-bold uppercase tracking-wide text-[#E5484D] shrink-0">
                  {beatDisplay.speakerLabel}
                </span>
              )}
              {beatDisplay.styleCue && (
                <span
                  data-testid="player-style-cue"
                  className="px-2 py-0.5 rounded-full bg-violet-500/20 border border-violet-400/40 text-[10px] font-semibold uppercase tracking-wider text-violet-200 shrink-0"
                >
                  {beatDisplay.styleCue}
                </span>
              )}
              <p
                data-testid="player-active-line"
                className="text-sm sm:text-base font-medium text-white break-words"
              >
                {beatDisplay.lineText}
              </p>
            </div>
          </div>
        )}

        {viewMode === "spread" && spreadPairs.length > 0 && (
          <nav
            data-watch-chrome="true"
            data-testid="spread-scrubber"
            aria-label="Issue spreads"
            className={`pointer-events-auto flex items-center gap-1.5 px-2.5 py-1.5 rounded-full bg-[#0E1015]/90 backdrop-blur-md border border-white/[0.14] shadow-xl max-w-full overflow-x-auto no-scrollbar transition-all duration-200 ${
              isChromeVisible
                ? "opacity-100 translate-y-0"
                : "opacity-0 translate-y-2 pointer-events-none"
            }`}
          >
            <span className="text-[10px] font-mono text-white/65 px-1 shrink-0">
              <span className="hidden sm:inline">{formatSpreadLabel(activeSpread)} </span>(
              {activeSpreadIndex + 1}/{spreadPairs.length})
            </span>
            <div className="flex items-center gap-1 shrink-0">
              {spreadPairs.map((pair, sIdx) => {
                const active = sIdx === activeSpreadIndex;
                const compact = formatSpreadLabel(pair, true);
                const full = formatSpreadLabel(pair, false);
                return (
                  <button
                    key={pair.map((p) => p.page_number).join("-")}
                    type="button"
                    data-testid={`spread-pill-${sIdx}`}
                    aria-label={`Jump to ${full}`}
                    aria-current={active ? "page" : undefined}
                    onClick={() => jumpToSpreadIndex(sIdx)}
                    className={`min-h-[30px] sm:min-h-[28px] px-2.5 sm:px-2 rounded-full text-[10px] font-mono font-semibold cursor-pointer transition-colors ${
                      active
                        ? "bg-[#E5484D] text-white"
                        : "bg-white/[0.06] hover:bg-white/[0.14] text-white/75"
                    }`}
                  >
                    {compact}
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              data-testid="spread-zoom-toggle"
              aria-pressed={spreadZoomed}
              aria-label={spreadZoomed ? "Reset spread zoom" : "Zoom into spread"}
              title="Toggle Spread Zoom (Z)"
              onClick={() => setSpreadZoomed((z) => !z)}
              className="min-h-[30px] sm:min-h-[28px] px-2.5 sm:px-2 rounded-full bg-white/[0.08] hover:bg-white/[0.16] text-[10px] font-mono text-white/85 aria-pressed:bg-[#00CEC9]/20 aria-pressed:text-[#00CEC9] cursor-pointer shrink-0"
            >
              {spreadZoomed ? "1.5x" : "Fit"}
            </button>
          </nav>
        )}

        <div
          data-testid="player-watch-hud"
          role="toolbar"
          aria-label="Comic playback controls"
          className={`pointer-events-auto w-full max-w-xl rounded-2xl bg-[#0E1015]/85 backdrop-blur-xl border border-white/[0.12] px-3 py-2 shadow-2xl space-y-1.5 transition-all duration-200 ${
            isChromeVisible
              ? "opacity-100 translate-y-0"
              : "opacity-0 translate-y-2 pointer-events-none"
          }`}
        >
          {/* Scrubber & Color-Coded Beat Timeline */}
          {beats.length > 0 && (
            <div className="space-y-1">
              <div
                data-testid="watch-timeline-scrubber"
                role="group"
                aria-label="Beat timeline markers"
                className="flex items-center gap-[2px] h-2.5 w-full"
              >
                {beats.map((b, idx) => {
                  const isActive = idx === activeIndex;
                  const segColor =
                    b.kind === "sfx"
                      ? "bg-amber-400"
                      : b.kind === "caption" || b.kind === "cover_title" || b.kind === "cover_synopsis"
                      ? "bg-slate-400"
                      : "bg-[#00CEC9]";
                  return (
                    <button
                      key={b.beat_id}
                      type="button"
                      aria-label={`Jump to beat ${idx + 1}: ${b.kind}`}
                      title={`#${idx + 1} ${b.kind}: ${(b.text || b.sfx_text || "").slice(0, 40)}`}
                      onClick={() => {
                        stopBeatAudio();
                        setProgressPct(0);
                        setSpreadOverridePage(null);
                        setActiveIndex(idx);
                        wakeHud();
                      }}
                      className={`flex-1 rounded-xs transition-all cursor-pointer ${segColor} ${
                        isActive ? "h-2.5 opacity-100 ring-1 ring-white" : "h-1.5 opacity-45 hover:opacity-85"
                      }`}
                    />
                  );
                })}
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-mono text-white/75 w-12 shrink-0">
                  {activeIndex + 1} / {beats.length}
                </span>
                <input
                  type="range"
                  aria-label="Comic playback beat scrubber"
                  min={0}
                  max={Math.max(0, beats.length - 1)}
                  value={activeIndex}
                  onChange={(e) => {
                    stopBeatAudio();
                    setProgressPct(0);
                    setSpreadOverridePage(null);
                    setActiveIndex(Number(e.target.value));
                    wakeHud();
                  }}
                  className="flex-1 accent-[#E5484D] cursor-pointer"
                />
                <div className="w-12 h-1 rounded-full bg-white/15 overflow-hidden shrink-0">
                  <div
                    className="h-full bg-[#00CEC9] transition-all duration-150"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>
            </div>
          )}

          {/* Essential Controls */}
          <div className="flex items-center justify-between gap-2">
            <div role="group" aria-label="Navigation" className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label="Previous page"
                title="Previous page (Shift+Left)"
                onClick={() => {
                  if (viewMode === "spread") {
                    jumpSpread(-1);
                  } else {
                    jumpPage(-1);
                    wakeHud();
                  }
                }}
                className="hidden sm:flex min-h-[38px] min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/90 items-center justify-center cursor-pointer"
              >
                <SkipBack className="w-4 h-4" />
              </button>
              <button
                type="button"
                data-testid="player-prev-beat"
                aria-label="Previous beat"
                title="Previous beat (Left)"
                onClick={() => {
                  advanceBeat(-1);
                  wakeHud();
                }}
                className="min-h-[40px] min-w-[40px] sm:min-h-[38px] sm:min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/90 flex items-center justify-center cursor-pointer"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                type="button"
                autoFocus
                data-testid="player-play-pause"
                aria-label={isPlaying ? "Pause comic" : "Play comic"}
                aria-pressed={isPlaying}
                onClick={() => {
                  if (isPlaying) {
                    stopBeatAudio();
                    ambientAudioRef.current?.pause();
                    stopMusicCrossfade(
                      [musicAudioRef.current, musicAudioBRef.current],
                      musicCrossfadeRef.current,
                      { resetTime: false, clearSrcs: false }
                    );
                    setIsPlaying(false);
                  } else if (beats.length > 0) {
                    setIsPlaying(true);
                  }
                  wakeHud();
                }}
                className="min-h-[40px] px-4 rounded-full bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer shadow-[0_0_16px_rgba(229,72,77,0.4)]"
              >
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                <span>{isPlaying ? "Pause" : "Play"}</span>
              </button>
              <button
                type="button"
                data-testid="player-next-beat"
                aria-label="Next beat"
                title="Next beat (Right)"
                onClick={() => {
                  advanceBeat(1);
                  wakeHud();
                }}
                className="min-h-[40px] min-w-[40px] sm:min-h-[38px] sm:min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/90 flex items-center justify-center cursor-pointer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="Next page"
                title="Next page (Shift+Right)"
                onClick={() => {
                  if (viewMode === "spread") {
                    jumpSpread(1);
                  } else {
                    jumpPage(1);
                    wakeHud();
                  }
                }}
                className="hidden sm:flex min-h-[38px] min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/90 items-center justify-center cursor-pointer"
              >
                <SkipForward className="w-4 h-4" />
              </button>
            </div>

            <div role="group" aria-label="Display & Audio" className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="player-captions-toggle"
                aria-label={showCaptions ? "Hide captions" : "Show captions"}
                aria-pressed={showCaptions}
                title="Captions (C)"
                onClick={() => {
                  setShowCaptions((c) => !c);
                  wakeHud();
                }}
                className="min-h-[40px] min-w-[40px] sm:min-h-[38px] sm:min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/70 aria-pressed:text-[#00CEC9] aria-pressed:bg-[#00CEC9]/15 flex items-center justify-center cursor-pointer"
              >
                <Subtitles className="w-4 h-4" />
              </button>
              <button
                type="button"
                data-testid="player-mute-toggle"
                aria-label={muted ? "Unmute audio" : "Mute audio"}
                aria-pressed={muted}
                title="Mute (M)"
                onClick={() => {
                  setMuted((m) => !m);
                  wakeHud();
                }}
                className="min-h-[40px] min-w-[40px] sm:min-h-[38px] sm:min-w-[38px] rounded-full bg-white/[0.06] hover:bg-white/[0.12] text-white/90 flex items-center justify-center cursor-pointer"
              >
                {muted ? (
                  <VolumeX className="w-4 h-4 text-[#E5484D]" />
                ) : (
                  <Volume2 className="w-4 h-4" />
                )}
              </button>
            </div>
          </div>
        </div>
      </footer>
    </dialog>
  );
}

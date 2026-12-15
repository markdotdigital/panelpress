import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FileDown,
  Maximize2,
  Mic,
  Minimize2,
  Pause,
  Play,
  SkipBack,
  SkipForward,
  Sparkles,
  Users,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type {
  NormRect,
  Page,
  PlaybackBeat,
  PlaybackVoiceMode,
  ProjectState,
  SynthesizeBeatResult,
} from "../types/api";
import {
  autoCastVoices,
  getPlaybackScript,
  projectFileUrl,
  synthesizePlaybackBeats,
} from "../api/client";

export const NARRATOR_VOICE_PRESETS: Array<{ label: string; instruct: string }> = [
  {
    label: "Noir Storyteller",
    instruct: "Cool smoky noir graphic-novel storyteller, low composed cadence and crisp diction.",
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

export function buildSpreadPairs(pages: Page[]): Page[][] {
  const sorted = [...pages].sort((a, b) => a.page_number - b.page_number);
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

interface ComicPlayerModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  cacheBust: number;
  initialPageNumber?: number;
  pdfUrl: string;
  onProjectUpdated?: (proj: ProjectState) => void;
  initialBeats?: PlaybackBeat[];
}

export const AMBIENT_BED_VOLUME = 0.22;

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
    cacheBust: number;
    currentSrcRef: { current: string };
  }
): void {
  if (!ambientEl) return;
  ambientEl.volume = opts.muted ? 0 : AMBIENT_BED_VOLUME;
  ambientEl.muted = opts.muted;

  if (!opts.open) {
    ambientEl.pause();
    ambientEl.currentTime = 0;
    opts.currentSrcRef.current = "";
    return;
  }

  if (!opts.isPlaying || !opts.ambientBedUrl) {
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

export function formatBeatDisplay(beat: PlaybackBeat): BeatDisplayInfo {
  const isSfx = beat.kind === "sfx" || (beat.speaker === "" && Boolean(beat.sfx_text));
  const sfxDisplay = (beat.sfx_text || beat.text || "SFX").trim();
  const speakerLabel = isSfx ? "SFX" : beat.speaker || "Visual Beat";
  const sfxBadgeText = isSfx ? `SFX · ${sfxDisplay}` : null;
  const styleCue =
    !isSfx && beat.kind !== "silent_panel" && beat.style && beat.style !== "speech"
      ? beat.style
      : null;
  const ambientMood = (beat.ambient_mood || "").trim();
  const locationId = (beat.location_id || "").trim();
  const ambientLabel = ambientMood
    ? locationId
      ? `${locationId} · ${ambientMood}`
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
  cacheBust,
  initialPageNumber = 1,
  pdfUrl,
  onProjectUpdated,
  initialBeats,
}: ComicPlayerModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ambientAudioRef = useRef<HTMLAudioElement | null>(null);
  const ambientSrcRef = useRef<string>("");
  const silentTimerRef = useRef<number | null>(null);
  const prefetchedRef = useRef<Set<string>>(new Set());

  const [viewMode, setViewMode] = useState<CinemaViewMode>("cinema");
  const [zoomFocus, setZoomFocus] = useState(true);
  const [voiceMode, setVoiceMode] = useState<PlaybackVoiceMode>("cast");
  const [singleInstruct, setSingleInstruct] = useState(
    () => project.narrator_voice_description || NARRATOR_VOICE_PRESETS[0].instruct
  );
  const [includeSfx, setIncludeSfx] = useState(true);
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
  const [fallbackModes, setFallbackModes] = useState<Record<string, string | null>>({});
  const [activeIndex, setActiveIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [synthBusyId, setSynthBusyId] = useState<string | null>(null);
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
  }, [stopBeatAudio]);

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

  const loadScript = useCallback(
    async (keepCurrentBeat = false) => {
      if (!open) return;
      setLoadingScript(true);
      try {
        const res = await getPlaybackScript(project.slug, {
          voiceMode,
          singleVoiceInstruct: voiceMode === "single" ? singleInstruct : "",
          includeSfx,
        });
        setBeats(res.beats ?? []);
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
        setStatusMessage(
          err instanceof Error ? err.message : "Failed to load playback script."
        );
      } finally {
        setLoadingScript(false);
      }
    },
    [open, project.slug, voiceMode, singleInstruct, includeSfx, initialPageNumber]
  );

  useEffect(() => {
    if (!open) {
      stopAllAudio();
      setIsPlaying(false);
      return;
    }
    void loadScript(false);
    return () => {
      stopAllAudio();
    };
  }, [open, project.slug, voiceMode, includeSfx]); // eslint-disable-line react-hooks/exhaustive-deps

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
    [project.slug, voiceMode, singleInstruct, includeSfx]
  );

  const advanceBeat = useCallback(
    (delta: number) => {
      stopBeatAudio();
      setProgressPct(0);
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
      if (!url && fbMode !== "browser_speech") {
        setSynthBusyId(activeBeat.beat_id);
        setStatusMessage(
          isSfxBeat
            ? `Synthesizing SFX · ${activeBeat.sfx_text || activeBeat.text}...`
            : `Voicing ${activeBeat.speaker || "Narrator"} via Qwen3-VoiceDesign...`
        );
        try {
          const res = await synthesizePlaybackBeats(project.slug, {
            beat_id: activeBeat.beat_id,
            voice_mode: voiceMode,
            single_voice_instruct: voiceMode === "single" ? singleInstruct : "",
            include_sfx: includeSfx,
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
            err instanceof Error ? `${err.message} (using browser voice)` : "Using browser voice"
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
            : `${activeBeat.speaker || "Narrator"}${styleSuffix} — Qwen3-VoiceDesign`
        );
        const started = await startBeatAudioElement(audioRef.current, url, {
          cacheBust,
          speed,
          muted,
          onEnded: () => {
            if (!cancelled && autoAdvance) {
              advanceBeat(1);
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
        typeof window !== "undefined" &&
        "speechSynthesis" in window &&
        typeof SpeechSynthesisUtterance !== "undefined"
      ) {
        const utt = new SpeechSynthesisUtterance(activeBeat.text);
        utt.rate = speed;
        utt.volume = muted ? 0 : 1;
        utt.onend = () => {
          if (!cancelled && autoAdvance) advanceBeat(1);
          else if (!cancelled) setIsPlaying(false);
        };
        setStatusMessage(`${activeBeat.speaker || "Narrator"} — Browser Speech fallback`);
        window.speechSynthesis.speak(utt);
      } else if (autoAdvance && typeof window !== "undefined") {
        silentTimerRef.current = window.setTimeout(() => {
          if (!cancelled) advanceBeat(1);
        }, Math.round((activeBeat.duration_sec * 1000) / speed));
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
      cacheBust,
      currentSrcRef: ambientSrcRef,
    });
  }, [open, isPlaying, activeBeat?.ambient_bed_url, muted, cacheBust]);

  // Keyboard navigation
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (e.key === " ") {
        e.preventDefault();
        setIsPlaying((p) => (p ? false : beats.length > 0));
      } else if (e.key === "ArrowRight" && e.shiftKey) {
        e.preventDefault();
        jumpPage(1);
      } else if (e.key === "ArrowLeft" && e.shiftKey) {
        e.preventDefault();
        jumpPage(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        advanceBeat(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        advanceBeat(-1);
      } else if (e.key.toLowerCase() === "m") {
        setMuted((m) => !m);
      } else if (e.key.toLowerCase() === "v") {
        setViewMode((vm) => (vm === "cinema" ? "spread" : "cinema"));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, beats.length, advanceBeat, jumpPage]);

  const spreadPairs = useMemo(() => buildSpreadPairs(project.pages), [project.pages]);
  const activePageNum = activeBeat?.page_number ?? initialPageNumber;
  const activeSpread = useMemo(() => {
    return (
      spreadPairs.find((pair) => pair.some((pg) => pg.page_number === activePageNum)) ??
      spreadPairs[0] ??
      []
    );
  }, [spreadPairs, activePageNum]);

  const beatDisplay = useMemo(
    () => (activeBeat ? formatBeatDisplay(activeBeat) : null),
    [activeBeat]
  );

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
    ? [
        activeBbox[0] + itemCoords[0] * (activeBbox[2] - activeBbox[0]),
        activeBbox[1] + itemCoords[1] * (activeBbox[3] - activeBbox[1]),
        activeBbox[0] + itemCoords[2] * (activeBbox[2] - activeBbox[0]),
        activeBbox[1] + itemCoords[3] * (activeBbox[3] - activeBbox[1]),
      ]
    : null;

  return (
    <dialog
      ref={dialogRef}
      data-testid="comic-player-modal"
      aria-labelledby="comic-player-title"
      onCancel={(e) => {
        e.preventDefault();
        stopAllAudio();
        setIsPlaying(false);
        onClose();
      }}
      className="fixed inset-0 m-0 w-screen h-[100dvh] max-w-none max-h-none bg-[#07080B]/98 text-[#E6E8EC] p-0 border-0 overflow-hidden overscroll-contain open:flex flex-col z-50 backdrop:bg-black/85"
    >
      {/* Hidden native audio elements (primary voice/SFX + per-location ambient bed) */}
      <audio ref={audioRef} data-testid="primary-beat-audio" className="hidden" />
      <audio
        ref={ambientAudioRef}
        loop
        data-testid="ambient-bed-audio"
        className="hidden"
      />

      {/* Theater Top Bar */}
      <header className="px-3 sm:px-4 py-2.5 bg-[#12141A] border-b border-white/[0.08] flex items-center justify-between gap-2 flex-wrap shrink-0 max-w-full overflow-x-hidden">
        <div className="flex items-center gap-2.5 min-w-0 max-w-full flex-1">
          <span className="w-2.5 h-2.5 rounded-full bg-[#E5484D] shadow-[0_0_10px_rgba(229,72,77,0.8)] shrink-0" />
          <div className="min-w-0 flex-1">
            <h1 id="comic-player-title" className="text-sm font-semibold truncate">
              {project.title} — Cinema Reader
            </h1>
            <p role="status" className="text-[11px] text-[#8C93A3] truncate">
              {loadingScript ? "Compiling beats..." : statusMessage}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap max-w-full">
          {/* View mode toggle: Cinema Focus vs Flipbook Spread */}
          <div
            role="group"
            aria-label="Reader View Mode"
            className="flex items-center bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08]"
          >
            <button
              type="button"
              data-testid="player-mode-cinema"
              aria-pressed={viewMode === "cinema"}
              onClick={() => setViewMode("cinema")}
              className="min-h-[40px] sm:min-h-[34px] px-2.5 rounded-md text-[11px] font-medium flex items-center gap-1 cursor-pointer aria-pressed:bg-[#181B22] aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <Maximize2 className="w-3 h-3" />
              <span>Cinema</span>
            </button>
            <button
              type="button"
              data-testid="player-mode-spread"
              aria-pressed={viewMode === "spread"}
              onClick={() => setViewMode("spread")}
              className="min-h-[40px] sm:min-h-[34px] px-2.5 rounded-md text-[11px] font-medium flex items-center gap-1 cursor-pointer aria-pressed:bg-[#181B22] aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <BookOpen className="w-3 h-3" />
              <span>Flipbook Spread</span>
            </button>
          </div>

          {viewMode === "cinema" && (
            <button
              type="button"
              data-testid="player-zoom-toggle"
              aria-pressed={zoomFocus}
              onClick={() => setZoomFocus((z) => !z)}
              className="min-h-[40px] sm:min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] aria-pressed:border-[#00CEC9]/60 cursor-pointer flex items-center gap-1"
            >
              {zoomFocus ? <Minimize2 className="w-3 h-3 text-[#00CEC9]" /> : <Maximize2 className="w-3 h-3" />}
              <span>{zoomFocus ? "Panel Focus" : "Full Page"}</span>
            </button>
          )}

          {/* Cast Voices vs Single Narrator */}
          <div
            role="group"
            aria-label="Voice Mode"
            className="flex items-center bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08]"
          >
            <button
              type="button"
              data-testid="player-voice-cast"
              aria-pressed={voiceMode === "cast"}
              onClick={() => {
                stopAllAudio();
                setVoiceMode("cast");
              }}
              className="min-h-[40px] sm:min-h-[34px] px-2.5 rounded-md text-[11px] font-medium flex items-center gap-1 cursor-pointer aria-pressed:bg-[#E5484D]/25 aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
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
              className="min-h-[34px] px-2.5 rounded-md text-[11px] font-medium flex items-center gap-1 cursor-pointer aria-pressed:bg-[#E5484D]/25 aria-pressed:text-[#E6E8EC] text-[#8C93A3]"
            >
              <Mic className="w-3 h-3" />
              <span>Single Narrator</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="player-autocast-btn"
            disabled={autoCastBusy}
            title="Use Qwen4 to design distinct Qwen3-VoiceDesign character voices"
            onClick={async () => {
              setAutoCastBusy(true);
              setStatusMessage("Auto-casting character voices with Qwen4...");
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
            className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
          >
            <Sparkles className="w-3 h-3 text-[#00CEC9]" />
            <span>{autoCastBusy ? "Casting..." : "Auto-Cast"}</span>
          </button>

          {project.pdf_path && (
            <a
              href={pdfUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] flex items-center gap-1"
            >
              <FileDown className="w-3 h-3 text-[#E5484D]" />
              <span>PDF</span>
            </a>
          )}

          <button
            type="button"
            data-testid="player-close-btn"
            aria-label="Close Cinema Reader"
            onClick={() => {
              stopAllAudio();
              setIsPlaying(false);
              onClose();
            }}
            className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Single-Narrator Preset Bar */}
      {voiceMode === "single" && (
        <div className="px-4 py-1.5 bg-[#0E1015] border-b border-white/[0.06] flex items-center gap-2 flex-wrap shrink-0 text-[11px]">
          <span className="text-[#8C93A3] font-medium">Narrator Style:</span>
          {NARRATOR_VOICE_PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setSingleInstruct(p.instruct);
              }}
              className={`px-2 py-0.5 rounded border cursor-pointer ${
                singleInstruct === p.instruct
                  ? "bg-[#E5484D]/20 border-[#E5484D]/60 text-[#E6E8EC]"
                  : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
              }`}
            >
              {p.label}
            </button>
          ))}
          <input
            type="text"
            aria-label="Single Narrator Voice Instruction"
            value={singleInstruct}
            onChange={(e) => setSingleInstruct(e.target.value)}
            className="flex-1 min-w-[200px] px-2 py-1 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
          />
          <button
            type="button"
            onClick={() => void loadScript(true)}
            className="px-2.5 py-1 rounded bg-[#00CEC9]/15 border border-[#00CEC9]/50 text-[#00CEC9] font-medium cursor-pointer"
          >
            Apply Voice
          </button>
        </div>
      )}

      {/* Main Theater Viewport */}
      <div className="flex-1 min-h-0 flex items-center justify-center p-2 sm:p-4 overflow-hidden relative">
        {viewMode === "cinema" ? (
          <div
            className="w-full h-full flex items-center justify-center min-h-0 min-w-0"
            style={{ containerType: "size" }}
          >
            <div
              className="relative rounded-xl overflow-hidden border border-white/[0.12] bg-[#12141A] shadow-2xl"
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
                {zoomFocus && activeBeat?.page_image_url && (
                  <div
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
                {pageItemCoords && (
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
            className="w-full h-full flex items-center justify-center gap-3 sm:gap-4 px-2"
          >
            {activeSpread.map((pg) => {
              const pUrl = pg.composite_path
                ? projectFileUrl(project.slug, pg.composite_path, cacheBust)
                : null;
              const isCurrentPg = pg.page_number === activePageNum;
              return (
                <button
                  key={pg.page_number}
                  type="button"
                  onClick={() => {
                    const idx = beats.findIndex((b) => b.page_number === pg.page_number);
                    if (idx >= 0) {
                      stopBeatAudio();
                      setActiveIndex(idx);
                    }
                  }}
                  className={`h-full max-h-[82vh] aspect-[1280/1816] rounded-xl overflow-hidden border transition-all cursor-pointer bg-[#12141A] ${
                    isCurrentPg
                      ? "border-[#E5484D] shadow-[0_0_28px_rgba(229,72,77,0.3)]"
                      : "border-white/[0.1] opacity-80 hover:opacity-100"
                  }`}
                >
                  {pUrl ? (
                    <img
                      src={pUrl}
                      alt={`Page ${pg.page_number}`}
                      className="w-full h-full object-contain block"
                    />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-xs text-[#8C93A3]">
                      Page {pg.page_number} (Uncomposited)
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom Subtitle + Transport Toolbar */}
      <footer className="px-3 sm:px-5 py-2.5 bg-[#12141A] border-t border-white/[0.08] space-y-2 shrink-0">
        {/* Active line card */}
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div className="min-w-0 flex-1">
            {activeBeat && beatDisplay ? (
              <div className="flex items-baseline gap-2 flex-wrap">
                {beatDisplay.sfxBadgeText ? (
                  <span
                    data-testid="player-sfx-badge"
                    className="px-2 py-0.5 rounded bg-amber-500/20 border border-amber-400/50 text-[11px] font-bold uppercase tracking-wide text-amber-200 shrink-0"
                  >
                    {beatDisplay.sfxBadgeText}
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-[#E5484D]/20 border border-[#E5484D]/50 text-[11px] font-bold uppercase tracking-wide text-[#E6E8EC] shrink-0">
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
                <span className="text-[11px] text-[#8C93A3] shrink-0">
                  P{activeBeat.page_number} · {activeBeat.slot_id}
                </span>
                {beatDisplay.ambientLabel && (
                  <span
                    data-testid="player-ambient-badge"
                    className="px-2 py-0.5 rounded-full bg-[#00CEC9]/10 border border-[#00CEC9]/30 text-[10px] text-[#00CEC9] shrink-0"
                  >
                    {beatDisplay.ambientLabel}
                  </span>
                )}
                <p
                  data-testid="player-active-line"
                  className="text-sm sm:text-base font-medium text-[#E6E8EC] break-words"
                >
                  {beatDisplay.lineText}
                </p>
              </div>
            ) : (
              <p className="text-xs text-[#8C93A3]">No beats loaded.</p>
            )}
          </div>
          {synthBusyId && (
            <span className="text-[11px] text-[#00CEC9] animate-pulse shrink-0">
              Synthesizing voice...
            </span>
          )}
        </div>

        {/* Scrubber */}
        {beats.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-mono text-[#8C93A3] w-14 shrink-0">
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
                setActiveIndex(Number(e.target.value));
              }}
              className="flex-1 accent-[#E5484D] cursor-pointer"
            />
            <div className="w-16 h-1.5 rounded-full bg-[#0B0C0F] overflow-hidden shrink-0">
              <div
                className="h-full bg-[#00CEC9] transition-all duration-150"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}

        {/* Transport Toolbar */}
        <div
          role="toolbar"
          aria-label="Comic playback controls"
          className="flex items-center justify-between gap-2 flex-wrap"
        >
          <div role="group" aria-label="Navigation" className="flex items-center gap-1.5">
            <button
              type="button"
              aria-label="Previous page"
              title="Previous page (Shift+Left)"
              onClick={() => jumpPage(-1)}
              className="min-h-[38px] min-w-[38px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
            >
              <SkipBack className="w-4 h-4" />
            </button>
            <button
              type="button"
              data-testid="player-prev-beat"
              aria-label="Previous beat"
              title="Previous beat (Left)"
              onClick={() => advanceBeat(-1)}
              className="min-h-[38px] min-w-[38px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              data-testid="player-play-pause"
              aria-label={isPlaying ? "Pause comic" : "Play comic"}
              aria-pressed={isPlaying}
              onClick={() => {
                if (isPlaying) {
                  stopBeatAudio();
                  ambientAudioRef.current?.pause();
                  setIsPlaying(false);
                } else if (beats.length > 0) {
                  setIsPlaying(true);
                }
              }}
              className="min-h-[40px] px-4 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              <span>{isPlaying ? "Pause" : "Play"}</span>
            </button>
            <button
              type="button"
              data-testid="player-next-beat"
              aria-label="Next beat"
              title="Next beat (Right)"
              onClick={() => advanceBeat(1)}
              className="min-h-[38px] min-w-[38px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              aria-label="Next page"
              title="Next page (Shift+Right)"
              onClick={() => jumpPage(1)}
              className="min-h-[38px] min-w-[38px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
            >
              <SkipForward className="w-4 h-4" />
            </button>
          </div>

          <div role="group" aria-label="Audio Options" className="flex items-center gap-1.5 flex-wrap text-[11px]">
            <button
              type="button"
              data-testid="player-autoadvance-toggle"
              aria-pressed={autoAdvance}
              onClick={() => setAutoAdvance((v) => !v)}
              className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-[#00CEC9]/60 aria-pressed:text-[#00CEC9] cursor-pointer"
            >
              Auto-Advance {autoAdvance ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              data-testid="player-sfx-toggle"
              aria-pressed={includeSfx}
              onClick={() => {
                stopBeatAudio();
                setIncludeSfx((v) => !v);
              }}
              className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] aria-pressed:border-white/[0.25] aria-pressed:text-[#E6E8EC] cursor-pointer"
            >
              SFX {includeSfx ? "ON" : "OFF"}
            </button>
            <select
              aria-label="Playback speed"
              value={String(speed)}
              onChange={(e) => setSpeed(Number(e.target.value) || 1.0)}
              className="h-9 px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
            >
              <option value="0.85">0.85×</option>
              <option value="1">1.0×</option>
              <option value="1.15">1.15×</option>
              <option value="1.25">1.25×</option>
            </select>
            <button
              type="button"
              aria-label={muted ? "Unmute audio" : "Mute audio"}
              aria-pressed={muted}
              onClick={() => setMuted((m) => !m)}
              className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
            >
              {muted ? <VolumeX className="w-4 h-4 text-[#E5484D]" /> : <Volume2 className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </footer>
    </dialog>
  );
}

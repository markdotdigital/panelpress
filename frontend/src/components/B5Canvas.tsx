import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Brush,
  Check,
  Contrast,
  Dices,
  Eraser,
  Link2,
  Lock,
  Plus,
  Redo2,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Type,
  Undo2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  Balloon,
  BalloonStyle,
  CanvasMode,
  Caption,
  EngineEntry,
  KomaSlotMeta,
  KomaTemplateMeta,
  NormPoint,
  NormRect,
  Page,
  RenderProgressState,
  SfxItem,
  SfxStyle,
  Slot,
} from "../types/api";
import { isQaPassed, isVlmAudited } from "../types/api";
import { getSlotRenderProgress } from "../hooks/useProjectStream";
import { projectFileUrl } from "../api/client";
import {
  B5_HEIGHT,
  B5_WIDTH,
  type ResizeCorner,
  align64,
  autoAvoidRectsForFaces,
  clamp,
  clampNormPoint,
  clampNormRect,
  computeBalloonBridgePolygon,
  computeBalloonTailPolygon,
  countActiveMaskPixels,
  defaultBalloonRect,
  defaultCaptionRect,
  defaultSfxPoint,
  exportAlphaMaskPngBase64,
  getEyeBands,
  invertMaskImageData,
  nudgeNormPoint,
  nudgeNormRect,
  rectsIntersect,
  resizeNormRect,
} from "../utils/geometry";

interface B5CanvasProps {
  slug: string;
  page: Page;
  templateMeta: KomaTemplateMeta;
  mode: CanvasMode;
  activeSlotId: string;
  renderProgress: Record<string, RenderProgressState>;
  engines: EngineEntry[];
  defaultImageEngineId: string | null;
  cacheBust: number;
  showViewBadges?: boolean;
  showRawArt?: boolean;
  dialogueFontFamily?: string;
  sfxFontFamily?: string;
  onSelectSlot: (slotId: string, opts?: { openSheet?: boolean }) => void;
  onSwipePage: (delta: -1 | 1) => void;
  onToggleSlotLock: (pageNumber: number, slotId: string) => Promise<void>;
  onCommitLettering: (
    pageNumber: number,
    slotId: string,
    lettering: { balloons: Balloon[]; captions: Caption[]; sfx: SfxItem[] }
  ) => Promise<void>;
  onExitLetterMode: () => void;
  onSubmitInpaint: (
    pageNumber: number,
    slotId: string,
    payload: {
      mask_b64: string;
      prompt: string;
      negative_prompt: string;
      strength: number;
      engine_id: string | null;
      override_locked: boolean;
    }
  ) => Promise<void>;
  onQuickRerollSlot?: (pageNumber: number, slotId: string) => void;
  onOpenQuickDrawer?: (slotId: string) => void;
  onSwitchCanvasMode?: (mode: CanvasMode, slotId?: string) => void;
}

const RESIZE_CORNERS: ResizeCorner[] = ["nw", "ne", "sw", "se"];

const INPAINT_PRESETS: Array<{ label: string; prompt: string }> = [
  { label: "Fix hands", prompt: "anatomically accurate hands and five natural fingers, clean ink linework" },
  { label: "Fix face/eyes", prompt: "sharp symmetric eyes, clean expressive face matching character sheet" },
  { label: "Clean artifacts", prompt: "clean comic ink linework, remove smudges and distortion, smooth shading" },
  { label: "Swap background", prompt: "detailed cinematic comic background, consistent lighting and perspective" },
];

type DragTarget =
  | { kind: "balloon"; id: string; startNorm: NormRect; startClient: [number, number] }
  | { kind: "balloon-resize"; id: string; corner: ResizeCorner; startNorm: NormRect; startClient: [number, number] }
  | { kind: "tail"; id: string; startClient: [number, number] }
  | { kind: "caption"; id: string; startNorm: NormRect; startClient: [number, number] }
  | { kind: "caption-resize"; id: string; corner: ResizeCorner; startNorm: NormRect; startClient: [number, number] }
  | { kind: "sfx"; id: string; startPoint: NormPoint; startClient: [number, number] };

export function B5Canvas({
  slug,
  page,
  templateMeta,
  mode,
  activeSlotId,
  renderProgress,
  engines,
  defaultImageEngineId,
  cacheBust,
  showViewBadges = true,
  showRawArt = false,
  dialogueFontFamily,
  sfxFontFamily,
  onSelectSlot,
  onSwipePage,
  onToggleSlotLock,
  onCommitLettering,
  onExitLetterMode,
  onSubmitInpaint,
  onQuickRerollSlot,
  onOpenQuickDrawer,
  onSwitchCanvasMode,
}: B5CanvasProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 360, h: 511 });
  const [hoveredSlotId, setHoveredSlotId] = useState<string | null>(null);
  const [toolbarDismissed, setToolbarDismissed] = useState(false);

  // View zoom/pan state
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const panRef = useRef(pan);
  panRef.current = pan;

  // Pointer tracking for pinch/pan/swipe/tap/long-press
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    midX: number;
    midY: number;
    panX: number;
    panY: number;
  } | null>(null);
  const gestureStartRef = useRef<{
    x: number;
    y: number;
    panX: number;
    panY: number;
    time: number;
    slotId: string | null;
    moved: boolean;
  } | null>(null);
  const lastTapRef = useRef<{ time: number; x: number; y: number }>({ time: 0, x: 0, y: 0 });
  const longPressTimerRef = useRef<number | null>(null);
  const longPressFiredRef = useRef(false);

  const hideCoverInset = Boolean(templateMeta.is_cover && page.cover_meta?.hide_inset);

  const slotMetaList: KomaSlotMeta[] = useMemo(() => {
    const base = templateMeta.slots.filter((s) => !s.is_inset);
    const insets = hideCoverInset ? [] : templateMeta.slots.filter((s) => s.is_inset);
    return [...base, ...insets];
  }, [templateMeta, hideCoverInset]);

  // Letter mode local drafts
  const hiddenInsetIds = useMemo(
    () => new Set(hideCoverInset ? templateMeta.inset_slots ?? [] : []),
    [hideCoverInset, templateMeta.inset_slots]
  );
  const firstVisibleSlotId = slotMetaList[0]?.slot_id ?? "s1";
  const activeSlot: Slot | undefined =
    (!hiddenInsetIds.has(activeSlotId) ? page.slots[activeSlotId] : undefined) ??
    page.slots[firstVisibleSlotId] ??
    Object.values(page.slots)[0];
  const resolvedSlotId = activeSlot?.slot_id ?? firstVisibleSlotId;

  const activeSlotMeta = useMemo(
    () =>
      slotMetaList.find((s) => s.slot_id === resolvedSlotId) ??
      slotMetaList[0] ??
      templateMeta.slots[0],
    [slotMetaList, templateMeta, resolvedSlotId]
  );

  const [letterBalloons, setLetterBalloons] = useState<Balloon[]>(() =>
    activeSlot ? structuredClone(activeSlot.balloons) : []
  );
  const [letterCaptions, setLetterCaptions] = useState<Caption[]>(() =>
    activeSlot ? structuredClone(activeSlot.captions) : []
  );
  const [letterSfx, setLetterSfx] = useState<SfxItem[]>(() =>
    activeSlot ? structuredClone(activeSlot.sfx) : []
  );
  const [letterDirty, setLetterDirty] = useState(false);
  const [letterSaving, setLetterSaving] = useState(false);
  const [activeLetterItem, setActiveLetterItem] = useState<{
    kind: "balloon" | "caption" | "sfx";
    id: string;
  } | null>(null);
  const [letterContext, setLetterContext] = useState<{
    kind: "balloon" | "caption" | "sfx";
    id: string;
  } | null>(null);
  const [letterLiveAnnouncement, setLetterLiveAnnouncement] = useState("");
  const letterKeyRef = useRef<string>("");
  const dragRef = useRef<DragTarget | null>(null);
  const letterLongPressRef = useRef<number | null>(null);
  const sfxCurveIdPrefix = useId();
  type LetterSnapshot = { balloons: Balloon[]; captions: Caption[]; sfx: SfxItem[] };
  const letterUndoStackRef = useRef<LetterSnapshot[]>([]);
  const letterRedoStackRef = useRef<LetterSnapshot[]>([]);
  const dragSnapshotRef = useRef<LetterSnapshot | null>(null);
  const [letterUndoCount, setLetterUndoCount] = useState(0);
  const [letterRedoCount, setLetterRedoCount] = useState(0);
  const letterStateRef = useRef<LetterSnapshot>({
    balloons: letterBalloons,
    captions: letterCaptions,
    sfx: letterSfx,
  });
  letterStateRef.current = {
    balloons: letterBalloons,
    captions: letterCaptions,
    sfx: letterSfx,
  };

  const pushLetterUndoSnapshot = useCallback((explicitSnap?: LetterSnapshot) => {
    const snap = explicitSnap ?? structuredClone(letterStateRef.current);
    letterUndoStackRef.current = [...letterUndoStackRef.current.slice(-24), snap];
    letterRedoStackRef.current = [];
    setLetterUndoCount(letterUndoStackRef.current.length);
    setLetterRedoCount(0);
  }, []);

  const commitPendingDragUndoSnapshot = useCallback(() => {
    if (dragSnapshotRef.current) {
      pushLetterUndoSnapshot(dragSnapshotRef.current);
      dragSnapshotRef.current = null;
    }
  }, [pushLetterUndoSnapshot]);

  const handleLetterUndo = useCallback(() => {
    if (letterUndoStackRef.current.length === 0) return;
    const prevSnap = letterUndoStackRef.current.pop()!;
    letterRedoStackRef.current = [
      ...letterRedoStackRef.current.slice(-24),
      structuredClone(letterStateRef.current),
    ];
    setLetterBalloons(prevSnap.balloons);
    setLetterCaptions(prevSnap.captions);
    setLetterSfx(prevSnap.sfx);
    setLetterDirty(true);
    setLetterUndoCount(letterUndoStackRef.current.length);
    setLetterRedoCount(letterRedoStackRef.current.length);
    setLetterLiveAnnouncement("Undid lettering edit");
  }, []);

  const handleLetterRedo = useCallback(() => {
    if (letterRedoStackRef.current.length === 0) return;
    const nextSnap = letterRedoStackRef.current.pop()!;
    letterUndoStackRef.current = [
      ...letterUndoStackRef.current.slice(-24),
      structuredClone(letterStateRef.current),
    ];
    setLetterBalloons(nextSnap.balloons);
    setLetterCaptions(nextSnap.captions);
    setLetterSfx(nextSnap.sfx);
    setLetterDirty(true);
    setLetterUndoCount(letterUndoStackRef.current.length);
    setLetterRedoCount(letterRedoStackRef.current.length);
    setLetterLiveAnnouncement("Redid lettering edit");
  }, []);

  useEffect(() => {
    if (mode !== "letter") return;
    const onLetterUndoKeyDown = (e: KeyboardEvent) => {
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
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) {
          handleLetterRedo();
        } else {
          handleLetterUndo();
        }
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleLetterRedo();
      }
    };
    window.addEventListener("keydown", onLetterUndoKeyDown);
    return () => window.removeEventListener("keydown", onLetterUndoKeyDown);
  }, [mode, handleLetterUndo, handleLetterRedo]);

  useEffect(() => {
    if (mode !== "letter") {
      setLetterDirty(false);
      setLetterContext(null);
      setActiveLetterItem(null);
      dragRef.current = null;
      letterUndoStackRef.current = [];
      letterRedoStackRef.current = [];
      setLetterUndoCount(0);
      setLetterRedoCount(0);
    }
  }, [mode]);

  useEffect(() => {
    if (!activeSlot) {
      setLetterBalloons([]);
      setLetterCaptions([]);
      setLetterSfx([]);
      setLetterDirty(false);
      setLetterContext(null);
      setActiveLetterItem(null);
      letterKeyRef.current = "";
      letterUndoStackRef.current = [];
      letterRedoStackRef.current = [];
      setLetterUndoCount(0);
      setLetterRedoCount(0);
      return;
    }
    const key = `${page.page_number}:${resolvedSlotId}`;
    if (letterKeyRef.current !== key || !letterDirty) {
      setLetterBalloons(structuredClone(activeSlot.balloons));
      setLetterCaptions(structuredClone(activeSlot.captions));
      setLetterSfx(structuredClone(activeSlot.sfx));
      setLetterDirty(false);
      setLetterContext(null);
      setActiveLetterItem(null);
      letterKeyRef.current = key;
      letterUndoStackRef.current = [];
      letterRedoStackRef.current = [];
      setLetterUndoCount(0);
      setLetterRedoCount(0);
    }
  }, [page.page_number, resolvedSlotId, activeSlot, letterDirty]);

  // Mask mode state
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [maskTool, setMaskTool] = useState<"brush" | "erase">("brush");
  const [brushSize, setBrushSize] = useState(44);
  const [denoiseStrength, setDenoiseStrength] = useState(0.75);
  const [inpaintPrompt, setInpaintPrompt] = useState("");
  const [inpaintEngineId, setInpaintEngineId] = useState<string>("");
  const [activeMaskPixels, setActiveMaskPixels] = useState(0);
  const [inpainting, setInpainting] = useState(false);
  const [inpaintLockConfirm, setInpaintLockConfirm] = useState(false);
  const [pendingSlotSwitch, setPendingSlotSwitch] = useState<string | null>(null);
  const [maskOpacity, setMaskOpacity] = useState(0.55);
  const [maskUndoCount, setMaskUndoCount] = useState(0);
  const [maskRedoCount, setMaskRedoCount] = useState(0);
  const [maskHoverPt, setMaskHoverPt] = useState<{ xPct: number; yPct: number } | null>(null);
  const maskUndoStackRef = useRef<ImageData[]>([]);
  const maskRedoStackRef = useRef<ImageData[]>([]);

  // Mask 30ms multi-touch rejection refs
  const maskPointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const maskPreStrokeRef = useRef<ImageData | null>(null);
  const maskPendingPtsRef = useRef<Array<{ x: number; y: number }>>([]);
  const maskCommittedRef = useRef(false);
  const maskWasMultiTouchRef = useRef(false);
  const maskGraceTimerRef = useRef<number | null>(null);
  const maskLastPtRef = useRef<{ x: number; y: number } | null>(null);

  const activeRender = useMemo(() => {
    if (!activeSlot) return null;
    return (
      activeSlot.renders.find((r) => r.render_id === activeSlot.active_render_id) ??
      activeSlot.renders[activeSlot.renders.length - 1] ??
      null
    );
  }, [activeSlot]);

  const maskTargetW = align64(activeRender?.width ?? activeSlotMeta?.native_size[0] ?? 768);
  const maskTargetH = align64(activeRender?.height ?? activeSlotMeta?.native_size[1] ?? 768);

  const maskInitKeyRef = useRef<string>("");

  useEffect(() => {
    if (!activeSlot) {
      maskInitKeyRef.current = "";
      return;
    }
    if (mode !== "mask") {
      maskInitKeyRef.current = "";
    }
    const key = `${page.page_number}:${resolvedSlotId}`;
    if (mode !== "mask" || maskInitKeyRef.current !== key) {
      const joined = activeSlot.chunks.filter((c) => c.trim()).join(", ");
      setInpaintPrompt(joined || "clean anatomical details, sharp linework");
      setInpaintEngineId(activeSlot.engine_id || defaultImageEngineId || "blueprint-local");
      if (mode === "mask") {
        maskInitKeyRef.current = key;
      }
    }
    // Intentionally omit `activeSlot` object identity so SSE refreshes do not clobber Mask edits.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page.page_number, resolvedSlotId, activeSlot?.slot_id, defaultImageEngineId, mode]);

  // Reset mask buffer when switching page/slot or entering Mask mode
  useEffect(() => {
    setInpaintLockConfirm(false);
    maskUndoStackRef.current = [];
    maskRedoStackRef.current = [];
    setMaskUndoCount(0);
    setMaskRedoCount(0);
    setMaskHoverPt(null);
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setActiveMaskPixels(0);
  }, [page.page_number, resolvedSlotId, maskTargetW, maskTargetH, mode]);

  // Measure viewport cleanly with useLayoutEffect + ResizeObserver so 1280:1816 fits with zero overflow
  const measureStageSize = useCallback(() => {
    const el = viewportRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const cs =
      typeof window !== "undefined" && typeof window.getComputedStyle === "function"
        ? window.getComputedStyle(el)
        : null;
    const padX =
      (parseFloat(cs?.paddingLeft || "0") || 0) +
      (parseFloat(cs?.paddingRight || "0") || 0);
    const padY =
      (parseFloat(cs?.paddingTop || "0") || 0) +
      (parseFloat(cs?.paddingBottom || "0") || 0);
    const pad = 8;
    const availW = Math.max(120, rect.width - padX - pad);
    const availH = Math.max(160, rect.height - padY - pad);
    const ratio = B5_WIDTH / B5_HEIGHT;
    let w = availW;
    let h = w / ratio;
    if (h > availH) {
      h = availH;
      w = h * ratio;
    }
    setStageSize({ w: Math.floor(w), h: Math.floor(h) });
  }, []);

  useLayoutEffect(() => {
    measureStageSize();
  }, [mode, measureStageSize]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    measureStageSize();
    const ro = new ResizeObserver(measureStageSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [mode, measureStageSize]);

  const clampPan = useCallback(
    (px: number, py: number, z: number) => {
      if (z <= 1.02) return { x: 0, y: 0 };
      const maxX = ((z - 1) * stageSize.w) / 2 + 40;
      const maxY = ((z - 1) * stageSize.h) / 2 + 40;
      return { x: clamp(px, -maxX, maxX), y: clamp(py, -maxY, maxY) };
    },
    [stageSize]
  );

  const clearLongPress = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  };

  // Hit test a B5 coordinate against slots (insets checked first!)
  const hitTestSlot = (clientX: number, clientY: number): string | null => {
    const stageEl = document.getElementById("b5-stage-surface");
    if (!stageEl) return null;
    const rect = stageEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const bx = ((clientX - rect.left) / rect.width) * B5_WIDTH;
    const by = ((clientY - rect.top) / rect.height) * B5_HEIGHT;
    const ordered = [...slotMetaList].reverse();
    for (const meta of ordered) {
      const [x0, y0, x1, y1] = meta.bbox;
      if (bx >= x0 && bx <= x1 && by >= y0 && by <= y1) {
        return meta.slot_id;
      }
    }
    return null;
  };

  // Stage pointer handlers (View + general pinch/pan)
  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (mode === "mask") return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      clearLongPress();
      dragRef.current = null;
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      pinchStartRef.current = {
        dist,
        zoom: zoomRef.current,
        midX: (pts[0].x + pts[1].x) / 2,
        midY: (pts[0].y + pts[1].y) / 2,
        panX: panRef.current.x,
        panY: panRef.current.y,
      };
      gestureStartRef.current = null;
      return;
    }

    if (pointersRef.current.size === 1) {
      const slotId = hitTestSlot(e.clientX, e.clientY);
      longPressFiredRef.current = false;
      gestureStartRef.current = {
        x: e.clientX,
        y: e.clientY,
        panX: panRef.current.x,
        panY: panRef.current.y,
        time: Date.now(),
        slotId,
        moved: false,
      };

      if (mode === "view" && slotId) {
        clearLongPress();
        longPressTimerRef.current = window.setTimeout(() => {
          longPressTimerRef.current = null;
          if (
            gestureStartRef.current &&
            !gestureStartRef.current.moved &&
            pointersRef.current.size === 1
          ) {
            longPressFiredRef.current = true;
            void onToggleSlotLock(page.page_number, slotId);
          }
        }, 450);
      }
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (mode === "mask") return;
    if (pointersRef.current.has(e.pointerId)) {
      pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      const midX = (pts[0].x + pts[1].x) / 2;
      const midY = (pts[0].y + pts[1].y) / 2;
      const nextZoom = clamp(
        pinchStartRef.current.zoom * (dist / pinchStartRef.current.dist),
        1,
        4
      );
      const dx = midX - pinchStartRef.current.midX;
      const dy = midY - pinchStartRef.current.midY;
      setZoom(nextZoom);
      setPan(clampPan(pinchStartRef.current.panX + dx, pinchStartRef.current.panY + dy, nextZoom));
      return;
    }

    const start = gestureStartRef.current;
    if (!start || pointersRef.current.size !== 1) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (Math.hypot(dx, dy) >= 8) {
      start.moved = true;
      clearLongPress();
      if (zoomRef.current > 1.05) {
        setPan(clampPan(start.panX + dx, start.panY + dy, zoomRef.current));
      }
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (mode === "mask") return;
    clearLongPress();
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }

    const start = gestureStartRef.current;
    gestureStartRef.current = null;
    if (!start || longPressFiredRef.current) return;

    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    const dist = Math.hypot(dx, dy);

    // Horizontal swipe at 1x switches page
    if (
      mode === "view" &&
      zoomRef.current <= 1.05 &&
      Math.abs(dx) >= 60 &&
      Math.abs(dx) > Math.abs(dy) * 1.4
    ) {
      onSwipePage(dx < 0 ? 1 : -1);
      return;
    }

    // Tap
    if (dist < 8) {
      const now = Date.now();
      const dt = now - lastTapRef.current.time;
      const tapDist = Math.hypot(e.clientX - lastTapRef.current.x, e.clientY - lastTapRef.current.y);

      if (dt < 260 && tapDist < 18 && !start.slotId) {
        // Double tap on empty canvas toggles 1x <-> 2x
        lastTapRef.current = { time: 0, x: 0, y: 0 };
        const nextZoom = zoomRef.current > 1.2 ? 1 : 2;
        setZoom(nextZoom);
        if (nextZoom === 1) setPan({ x: 0, y: 0 });
        return;
      }

      lastTapRef.current = { time: now, x: e.clientX, y: e.clientY };

      if (start.slotId) {
        if (mode === "view") {
          onSelectSlot(start.slotId, { openSheet: true });
        } else if (mode === "letter" && start.slotId !== resolvedSlotId) {
          onSelectSlot(start.slotId, { openSheet: false });
        }
      }
    }
  };

  // ---------------- LETTER MODE DRAGGING ----------------
  const eyeBands = useMemo(
    () => getEyeBands(activeRender?.qa_report),
    [activeRender]
  );

  const checkRectEyeWarning = (rect: NormRect): boolean =>
    eyeBands.some((band) => rectsIntersect(rect, band));

  const checkPointEyeWarning = (pt: NormPoint): boolean => {
    const box: NormRect = [
      clamp(pt[0] - 0.05, 0, 1),
      clamp(pt[1] - 0.05, 0, 1),
      clamp(pt[0] + 0.05, 0, 1),
      clamp(pt[1] + 0.05, 0, 1),
    ];
    return checkRectEyeWarning(box);
  };

  const activeEyeWarning = useMemo(() => {
    if (eyeBands.length === 0) return false;
    for (let i = 0; i < letterBalloons.length; i++) {
      const b = letterBalloons[i];
      const rect = b.coords ?? defaultBalloonRect(i, b.position);
      if (checkRectEyeWarning(rect)) return true;
    }
    for (let i = 0; i < letterCaptions.length; i++) {
      const c = letterCaptions[i];
      const rect = c.coords ?? defaultCaptionRect(i, c.position);
      if (checkRectEyeWarning(rect)) return true;
    }
    for (let i = 0; i < letterSfx.length; i++) {
      const s = letterSfx[i];
      const pt = s.coords ?? defaultSfxPoint(i);
      if (checkPointEyeWarning(pt)) return true;
    }
    return false;
  }, [eyeBands, letterBalloons, letterCaptions, letterSfx]);

  const letterObstacles = useMemo(() => {
    const out: NormRect[] = [...eyeBands];
    const fb = activeRender?.qa_report?.face_bbox;
    if (fb && !eyeBands.some((b) => rectsIntersect(b, fb))) {
      out.push(fb);
    }
    return out;
  }, [eyeBands, activeRender]);

  const handleAutoAvoidFaces = () => {
    if (letterObstacles.length === 0) return;
    const combined: Array<{ id: string; rect: NormRect }> = [
      ...letterBalloons.map((b, idx) => ({
        id: `b:${b.id}`,
        rect: b.coords ?? defaultBalloonRect(idx, b.position),
      })),
      ...letterCaptions.map((c, idx) => ({
        id: `c:${c.id}`,
        rect: c.coords ?? defaultCaptionRect(idx, c.position),
      })),
    ];
    if (combined.length === 0) return;
    const solved = autoAvoidRectsForFaces(combined, letterObstacles);
    if (solved.some((s) => s.moved)) {
      pushLetterUndoSnapshot();
    }
    const byKey = new Map(solved.map((s) => [s.id, s]));
    let anyMoved = false;
    setLetterBalloons((prev) =>
      prev.map((b) => {
        const res = byKey.get(`b:${b.id}`);
        if (!res) return b;
        if (res.moved) anyMoved = true;
        return { ...b, coords: res.rect, lock_coords: true };
      })
    );
    setLetterCaptions((prev) =>
      prev.map((c) => {
        const res = byKey.get(`c:${c.id}`);
        if (!res) return c;
        if (res.moved) anyMoved = true;
        return { ...c, coords: res.rect, lock_coords: true };
      })
    );
    if (anyMoved || solved.some((s) => s.moved)) {
      setLetterDirty(true);
    }
  };

  const registerLetterPointerDown = (e: React.PointerEvent<HTMLElement>): boolean => {
    if (e.pointerType === "mouse" && e.button !== 0) {
      return false;
    }
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointersRef.current.size >= 2) {
      dragRef.current = null;
      if (letterLongPressRef.current !== null) {
        window.clearTimeout(letterLongPressRef.current);
        letterLongPressRef.current = null;
      }
      if (pointersRef.current.size === 2) {
        const pts = Array.from(pointersRef.current.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
        pinchStartRef.current = {
          dist,
          zoom: zoomRef.current,
          midX: (pts[0].x + pts[1].x) / 2,
          midY: (pts[0].y + pts[1].y) / 2,
          panX: panRef.current.x,
          panY: panRef.current.y,
        };
      }
      return false;
    }
    return true;
  };

  const handleLetterPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (pointersRef.current.has(e.pointerId)) {
      pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (pointersRef.current.size >= 2) {
      dragRef.current = null;
      if (letterLongPressRef.current !== null) {
        window.clearTimeout(letterLongPressRef.current);
        letterLongPressRef.current = null;
      }
      return;
    }
    const drag = dragRef.current;
    if (!drag || !activeSlotMeta) return;
    e.stopPropagation();

    const slotPxW =
      ((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * stageSize.w * zoom;
    const slotPxH =
      ((activeSlotMeta.bbox[3] - activeSlotMeta.bbox[1]) / B5_HEIGHT) * stageSize.h * zoom;
    if (slotPxW <= 0 || slotPxH <= 0) return;

    const dxNorm = (e.clientX - drag.startClient[0]) / slotPxW;
    const dyNorm = (e.clientY - drag.startClient[1]) / slotPxH;
    if (!Number.isFinite(dxNorm) || !Number.isFinite(dyNorm)) return;
    if (Math.hypot(e.clientX - drag.startClient[0], e.clientY - drag.startClient[1]) > 5) {
      if (letterLongPressRef.current !== null) {
        window.clearTimeout(letterLongPressRef.current);
        letterLongPressRef.current = null;
      }
    }

    if (drag.kind === "balloon") {
      commitPendingDragUndoSnapshot();
      const next = clampNormRect([
        drag.startNorm[0] + dxNorm,
        drag.startNorm[1] + dyNorm,
        drag.startNorm[2] + dxNorm,
        drag.startNorm[3] + dyNorm,
      ]);
      setLetterDirty(true);
      setLetterBalloons((prev) =>
        prev.map((b) => (b.id === drag.id ? { ...b, coords: next, lock_coords: true } : b))
      );
    } else if (drag.kind === "balloon-resize") {
      commitPendingDragUndoSnapshot();
      const next = resizeNormRect(drag.startNorm, drag.corner, dxNorm, dyNorm, 0.12, 0.08);
      setLetterDirty(true);
      setLetterBalloons((prev) =>
        prev.map((b) => (b.id === drag.id ? { ...b, coords: next, lock_coords: true } : b))
      );
    } else if (drag.kind === "caption") {
      commitPendingDragUndoSnapshot();
      const next = clampNormRect([
        drag.startNorm[0] + dxNorm,
        drag.startNorm[1] + dyNorm,
        drag.startNorm[2] + dxNorm,
        drag.startNorm[3] + dyNorm,
      ]);
      setLetterDirty(true);
      setLetterCaptions((prev) =>
        prev.map((c) => (c.id === drag.id ? { ...c, coords: next, lock_coords: true } : c))
      );
    } else if (drag.kind === "caption-resize") {
      commitPendingDragUndoSnapshot();
      const next = resizeNormRect(drag.startNorm, drag.corner, dxNorm, dyNorm, 0.14, 0.06);
      setLetterDirty(true);
      setLetterCaptions((prev) =>
        prev.map((c) => (c.id === drag.id ? { ...c, coords: next, lock_coords: true } : c))
      );
    } else if (drag.kind === "tail") {
      commitPendingDragUndoSnapshot();
      const box = e.currentTarget.getBoundingClientRect();
      if (box.width <= 0 || box.height <= 0) return;
      const nx = (e.clientX - box.left) / box.width;
      const ny = (e.clientY - box.top) / box.height;
      if (!Number.isFinite(nx) || !Number.isFinite(ny)) return;
      const nextPt = clampNormPoint([nx, ny]);
      setLetterDirty(true);
      setLetterBalloons((prev) =>
        prev.map((b) => (b.id === drag.id ? { ...b, tail_target: nextPt } : b))
      );
    } else if (drag.kind === "sfx") {
      commitPendingDragUndoSnapshot();
      const nextPt = clampNormPoint([
        drag.startPoint[0] + dxNorm,
        drag.startPoint[1] + dyNorm,
      ]);
      setLetterDirty(true);
      setLetterSfx((prev) =>
        prev.map((s) => (s.id === drag.id ? { ...s, coords: nextPt } : s))
      );
    }
  };

  const handleLetterPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    dragRef.current = null;
    dragSnapshotRef.current = null;
    if (letterLongPressRef.current !== null) {
      window.clearTimeout(letterLongPressRef.current);
      letterLongPressRef.current = null;
    }
  };

  const handleLetterDone = async () => {
    setLetterSaving(true);
    try {
      await onCommitLettering(page.page_number, resolvedSlotId, {
        balloons: letterBalloons,
        captions: letterCaptions,
        sfx: letterSfx,
      });
      setLetterDirty(false);
      onExitLetterMode();
    } finally {
      setLetterSaving(false);
    }
  };

  const handleAddLetterBalloon = () => {
    pushLetterUndoSnapshot();
    const idx = letterBalloons.length;
    const rect = defaultBalloonRect(idx, "auto");
    const id = `bal_${Date.now().toString(36)}_${idx}`;
    const nextItem: Balloon = {
      id,
      speaker: "Character",
      text: "New dialogue...",
      style: "speech",
      position: "auto",
      coords: rect,
      lock_coords: true,
      tail_target: [clamp((rect[0] + rect[2]) / 2, 0.1, 0.9), clamp(rect[3] + 0.08, 0.1, 0.95)],
      linked_to: null,
    };
    setLetterDirty(true);
    setLetterBalloons((prev) => [...prev, nextItem]);
    setActiveLetterItem({ kind: "balloon", id });
    setLetterLiveAnnouncement("Added new speech balloon");
  };

  const handleAddLetterCaption = () => {
    pushLetterUndoSnapshot();
    const idx = letterCaptions.length;
    const rect = defaultCaptionRect(idx, "bottom");
    const id = `cap_${Date.now().toString(36)}_${idx}`;
    const nextItem: Caption = {
      id,
      text: "NARRATION...",
      position: "bottom",
      coords: rect,
      lock_coords: true,
    };
    setLetterDirty(true);
    setLetterCaptions((prev) => [...prev, nextItem]);
    setActiveLetterItem({ kind: "caption", id });
    setLetterLiveAnnouncement("Added new caption box");
  };

  const handleAddLetterSfx = () => {
    pushLetterUndoSnapshot();
    const idx = letterSfx.length;
    const pt = defaultSfxPoint(idx);
    const id = `sfx_${Date.now().toString(36)}_${idx}`;
    const nextItem: SfxItem = {
      id,
      text: "WHOOSH!",
      position: "auto",
      coords: pt,
      color: "#fd79a8",
      outline_color: "#10131a",
      sfx_style: "auto",
      curve: 0,
    };
    setLetterDirty(true);
    setLetterSfx((prev) => [...prev, nextItem]);
    setActiveLetterItem({ kind: "sfx", id });
    setLetterLiveAnnouncement("Added new sound effect");
  };

  const handleLetterKeyNudge = (
    e: React.KeyboardEvent,
    kind: "balloon" | "caption" | "sfx",
    id: string,
    index: number
  ) => {
    const step = e.shiftKey ? 0.01 : 0.03;
    let dx = 0;
    let dy = 0;
    let dirLabel = "";
    if (e.key === "ArrowLeft") {
      dx = -step;
      dirLabel = "left";
    } else if (e.key === "ArrowRight") {
      dx = step;
      dirLabel = "right";
    } else if (e.key === "ArrowUp") {
      dy = -step;
      dirLabel = "up";
    } else if (e.key === "ArrowDown") {
      dy = step;
      dirLabel = "down";
    } else {
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    pushLetterUndoSnapshot();
    setLetterDirty(true);
    if (kind === "balloon") {
      setLetterBalloons((prev) =>
        prev.map((b) => {
          if (b.id !== id) return b;
          const base = b.coords ?? defaultBalloonRect(index, b.position);
          return { ...b, coords: nudgeNormRect(base, dx, dy), lock_coords: true };
        })
      );
      setLetterLiveAnnouncement(`Balloon moved ${dirLabel}`);
    } else if (kind === "caption") {
      setLetterCaptions((prev) =>
        prev.map((c) => {
          if (c.id !== id) return c;
          const base = c.coords ?? defaultCaptionRect(index, c.position);
          return { ...c, coords: nudgeNormRect(base, dx, dy), lock_coords: true };
        })
      );
      setLetterLiveAnnouncement(`Caption moved ${dirLabel}`);
    } else {
      setLetterSfx((prev) =>
        prev.map((s) => {
          if (s.id !== id) return s;
          const base = s.coords ?? defaultSfxPoint(index);
          return { ...s, coords: nudgeNormPoint(base, dx, dy) };
        })
      );
      setLetterLiveAnnouncement(`SFX moved ${dirLabel}`);
    }
  };

  const selectedBalloon =
    activeLetterItem?.kind === "balloon"
      ? letterBalloons.find((b) => b.id === activeLetterItem.id) ?? null
      : null;
  const selectedCaption =
    activeLetterItem?.kind === "caption"
      ? letterCaptions.find((c) => c.id === activeLetterItem.id) ?? null
      : null;
  const selectedSfx =
    activeLetterItem?.kind === "sfx"
      ? letterSfx.find((s) => s.id === activeLetterItem.id) ?? null
      : null;

  // ---------------- MASK MODE PAINTING (30ms MULTI-TOUCH REJECT) ----------------
  const paintStrokePoints = useCallback(
    (pts: Array<{ x: number; y: number }>, tool: "brush" | "erase", size: number) => {
      const canvas = maskCanvasRef.current;
      if (!canvas || pts.length === 0) return;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return;

      ctx.save();
      ctx.globalCompositeOperation = tool === "erase" ? "destination-out" : "source-over";
      ctx.strokeStyle = "#E5484D";
      ctx.fillStyle = "#E5484D";
      ctx.lineWidth = size;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      if (pts.length === 1) {
        ctx.beginPath();
        ctx.arc(pts[0].x, pts[0].y, size / 2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) {
          ctx.lineTo(pts[i].x, pts[i].y);
        }
        ctx.stroke();
      }
      ctx.restore();
    },
    []
  );

  const recountMask = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    setActiveMaskPixels(countActiveMaskPixels(ctx, canvas.width, canvas.height));
  }, []);

  const pushMaskUndoSnapshot = useCallback((snapshot: ImageData | null) => {
    if (!snapshot) return;
    maskUndoStackRef.current = [...maskUndoStackRef.current.slice(-19), snapshot];
    maskRedoStackRef.current = [];
    setMaskUndoCount(maskUndoStackRef.current.length);
    setMaskRedoCount(0);
  }, []);

  const handleMaskUndo = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas || maskUndoStackRef.current.length === 0) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const prev = maskUndoStackRef.current.pop()!;
    maskRedoStackRef.current = [...maskRedoStackRef.current.slice(-19), current];
    ctx.putImageData(prev, 0, 0);
    setMaskUndoCount(maskUndoStackRef.current.length);
    setMaskRedoCount(maskRedoStackRef.current.length);
    recountMask();
  }, [recountMask]);

  const handleMaskRedo = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas || maskRedoStackRef.current.length === 0) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const next = maskRedoStackRef.current.pop()!;
    maskUndoStackRef.current = [...maskUndoStackRef.current.slice(-19), current];
    ctx.putImageData(next, 0, 0);
    setMaskUndoCount(maskUndoStackRef.current.length);
    setMaskRedoCount(maskRedoStackRef.current.length);
    recountMask();
  }, [recountMask]);

  const handleInvertMask = useCallback(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const snapshot = ctx.getImageData(0, 0, canvas.width, canvas.height);
    pushMaskUndoSnapshot(snapshot);
    const working = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const nextCount = invertMaskImageData(working);
    ctx.putImageData(working, 0, 0);
    setActiveMaskPixels(nextCount);
  }, [pushMaskUndoSnapshot]);

  useEffect(() => {
    setToolbarDismissed(false);
  }, [activeSlotId, page.page_number]);

  useEffect(() => {
    return () => {
      if (longPressTimerRef.current !== null) {
        window.clearTimeout(longPressTimerRef.current);
        longPressTimerRef.current = null;
      }
      if (letterLongPressRef.current !== null) {
        window.clearTimeout(letterLongPressRef.current);
        letterLongPressRef.current = null;
      }
      if (maskGraceTimerRef.current !== null) {
        window.clearTimeout(maskGraceTimerRef.current);
        maskGraceTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (mode !== "letter" && letterLongPressRef.current !== null) {
      window.clearTimeout(letterLongPressRef.current);
      letterLongPressRef.current = null;
    }
    if (mode !== "mask" && maskGraceTimerRef.current !== null) {
      window.clearTimeout(maskGraceTimerRef.current);
      maskGraceTimerRef.current = null;
    }
  }, [mode]);

  useEffect(() => {
    if (mode !== "view") return;
    const onViewKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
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
      setToolbarDismissed(true);
    };
    window.addEventListener("keydown", onViewKeyDown);
    return () => window.removeEventListener("keydown", onViewKeyDown);
  }, [mode]);

  useEffect(() => {
    if (mode !== "mask") return;
    const onKeyDown = (e: KeyboardEvent) => {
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
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) {
          handleMaskRedo();
        } else {
          handleMaskUndo();
        }
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        handleMaskRedo();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mode, handleMaskUndo, handleMaskRedo]);

  const toCanvasCoords = (clientX: number, clientY: number): { x: number; y: number } => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    const x = ((clientX - rect.left) / rect.width) * canvas.width;
    const y = ((clientY - rect.top) / rect.height) * canvas.height;
    return { x, y };
  };

  const cancelMaskGraceAndRestore = () => {
    if (maskGraceTimerRef.current !== null) {
      window.clearTimeout(maskGraceTimerRef.current);
      maskGraceTimerRef.current = null;
    }
    const canvas = maskCanvasRef.current;
    if (canvas && maskPreStrokeRef.current) {
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (ctx) {
        ctx.putImageData(maskPreStrokeRef.current, 0, 0);
        setActiveMaskPixels(countActiveMaskPixels(ctx, canvas.width, canvas.height));
      }
    }
    maskPendingPtsRef.current = [];
    maskCommittedRef.current = false;
    maskLastPtRef.current = null;
  };

  const handleMaskPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic pointer events may not have active OS pointer capture
    }
    maskPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (maskPointersRef.current.size >= 2) {
      maskWasMultiTouchRef.current = true;
      if (!maskCommittedRef.current) {
        cancelMaskGraceAndRestore();
      }
      const pts = Array.from(maskPointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      pinchStartRef.current = {
        dist,
        zoom: zoomRef.current,
        midX: (pts[0].x + pts[1].x) / 2,
        midY: (pts[0].y + pts[1].y) / 2,
        panX: panRef.current.x,
        panY: panRef.current.y,
      };
      return;
    }

    maskWasMultiTouchRef.current = false;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    maskPreStrokeRef.current = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const pt = toCanvasCoords(e.clientX, e.clientY);
    maskPendingPtsRef.current = [pt];
    maskLastPtRef.current = pt;
    maskCommittedRef.current = false;

    if (maskGraceTimerRef.current !== null) {
      window.clearTimeout(maskGraceTimerRef.current);
    }
    maskGraceTimerRef.current = window.setTimeout(() => {
      maskGraceTimerRef.current = null;
      if (maskPointersRef.current.size === 1 && !maskWasMultiTouchRef.current) {
        maskCommittedRef.current = true;
        pushMaskUndoSnapshot(maskPreStrokeRef.current);
        paintStrokePoints(maskPendingPtsRef.current, maskTool, brushSize);
        maskPendingPtsRef.current = [];
        recountMask();
      }
    }, 30);
  };

  const handleMaskPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    if (maskPointersRef.current.has(e.pointerId)) {
      maskPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (maskPointersRef.current.size >= 2 && pinchStartRef.current) {
      const pts = Array.from(maskPointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      const midX = (pts[0].x + pts[1].x) / 2;
      const midY = (pts[0].y + pts[1].y) / 2;
      const nextZoom = clamp(
        pinchStartRef.current.zoom * (dist / pinchStartRef.current.dist),
        1,
        4
      );
      const dx = midX - pinchStartRef.current.midX;
      const dy = midY - pinchStartRef.current.midY;
      setZoom(nextZoom);
      setPan(clampPan(pinchStartRef.current.panX + dx, pinchStartRef.current.panY + dy, nextZoom));
      return;
    }

    const canvas = maskCanvasRef.current;
    if (canvas) {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setMaskHoverPt({
          xPct: clamp(((e.clientX - rect.left) / rect.width) * 100, 0, 100),
          yPct: clamp(((e.clientY - rect.top) / rect.height) * 100, 0, 100),
        });
      }
    }
    if (maskPointersRef.current.size !== 1 || maskWasMultiTouchRef.current) return;
    const pt = toCanvasCoords(e.clientX, e.clientY);
    if (!maskCommittedRef.current) {
      maskPendingPtsRef.current.push(pt);
      maskLastPtRef.current = pt;
      return;
    }
    const prev = maskLastPtRef.current ?? pt;
    paintStrokePoints([prev, pt], maskTool, brushSize);
    maskLastPtRef.current = pt;
    recountMask();
  };

  const handleMaskPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    const hadSingle = maskPointersRef.current.size === 1;
    maskPointersRef.current.delete(e.pointerId);
    if (maskPointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }

    if (
      !maskCommittedRef.current &&
      !maskWasMultiTouchRef.current &&
      hadSingle &&
      maskPendingPtsRef.current.length > 0
    ) {
      if (maskGraceTimerRef.current !== null) {
        window.clearTimeout(maskGraceTimerRef.current);
        maskGraceTimerRef.current = null;
      }
      maskCommittedRef.current = true;
      pushMaskUndoSnapshot(maskPreStrokeRef.current);
      paintStrokePoints(maskPendingPtsRef.current, maskTool, brushSize);
      maskPendingPtsRef.current = [];
      recountMask();
    }
    if (maskPointersRef.current.size === 0) {
      maskWasMultiTouchRef.current = false;
    }
    maskLastPtRef.current = null;
  };

  const handleMaskPointerCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    maskPointersRef.current.delete(e.pointerId);
    if (maskPointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    if (!maskCommittedRef.current) {
      cancelMaskGraceAndRestore();
    }
    if (maskPointersRef.current.size === 0) {
      maskWasMultiTouchRef.current = false;
    }
    maskLastPtRef.current = null;
  };

  const handleClearMask = () => {
    setInpaintLockConfirm(false);
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    if (activeMaskPixels > 0) {
      pushMaskUndoSnapshot(ctx.getImageData(0, 0, canvas.width, canvas.height));
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setActiveMaskPixels(0);
  };

  const handleApplyInpaint = async (overrideLocked = false) => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const { base64, activePixels } = exportAlphaMaskPngBase64(canvas);
    setActiveMaskPixels(activePixels);
    if (activePixels < 100) return;

    const isLocked = Boolean(activeSlot?.locked || activeSlot?.approval_state === "approved");
    if (isLocked && !overrideLocked) {
      setInpaintLockConfirm(true);
      return;
    }

    setInpaintLockConfirm(false);
    setInpainting(true);
    try {
      await onSubmitInpaint(page.page_number, resolvedSlotId, {
        mask_b64: base64,
        prompt: inpaintPrompt,
        negative_prompt: activeSlot?.negative_prompt ?? "",
        strength: denoiseStrength,
        engine_id: inpaintEngineId || null,
        override_locked: overrideLocked,
      });
    } finally {
      setInpainting(false);
    }
  };

  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const compositeUrl = page.composite_path
    ? projectFileUrl(slug, page.composite_path, cacheBust)
    : "";

  return (
    <div className="flex-1 min-h-0 flex flex-col relative overflow-hidden">
      {/* Mode Context Bar (Letter or Mask) */}
      {mode === "letter" && (
        <div
          data-testid="letter-mode-bar"
          className="px-2 py-1.5 bg-[#12141A] border-b border-white/[0.08] space-y-1.5 shrink-0 z-20"
        >
          <div className="sr-only" aria-live="polite">
            {letterLiveAnnouncement}
          </div>
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
              <span className="px-2 py-1 rounded bg-[#181B22] border border-white/[0.08] text-[11px] font-mono font-semibold text-[#E6E8EC]">
                Letter · {resolvedSlotId.toUpperCase()}
              </span>
              <button
                type="button"
                data-testid="letter-add-balloon-btn"
                onClick={handleAddLetterBalloon}
                className="min-h-[40px] sm:min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3 text-[#E5484D]" />
                <span>Balloon</span>
              </button>
              <button
                type="button"
                data-testid="letter-add-caption-btn"
                onClick={handleAddLetterCaption}
                className="min-h-[40px] sm:min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3 text-[#00CEC9]" />
                <span>Caption</span>
              </button>
              <button
                type="button"
                data-testid="letter-add-sfx-btn"
                onClick={handleAddLetterSfx}
                className="min-h-[40px] sm:min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3 text-pink-400" />
                <span>SFX</span>
              </button>
              <button
                type="button"
                data-testid="letter-tool-undo"
                aria-label="Undo lettering edit"
                disabled={letterUndoCount === 0}
                onClick={handleLetterUndo}
                title="Undo lettering edit (Ctrl/Cmd+Z)"
                className="min-h-[40px] sm:min-h-[36px] min-w-[36px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] flex items-center justify-center cursor-pointer disabled:opacity-35"
              >
                <Undo2 className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                data-testid="letter-tool-redo"
                aria-label="Redo lettering edit"
                disabled={letterRedoCount === 0}
                onClick={handleLetterRedo}
                title="Redo lettering edit (Ctrl/Cmd+Shift+Z)"
                className="min-h-[40px] sm:min-h-[36px] min-w-[36px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] flex items-center justify-center cursor-pointer disabled:opacity-35"
              >
                <Redo2 className="w-3.5 h-3.5" />
              </button>
              {activeEyeWarning && (
                <span
                  data-testid="eye-clearance-warning"
                  className="px-2 py-1 rounded bg-[#E5484D]/20 border border-[#E5484D] text-[11px] font-semibold text-[#E5484D] flex items-center gap-1 truncate"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  <span>Eye clearance warning</span>
                </span>
              )}
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                disabled={
                  letterSaving ||
                  letterObstacles.length === 0 ||
                  (letterBalloons.length === 0 && letterCaptions.length === 0)
                }
                data-testid="letter-auto-avoid-btn"
                onClick={handleAutoAvoidFaces}
                title={
                  letterObstacles.length === 0
                    ? "No detected face/eye band on this render"
                    : "Move overlapping balloons & captions clear of faces"
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1E222B] border border-white/[0.12] text-[#E6E8EC] text-xs font-medium flex items-center gap-1.5 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Sparkles className="w-3.5 h-3.5 text-[#00CEC9]" />
                <span>Auto-Avoid Faces</span>
              </button>
              <button
                type="button"
                disabled={letterSaving}
                data-testid="letter-done-btn"
                onClick={() => void handleLetterDone()}
                className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer shrink-0 disabled:opacity-50"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{letterSaving ? "Saving..." : "Done"}</span>
              </button>
            </div>
          </div>

          {/* Inline Selected Lettering Inspector Strip */}
          {(selectedBalloon || selectedCaption || selectedSfx) && (
            <div
              data-testid="letter-inline-inspector"
              className="flex items-center gap-1.5 flex-wrap pt-1 border-t border-white/[0.06]"
            >
              {selectedBalloon && (
                <>
                  <input
                    type="text"
                    data-testid="letter-inline-speaker"
                    aria-label="Balloon speaker"
                    value={selectedBalloon.speaker}
                    onChange={(e) => {
                      const val = e.target.value;
                      setLetterDirty(true);
                      setLetterBalloons((prev) =>
                        prev.map((b) => (b.id === selectedBalloon.id ? { ...b, speaker: val } : b))
                      );
                    }}
                    placeholder="Speaker"
                    className="w-24 min-h-[40px] sm:min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  />
                  <input
                    type="text"
                    data-testid="letter-inline-text"
                    aria-label="Balloon dialogue text"
                    value={selectedBalloon.text}
                    onChange={(e) => {
                      const val = e.target.value;
                      setLetterDirty(true);
                      setLetterBalloons((prev) =>
                        prev.map((b) => (b.id === selectedBalloon.id ? { ...b, text: val } : b))
                      );
                    }}
                    placeholder="Dialogue text..."
                    className="flex-1 min-w-[140px] min-h-[40px] sm:min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  />
                  <select
                    data-testid="letter-inline-style"
                    aria-label="Balloon style"
                    value={selectedBalloon.style || "speech"}
                    onChange={(e) => {
                      const st = e.target.value as BalloonStyle;
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterBalloons((prev) =>
                        prev.map((b) => (b.id === selectedBalloon.id ? { ...b, style: st } : b))
                      );
                    }}
                    className="min-h-[40px] sm:min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  >
                    <option value="speech">Speech</option>
                    <option value="thought">Thought</option>
                    <option value="shout">Shout</option>
                    <option value="whisper">Whisper</option>
                  </select>
                  {letterBalloons.length >= 2 && (
                    <label className="flex items-center gap-1 text-[10px] text-[#8C93A3]">
                      <Link2 className="w-3 h-3 text-[#00CEC9]" />
                      <select
                        data-testid="letter-inline-link"
                        aria-label="Link balloon to another balloon"
                        value={selectedBalloon.linked_to ?? ""}
                        onChange={(e) => {
                          const targetId = e.target.value || null;
                          pushLetterUndoSnapshot();
                          setLetterDirty(true);
                          setLetterBalloons((prev) => {
                            const targetBal = targetId
                              ? prev.find((other) => other.id === targetId) ?? null
                              : null;
                            const sameSpeaker =
                              Boolean(targetBal) &&
                              targetBal!.speaker.trim().toLowerCase() ===
                                selectedBalloon.speaker.trim().toLowerCase();
                            return prev.map((b) =>
                              b.id === selectedBalloon.id
                                ? {
                                    ...b,
                                    linked_to: targetId,
                                    // Clear default redundant tail on same-speaker linked secondary balloon
                                    tail_target: sameSpeaker ? null : b.tail_target,
                                  }
                                : b
                            );
                          });
                          setLetterLiveAnnouncement(
                            targetId ? "Linked double balloon bridge" : "Unlinked balloon bridge"
                          );
                        }}
                        className="min-h-[40px] sm:min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                      >
                        <option value="">No link</option>
                        {letterBalloons
                          .map((other, oIdx) => ({ other, num: oIdx + 1 }))
                          .filter(({ other }) => other.id !== selectedBalloon.id)
                          .map(({ other, num }) => (
                            <option key={other.id} value={other.id}>
                              Link → #{num} {other.speaker}
                            </option>
                          ))}
                      </select>
                    </label>
                  )}
                  <button
                    type="button"
                    data-testid="letter-inline-reset-auto"
                    aria-label="Reset balloon position to auto"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterBalloons((prev) =>
                        prev.map((b) =>
                          b.id === selectedBalloon.id
                            ? { ...b, coords: null, lock_coords: false }
                            : b
                        )
                      );
                    }}
                    className="min-h-[40px] sm:min-h-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
                  >
                    Reset Auto
                  </button>
                  <button
                    type="button"
                    data-testid="letter-inline-delete"
                    aria-label="Delete selected balloon"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterBalloons((prev) =>
                        prev
                          .filter((b) => b.id !== selectedBalloon.id)
                          .map((b) =>
                            b.linked_to === selectedBalloon.id ? { ...b, linked_to: null } : b
                          )
                      );
                      setActiveLetterItem(null);
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#E5484D]/20 text-[11px] text-[#E5484D] flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </>
              )}

              {selectedCaption && (
                <>
                  <input
                    type="text"
                    data-testid="letter-inline-caption-text"
                    aria-label="Caption text"
                    value={selectedCaption.text}
                    onChange={(e) => {
                      const val = e.target.value;
                      setLetterDirty(true);
                      setLetterCaptions((prev) =>
                        prev.map((c) => (c.id === selectedCaption.id ? { ...c, text: val } : c))
                      );
                    }}
                    placeholder="Caption narration..."
                    className="flex-1 min-w-[160px] min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  />
                  <button
                    type="button"
                    data-testid="letter-inline-reset-auto"
                    aria-label="Reset caption position to auto"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterCaptions((prev) =>
                        prev.map((c) =>
                          c.id === selectedCaption.id
                            ? { ...c, coords: null, lock_coords: false }
                            : c
                        )
                      );
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
                  >
                    Reset Auto
                  </button>
                  <button
                    type="button"
                    data-testid="letter-inline-delete"
                    aria-label="Delete selected caption"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterCaptions((prev) => prev.filter((c) => c.id !== selectedCaption.id));
                      setActiveLetterItem(null);
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#E5484D]/20 text-[11px] text-[#E5484D] flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </>
              )}

              {selectedSfx && (
                <>
                  <input
                    type="text"
                    data-testid="letter-inline-sfx-text"
                    aria-label="SFX text"
                    value={selectedSfx.text}
                    onChange={(e) => {
                      const val = e.target.value;
                      setLetterDirty(true);
                      setLetterSfx((prev) =>
                        prev.map((s) => (s.id === selectedSfx.id ? { ...s, text: val } : s))
                      );
                    }}
                    placeholder="SFX..."
                    className="flex-1 min-w-[120px] min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                  />
                  <input
                    type="color"
                    aria-label="SFX color"
                    value={selectedSfx.color}
                    onChange={(e) => {
                      const col = e.target.value;
                      setLetterDirty(true);
                      setLetterSfx((prev) =>
                        prev.map((s) => (s.id === selectedSfx.id ? { ...s, color: col } : s))
                      );
                    }}
                    className="w-9 h-[34px] rounded bg-[#181B22] border border-white/[0.08] cursor-pointer"
                  />
                  <select
                    data-testid="letter-inline-sfx-style"
                    aria-label="SFX visual style"
                    value={selectedSfx.sfx_style ?? "auto"}
                    onChange={(e) => {
                      const nextStyle = e.target.value as SfxStyle;
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterSfx((prev) =>
                        prev.map((s) =>
                          s.id === selectedSfx.id ? { ...s, sfx_style: nextStyle } : s
                        )
                      );
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
                  >
                    <option value="auto">Auto</option>
                    <option value="classic_burst">Classic Burst</option>
                    <option value="impact_burst">Impact Burst</option>
                    <option value="kinetic_slant">Kinetic Slant</option>
                    <option value="neon_glow">Neon Glow</option>
                    <option value="noir_ink">Noir Ink</option>
                    <option value="whisper_float">Whisper Float</option>
                  </select>
                  <label className="flex items-center gap-1 text-[10px] text-[#8C93A3]">
                    <span>Angle</span>
                    <input
                      type="range"
                      data-testid="letter-inline-sfx-angle"
                      aria-label="SFX rotation angle"
                      aria-valuetext={`${selectedSfx.angle ?? 0} degrees`}
                      min={-45}
                      max={45}
                      step={1}
                      value={selectedSfx.angle ?? 0}
                      onPointerDown={() => pushLetterUndoSnapshot()}
                      onChange={(e) => {
                        const ang = Number(e.target.value);
                        setLetterDirty(true);
                        setLetterSfx((prev) =>
                          prev.map((s) =>
                            s.id === selectedSfx.id ? { ...s, angle: ang } : s
                          )
                        );
                      }}
                      className="w-16 accent-[#E5484D] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
                    />
                    <span className="font-mono w-7 text-right text-[#E6E8EC]">
                      {selectedSfx.angle ?? 0}°
                    </span>
                  </label>
                  <label className="flex items-center gap-1 text-[10px] text-[#8C93A3]">
                    <span>Scale</span>
                    <input
                      type="range"
                      data-testid="letter-inline-sfx-scale"
                      aria-label="SFX scale"
                      aria-valuetext={`${(selectedSfx.scale ?? 1).toFixed(2)}x`}
                      min={0.5}
                      max={2.0}
                      step={0.05}
                      value={selectedSfx.scale ?? 1.0}
                      onPointerDown={() => pushLetterUndoSnapshot()}
                      onChange={(e) => {
                        const sc = Number(e.target.value);
                        setLetterDirty(true);
                        setLetterSfx((prev) =>
                          prev.map((s) =>
                            s.id === selectedSfx.id ? { ...s, scale: sc } : s
                          )
                        );
                      }}
                      className="w-16 accent-[#E5484D] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
                    />
                    <span className="font-mono w-7 text-right text-[#E6E8EC]">
                      {(selectedSfx.scale ?? 1.0).toFixed(1)}×
                    </span>
                  </label>
                  <label className="flex items-center gap-1 text-[10px] text-[#8C93A3]">
                    <span>Curve</span>
                    <input
                      type="range"
                      data-testid="letter-inline-sfx-curve"
                      aria-label="SFX curve arc"
                      aria-valuetext={
                        Math.abs(selectedSfx.curve ?? 0) < 0.05
                          ? "Straight"
                          : `${(selectedSfx.curve ?? 0) > 0 ? "Arch up" : "Swoop down"} ${Math.round(Math.abs(selectedSfx.curve ?? 0) * 100)}%`
                      }
                      min={-1.0}
                      max={1.0}
                      step={0.1}
                      value={selectedSfx.curve ?? 0}
                      onPointerDown={() => pushLetterUndoSnapshot()}
                      onChange={(e) => {
                        const cv = Number(e.target.value);
                        setLetterDirty(true);
                        setLetterSfx((prev) =>
                          prev.map((s) =>
                            s.id === selectedSfx.id ? { ...s, curve: cv } : s
                          )
                        );
                      }}
                      className="w-16 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
                    />
                    <span className="font-mono w-8 text-right text-[#E6E8EC]">
                      {Math.round((selectedSfx.curve ?? 0) * 100)}%
                    </span>
                  </label>
                  <button
                    type="button"
                    data-testid="letter-inline-reset-auto"
                    aria-label="Reset SFX position to auto"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterSfx((prev) =>
                        prev.map((s) =>
                          s.id === selectedSfx.id ? { ...s, coords: null } : s
                        )
                      );
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] cursor-pointer"
                  >
                    Reset Auto
                  </button>
                  <button
                    type="button"
                    data-testid="letter-inline-delete"
                    aria-label="Delete selected SFX"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      setLetterSfx((prev) => prev.filter((s) => s.id !== selectedSfx.id));
                      setActiveLetterItem(null);
                    }}
                    className="min-h-[34px] px-2 rounded-lg bg-[#E5484D]/20 text-[11px] text-[#E5484D] flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {mode === "mask" && (
        <div
          data-testid="mask-mode-bar"
          className="px-2 py-1.5 bg-[#12141A] border-b border-white/[0.08] space-y-1.5 shrink-0 z-20"
        >
          <div className="flex items-center justify-between gap-1.5 flex-wrap">
            <div className="flex items-center gap-1">
              <button
                type="button"
                data-testid="mask-tool-brush"
                onClick={() => setMaskTool("brush")}
                className={`min-h-[40px] px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1 cursor-pointer ${
                  maskTool === "brush"
                    ? "bg-[#E5484D] border-[#E5484D] text-white"
                    : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                }`}
              >
                <Brush className="w-3.5 h-3.5" />
                <span>Brush</span>
              </button>
              <button
                type="button"
                data-testid="mask-tool-erase"
                onClick={() => setMaskTool("erase")}
                className={`min-h-[40px] px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1 cursor-pointer ${
                  maskTool === "erase"
                    ? "bg-[#E5484D] border-[#E5484D] text-white"
                    : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                }`}
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>Erase</span>
              </button>
              <button
                type="button"
                data-testid="mask-tool-undo"
                aria-label="Undo last mask stroke"
                disabled={maskUndoCount === 0}
                onClick={handleMaskUndo}
                title="Undo last mask stroke (Ctrl/Cmd+Z)"
                className="min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer disabled:opacity-35"
              >
                <Undo2 className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                data-testid="mask-tool-redo"
                aria-label="Redo mask stroke"
                disabled={maskRedoCount === 0}
                onClick={handleMaskRedo}
                title="Redo mask stroke (Ctrl/Cmd+Shift+Z)"
                className="min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer disabled:opacity-35"
              >
                <Redo2 className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                data-testid="mask-tool-invert"
                onClick={handleInvertMask}
                title="Invert painted mask region"
                className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Contrast className="w-3.5 h-3.5 text-[#00CEC9]" />
                <span>Invert</span>
              </button>
              <button
                type="button"
                data-testid="mask-tool-clear"
                onClick={handleClearMask}
                className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Clear</span>
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <span
                data-testid="mask-active-pixels"
                className={`px-2 py-1 rounded text-[11px] font-mono font-semibold border ${
                  activeMaskPixels >= 100
                    ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                    : "bg-[#E5484D]/15 border-[#E5484D]/45 text-[#E5484D]"
                }`}
              >
                {activeMaskPixels} / 100 px
              </span>
              <button
                type="button"
                data-testid="mask-apply-inpaint-btn"
                disabled={activeMaskPixels < 100 || inpainting}
                onClick={() => void handleApplyInpaint(false)}
                title={
                  activeMaskPixels < 100
                    ? `Need >= 100 active px (currently ${activeMaskPixels})`
                    : "Apply masked inpaint"
                }
                className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-40 disabled:cursor-not-allowed text-white text-xs font-semibold cursor-pointer"
              >
                {inpainting ? "Inpainting..." : "Apply Inpaint"}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <label className="flex items-center gap-1.5 text-[11px] text-[#8C93A3]">
              <span>Size {brushSize}</span>
              <input
                type="range"
                data-testid="mask-brush-size"
                min={8}
                max={128}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-20 min-h-[40px] accent-[#E5484D] cursor-pointer"
              />
            </label>
            <label className="flex items-center gap-1.5 text-[11px] text-[#8C93A3]">
              <span>Denoise {denoiseStrength.toFixed(2)}</span>
              <input
                type="range"
                data-testid="mask-denoise-strength"
                min={0.1}
                max={1}
                step={0.05}
                value={denoiseStrength}
                onChange={(e) => setDenoiseStrength(Number(e.target.value))}
                className="w-20 min-h-[40px] accent-[#E5484D] cursor-pointer"
              />
            </label>
            <label className="flex items-center gap-1.5 text-[11px] text-[#8C93A3]">
              <span>Overlay {Math.round(maskOpacity * 100)}%</span>
              <input
                type="range"
                data-testid="mask-overlay-opacity"
                min={0.25}
                max={0.85}
                step={0.05}
                value={maskOpacity}
                onChange={(e) => setMaskOpacity(Number(e.target.value))}
                className="w-16 min-h-[40px] accent-[#00CEC9] cursor-pointer"
              />
            </label>
            <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06] text-[10px] font-mono text-[#8C93A3]">
              {maskTargetW}×{maskTargetH}
            </span>
            <input
              type="text"
              value={inpaintPrompt}
              onChange={(e) => setInpaintPrompt(e.target.value)}
              placeholder="Inpaint prompt..."
              className="flex-1 min-w-[140px] min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
            />
            <select
              value={inpaintEngineId}
              onChange={(e) => setInpaintEngineId(e.target.value)}
              className="min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
            >
              {imageEngines.map((eng) => (
                <option key={eng.id} value={eng.id}>
                  {eng.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar">
            {INPAINT_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                data-testid={`mask-preset-${preset.label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
                onClick={() => setInpaintPrompt(preset.prompt)}
                className="px-2 py-1 rounded-md bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[10px] font-medium text-[#8C93A3] hover:text-[#E6E8EC] shrink-0 cursor-pointer"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Mask Lock Guard Prompt */}
      {mode === "mask" && inpaintLockConfirm && (
        <div
          data-testid="mask-lock-confirm"
          className="px-3 py-2 bg-[#E5484D]/15 border-b border-[#E5484D]/60 flex items-center justify-between gap-2 text-xs z-20 flex-wrap"
        >
          <span className="text-[#E6E8EC]">
            Panel is Locked/Approved. Override lock to apply inpaint?
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="mask-lock-confirm-btn"
              onClick={() => void handleApplyInpaint(true)}
              className="min-h-[40px] min-w-[40px] px-3 rounded-lg bg-[#E5484D] text-white font-semibold cursor-pointer"
            >
              Confirm Override
            </button>
            <button
              type="button"
              data-testid="mask-lock-cancel-btn"
              onClick={() => setInpaintLockConfirm(false)}
              className="min-h-[40px] min-w-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* Confirm switching target slot when mask has strokes */}
      {pendingSlotSwitch && (
        <div className="px-3 py-2 bg-[#181B22] border-b border-[#E5484D]/50 flex items-center justify-between gap-2 text-xs z-20">
          <span>
            Switch Mask target to {pendingSlotSwitch.toUpperCase()}? Current mask will clear.
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                onSelectSlot(pendingSlotSwitch, { openSheet: false });
                setPendingSlotSwitch(null);
              }}
              className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] text-white font-semibold cursor-pointer"
            >
              Switch
            </button>
            <button
              type="button"
              onClick={() => setPendingSlotSwitch(null)}
              className="min-h-[40px] px-3 rounded-lg bg-[#12141A] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
            >
              Stay
            </button>
          </div>
        </div>
      )}

      {/* B5 Centered Viewport */}
      <div
        ref={viewportRef}
        data-testid="b5-viewport"
        onClick={(e) => {
          if (mode === "view" && e.target === e.currentTarget) {
            setToolbarDismissed(true);
          }
        }}
        className="flex-1 min-h-0 w-full flex items-center justify-center relative overflow-hidden bg-[#0B0C0F] select-none pt-2 pb-16 px-2"
      >
        {/* Zoom controls (top-right subtle darkroom controls) */}
        {zoom > 1.02 && (
          <div className="absolute top-2 right-2 z-20 flex items-center gap-1 bg-[#12141A]/90 border border-white/[0.08] rounded-lg p-1">
            <button
              type="button"
              onClick={() => {
                const next = clamp(zoom - 0.5, 1, 4);
                setZoom(next);
                setPan(clampPan(pan.x, pan.y, next));
              }}
              aria-label="Zoom out"
              className="min-h-[40px] min-w-[40px] flex items-center justify-center text-[#E6E8EC] cursor-pointer"
            >
              <ZoomOut className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              className="min-h-[40px] min-w-[40px] px-2 text-xs font-mono text-[#E6E8EC] cursor-pointer"
            >
              {zoom.toFixed(1)}×
            </button>
            <button
              type="button"
              onClick={() => {
                const next = clamp(zoom + 0.5, 1, 4);
                setZoom(next);
                setPan(clampPan(pan.x, pan.y, next));
              }}
              aria-label="Zoom in"
              className="min-h-[40px] min-w-[40px] flex items-center justify-center text-[#E6E8EC] cursor-pointer"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Transform Container */}
        <div
          id="b5-stage-surface"
          data-testid="b5-stage-surface"
          style={{
            width: stageSize.w,
            height: stageSize.h,
            transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
            transformOrigin: "center center",
            touchAction: "none",
          }}
          onPointerDown={handleStagePointerDown}
          onPointerMove={handleStagePointerMove}
          onPointerUp={handleStagePointerUp}
          onPointerCancel={handleStagePointerUp}
          className="relative rounded-[4px] overflow-hidden shadow-[0_20px_60px_rgba(0,0,0,0.75)] border border-white/[0.12] bg-[#14171F]"
        >
          {/* Base Composited Image OR Polygon Slot Renders */}
          {compositeUrl && !showRawArt ? (
            <img
              src={compositeUrl}
              alt={`Page ${page.page_number}`}
              draggable={false}
              className="w-full h-full object-cover pointer-events-none select-none"
            />
          ) : (
            <svg
              viewBox={`0 0 ${B5_WIDTH} ${B5_HEIGHT}`}
              className="w-full h-full block pointer-events-none"
            >
              <rect x={0} y={0} width={B5_WIDTH} height={B5_HEIGHT} fill="#191D26" />
              <defs>
                {slotMetaList.map((meta) => (
                  <clipPath key={`clip-${meta.slot_id}`} id={`clip-${meta.slot_id}`}>
                    <polygon points={meta.polygon.map((p) => p.join(",")).join(" ")} />
                  </clipPath>
                ))}
              </defs>
              {slotMetaList.map((meta) => {
                const slot = page.slots[meta.slot_id];
                const render = slot
                  ? slot.renders.find((r) => r.render_id === slot.active_render_id) ??
                    slot.renders[slot.renders.length - 1]
                  : null;
                const imgUrl = render ? projectFileUrl(slug, render.image_path, cacheBust) : "";
                const [x0, y0, x1, y1] = meta.bbox;

                return (
                  <g key={`art-${meta.slot_id}`}>
                    {meta.is_inset && (
                      <polygon
                        points={meta.polygon.map((p) => p.join(",")).join(" ")}
                        fill="#0B0C0F"
                        stroke="#F4F5F8"
                        strokeWidth={14}
                      />
                    )}
                    <g clipPath={`url(#clip-${meta.slot_id})`}>
                      <rect
                        x={x0}
                        y={y0}
                        width={x1 - x0}
                        height={y1 - y0}
                        fill="#12141A"
                      />
                      {imgUrl && (
                        <image
                          href={imgUrl}
                          x={x0}
                          y={y0}
                          width={x1 - x0}
                          height={y1 - y0}
                          preserveAspectRatio="xMidYMid slice"
                        />
                      )}
                    </g>
                    <polygon
                      points={meta.polygon.map((p) => p.join(",")).join(" ")}
                      fill="none"
                      stroke="#0B0C0F"
                      strokeWidth={6}
                    />
                  </g>
                );
              })}
            </svg>
          )}

          {/* Interactive SVG Polygon Overlay (always present for selection, badges, progress) */}
          <svg
            viewBox={`0 0 ${B5_WIDTH} ${B5_HEIGHT}`}
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            <defs>
              {slotMetaList.map((meta) => (
                <clipPath key={`overlay-clip-${meta.slot_id}`} id={`overlay-clip-${meta.slot_id}`}>
                  <polygon points={meta.polygon.map((p) => p.join(",")).join(" ")} />
                </clipPath>
              ))}
            </defs>
            {slotMetaList.map((meta) => {
              const slot = page.slots[meta.slot_id];
              const isSelected = meta.slot_id === resolvedSlotId;
              const isLocked = Boolean(slot?.locked || slot?.approval_state === "approved");
              const prog = getSlotRenderProgress(renderProgress, page.page_number, meta.slot_id);
              const [x0, y0, x1, y1] = meta.bbox;
              const boxW = Math.max(1, x1 - x0);
              const boxH = Math.max(1, y1 - y0);
              const activeRender = slot
                ? slot.renders.find((r) => r.render_id === slot.active_render_id) ??
                  slot.renders[slot.renders.length - 1] ??
                  null
                : null;
              const qa = activeRender?.qa_report ?? null;
              const qaVlmAudited = isVlmAudited(qa);
              const isBlueprintRender = Boolean(
                activeRender && activeRender.model === "blueprint-grid-v1" && !qaVlmAudited
              );
              const qaPassed = isQaPassed(qa);
              const qaLabel = isBlueprintRender
                ? "BLUEPRINT"
                : qaVlmAudited
                ? `QA ${qa?.score ?? 0}`
                : qaPassed
                ? "TECH OK"
                : "TECH !";
              const qaBadgeWidth = isBlueprintRender ? 116 : qaVlmAudited ? 92 : 104;
              const canPlaceQaTopRight = x1 - x0 >= (isLocked ? 304 : 180);
              const qaX = canPlaceQaTopRight ? x1 - qaBadgeWidth - 12 : x0 + 12;
              const qaY = canPlaceQaTopRight ? y0 + 12 : y0 + 54;
              const polyPoints = meta.polygon.map((p) => p.join(",")).join(" ");
              const isQueued = prog?.status === "queued";
              const hasSteps = Boolean(prog && prog.total_steps > 0 && prog.step > 0);
              const pct =
                prog && hasSteps
                  ? Math.max(1, Math.min(100, Math.round((prog.step / prog.total_steps) * 100)))
                  : null;
              const cardW = Math.max(170, Math.min(360, boxW - 24));
              const showModelLine = Boolean(prog?.model && boxH >= 220);
              const cardH = showModelLine ? 74 : 56;
              const cardX = x0 + Math.max(12, Math.round((boxW - cardW) / 2));
              const cardY = Math.max(y0 + 56, y1 - cardH - 14);
              const barTrackW = Math.max(80, cardW - 24);
              const barFillW =
                pct !== null
                  ? Math.max(8, Math.round((barTrackW * pct) / 100))
                  : Math.round(barTrackW * (isQueued ? 0.14 : 0.35));
              const progLabel = prog
                ? hasSteps
                  ? `${prog.step}/${prog.total_steps} ${
                      prog.stage || "sampling"
                    } · ${pct}%`
                  : isQueued
                  ? "Queued…"
                  : prog.stage && prog.stage !== "rendering"
                  ? prog.stage
                  : "Loading model…"
                : "";
              const showSlotBadges =
                mode !== "view" ||
                showViewBadges ||
                hoveredSlotId === meta.slot_id ||
                Boolean(prog) ||
                !activeRender ||
                isLocked ||
                Boolean(qa && !qaPassed);

              return (
                <g
                  key={`overlay-${meta.slot_id}`}
                  onPointerEnter={() => setHoveredSlotId(meta.slot_id)}
                  onPointerLeave={() =>
                    setHoveredSlotId((prev) => (prev === meta.slot_id ? null : prev))
                  }
                >
                  {/* Live denoising preview frame rendered inside slot even if page is composited */}
                  {prog?.preview_b64_jpeg && (
                    <image
                      href={`data:image/jpeg;base64,${prog.preview_b64_jpeg}`}
                      x={x0}
                      y={y0}
                      width={boxW}
                      height={boxH}
                      preserveAspectRatio="xMidYMid slice"
                      clipPath={`url(#overlay-clip-${meta.slot_id})`}
                    />
                  )}
                  {prog && (
                    <rect
                      x={x0}
                      y={y0}
                      width={boxW}
                      height={boxH}
                      fill={
                        prog.preview_b64_jpeg
                          ? "rgba(11,12,15,0.2)"
                          : isQueued
                          ? "rgba(11,12,15,0.42)"
                          : "rgba(11,12,15,0.5)"
                      }
                      clipPath={`url(#overlay-clip-${meta.slot_id})`}
                    />
                  )}
                  <polygon
                    points={polyPoints}
                    fill={
                      mode === "mask" && !isSelected
                        ? "rgba(11,12,15,0.45)"
                        : "transparent"
                    }
                    stroke={
                      prog
                        ? isQueued
                          ? "#F59E0B"
                          : "#E5484D"
                        : isSelected
                        ? "#E5484D"
                        : "rgba(255,255,255,0.16)"
                    }
                    strokeWidth={prog ? 5 : isSelected ? 6 : 2}
                    strokeDasharray={
                      isQueued
                        ? "12 8"
                        : isSelected && mode !== "view"
                        ? "14 8"
                        : undefined
                    }
                    className={prog && !isQueued ? "animate-pulse" : undefined}
                  />
                  {/* Slot tag */}
                  {showSlotBadges && (
                    <g>
                      <rect
                        x={x0 + 12}
                        y={y0 + 12}
                        width={62}
                        height={36}
                        rx={8}
                        fill="rgba(11,12,15,0.8)"
                        stroke={isSelected ? "#E5484D" : "rgba(255,255,255,0.2)"}
                        strokeWidth={2}
                      />
                      <text
                        x={x0 + 43}
                        y={y0 + 36}
                        textAnchor="middle"
                        fill="#E6E8EC"
                        fontSize={20}
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {meta.slot_id.toUpperCase()}
                      </text>
                    </g>
                  )}

                  {/* Hanko Lock Stamp Badge */}
                  {isLocked && (
                    <g>
                      <rect
                        x={x0 + 82}
                        y={y0 + 12}
                        width={110}
                        height={36}
                        rx={8}
                        fill="#E5484D"
                      />
                      <text
                        x={x0 + 137}
                        y={y0 + 36}
                        textAnchor="middle"
                        fill="#FFFFFF"
                        fontSize={18}
                        fontWeight="700"
                      >
                        LOCKED
                      </text>
                    </g>
                  )}

                  {/* Subtle VLM QA Score Badge */}
                  {qa && showSlotBadges && (
                    <g>
                      <rect
                        x={qaX}
                        y={qaY}
                        width={qaBadgeWidth}
                        height={36}
                        rx={8}
                        fill="rgba(11,12,15,0.84)"
                        stroke={
                          qaVlmAudited
                            ? qaPassed
                              ? "#10B981"
                              : "#E5484D"
                            : qaPassed
                            ? "#64748B"
                            : "#F59E0B"
                        }
                        strokeWidth={2}
                      />
                      <text
                        x={qaX + qaBadgeWidth / 2}
                        y={qaY + 24}
                        textAnchor="middle"
                        fill={
                          qaVlmAudited
                            ? qaPassed
                              ? "#6EE7B7"
                              : "#E5484D"
                            : qaPassed
                            ? "#CBD5E1"
                            : "#FCD34D"
                        }
                        fontSize={17}
                        fontWeight="700"
                        fontFamily="monospace"
                      >
                        {qaLabel}
                      </text>
                    </g>
                  )}

                  {/* Active SSE / Optimistic Progress Card */}
                  {prog && (
                    <g data-testid={`slot-progress-overlay-${meta.slot_id}`}>
                      <rect
                        x={cardX}
                        y={cardY}
                        width={cardW}
                        height={cardH}
                        rx={10}
                        fill="rgba(11,12,15,0.92)"
                        stroke={isQueued ? "#F59E0B" : "#E5484D"}
                        strokeWidth={2}
                      />
                      <text
                        x={cardX + 12}
                        y={cardY + 24}
                        fill="#E6E8EC"
                        fontSize={17}
                        fontWeight="600"
                        fontFamily="monospace"
                      >
                        {progLabel.slice(0, 26)}
                      </text>
                      <rect
                        x={cardX + 12}
                        y={cardY + 34}
                        width={barTrackW}
                        height={10}
                        rx={5}
                        fill="#181B22"
                      />
                      <rect
                        x={cardX + 12}
                        y={cardY + 34}
                        width={barFillW}
                        height={10}
                        rx={5}
                        fill={isQueued ? "#F59E0B" : hasSteps ? "#10B981" : "#E5484D"}
                        className={!hasSteps && !isQueued ? "animate-pulse" : undefined}
                      />
                      {showModelLine && prog.model && (
                        <text
                          x={cardX + 12}
                          y={cardY + 62}
                          fill="#8C93A3"
                          fontSize={13}
                          fontFamily="monospace"
                        >
                          {prog.model.slice(0, 34)}
                        </text>
                      )}
                    </g>
                  )}
                </g>
              );
            })}
          </svg>

          {/* Invisible HTML hit-targets per slot for reliable pointer/DOM inspection */}
          {mode === "view" &&
            slotMetaList.map((meta) => {
              const slot = page.slots[meta.slot_id];
              const isLocked = Boolean(slot?.locked || slot?.approval_state === "approved");
              const activeRender = slot
                ? slot.renders.find((r) => r.render_id === slot.active_render_id) ??
                  slot.renders[slot.renders.length - 1] ??
                  null
                : null;
              const qa = activeRender?.qa_report ?? null;
              const qaVlmAudited = isVlmAudited(qa);
              const isBlueprintRender = Boolean(
                activeRender && activeRender.model === "blueprint-grid-v1" && !qaVlmAudited
              );
              const qaLabel = qa
                ? isBlueprintRender
                  ? "BLUEPRINT"
                  : qaVlmAudited
                  ? `QA ${qa.score}`
                  : isQaPassed(qa)
                  ? "TECH OK"
                  : "TECH !"
                : "";
              return (
                <div
                  key={`hit-${meta.slot_id}`}
                  data-testid={`panel-slot-${meta.slot_id}`}
                  data-locked={isLocked ? "true" : "false"}
                  data-qa-score={qa ? String(qa.score) : undefined}
                  data-qa-passed={qa ? String(isQaPassed(qa)) : undefined}
                  style={{
                    left: `${(meta.bbox[0] / B5_WIDTH) * 100}%`,
                    top: `${(meta.bbox[1] / B5_HEIGHT) * 100}%`,
                    width: `${((meta.bbox[2] - meta.bbox[0]) / B5_WIDTH) * 100}%`,
                    height: `${((meta.bbox[3] - meta.bbox[1]) / B5_HEIGHT) * 100}%`,
                    zIndex: meta.is_inset ? 6 : 3,
                  }}
                  className="absolute pointer-events-none"
                >
                  {isLocked && (
                    <span
                      data-testid={`hanko-lock-badge-${meta.slot_id}`}
                      className="sr-only"
                    >
                      Locked
                    </span>
                  )}
                  {qa && (
                    <span
                      data-testid={`qa-badge-${meta.slot_id}`}
                      className="sr-only"
                    >
                      {qaLabel}
                    </span>
                  )}
                  {/* Wave 4: Floating Quick-Action Pill on selected slot */}
                  {meta.slot_id === resolvedSlotId &&
                    !toolbarDismissed &&
                    (onQuickRerollSlot || onOpenQuickDrawer || onSwitchCanvasMode) && (
                      <div
                        data-testid={`slot-quick-actions-${meta.slot_id}`}
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={(e) => e.stopPropagation()}
                        className="pointer-events-auto absolute bottom-1.5 right-1.5 z-20 flex items-center gap-1 p-1 rounded-xl bg-[#0B0C0F]/90 backdrop-blur-md border border-white/[0.16] shadow-xl"
                      >
                          {onQuickRerollSlot && (
                          <button
                            type="button"
                            data-testid={`slot-quick-reroll-${meta.slot_id}`}
                            title="1-Click Redraw Panel"
                            onClick={() => onQuickRerollSlot(page.page_number, meta.slot_id)}
                            className="min-h-[40px] sm:min-h-0 h-7 px-2.5 sm:px-2 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-[10px] font-semibold flex items-center gap-1 cursor-pointer"
                          >
                            <Dices className="w-3 h-3" />
                            <span className="hidden sm:inline">Reroll</span>
                          </button>
                        )}
                        {onOpenQuickDrawer && (
                          <button
                            type="button"
                            data-testid={`slot-quick-refs-${meta.slot_id}`}
                            title="Swap Cast/Location Refs & Takes"
                            onClick={() => onOpenQuickDrawer(meta.slot_id)}
                            className="min-h-[40px] sm:min-h-0 h-7 px-2.5 sm:px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] text-[10px] font-medium flex items-center gap-1 cursor-pointer"
                          >
                            <SlidersHorizontal className="w-3 h-3 text-[#00CEC9]" />
                            <span className="hidden sm:inline">Refs</span>
                          </button>
                        )}
                        {onSwitchCanvasMode && (
                          <>
                            <button
                              type="button"
                              data-testid={`slot-quick-letter-${meta.slot_id}`}
                              aria-label={`Letter panel ${meta.slot_id.toUpperCase()}`}
                              title="Direct Lettering & Resize"
                              onClick={() => onSwitchCanvasMode("letter", meta.slot_id)}
                              className="min-h-[40px] min-w-[40px] sm:min-h-0 sm:min-w-0 sm:h-7 sm:w-7 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
                            >
                              <Type className="w-3 h-3 text-[#00CEC9]" />
                            </button>
                            <button
                              type="button"
                              data-testid={`slot-quick-mask-${meta.slot_id}`}
                              aria-label={`Inpaint mask panel ${meta.slot_id.toUpperCase()}`}
                              title="Inpaint Mask Brush"
                              onClick={() => onSwitchCanvasMode("mask", meta.slot_id)}
                              className="min-h-[40px] min-w-[40px] sm:min-h-0 sm:min-w-0 sm:h-7 sm:w-7 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] flex items-center justify-center cursor-pointer"
                            >
                              <Brush className="w-3 h-3 text-[#E5484D]" />
                            </button>
                          </>
                        )}
                      </div>
                    )}
                </div>
              );
            })}

          {/* LETTER MODE OVERLAY */}
          {mode === "letter" && activeSlotMeta && (
            <div
              data-testid="letter-overlay"
              onPointerMove={handleLetterPointerMove}
              onPointerUp={handleLetterPointerUp}
              onPointerCancel={handleLetterPointerUp}
              style={{
                left: `${(activeSlotMeta.bbox[0] / B5_WIDTH) * 100}%`,
                top: `${(activeSlotMeta.bbox[1] / B5_HEIGHT) * 100}%`,
                width: `${((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * 100}%`,
                height: `${((activeSlotMeta.bbox[3] - activeSlotMeta.bbox[1]) / B5_HEIGHT) * 100}%`,
                touchAction: "none",
              }}
              className="absolute z-10 overflow-visible"
            >
              {/* Eye-band safety guides */}
              {eyeBands.map((band, idx) => (
                <div
                  key={`eye-${idx}`}
                  data-testid={`eye-band-guide-${idx}`}
                  style={{
                    left: `${band[0] * 100}%`,
                    top: `${band[1] * 100}%`,
                    width: `${(band[2] - band[0]) * 100}%`,
                    height: `${(band[3] - band[1]) * 100}%`,
                  }}
                  className="absolute border border-dashed border-[#E5484D]/75 bg-[#E5484D]/10 pointer-events-none"
                />
              ))}

              {/* Live Comic Tail Polygons, Connected Balloon Bridges & Connector Lines */}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
              >
                {(() => {
                  const seenPairs = new Set<string>();
                  return letterBalloons.map((b, idx) => {
                    if (!b.linked_to) return null;
                    const targetIdx = letterBalloons.findIndex((other) => other.id === b.linked_to);
                    if (targetIdx < 0 || targetIdx === idx) return null;
                    const pairKey = `${Math.min(idx, targetIdx)}:${Math.max(idx, targetIdx)}`;
                    if (seenPairs.has(pairKey)) return null;
                    seenPairs.add(pairKey);
                    const targetBal = letterBalloons[targetIdx];
                    const rectA = targetBal.coords ?? defaultBalloonRect(targetIdx, targetBal.position);
                    const rectB = b.coords ?? defaultBalloonRect(idx, b.position);
                    const bridgePoly = computeBalloonBridgePolygon(rectA, rectB);
                    if (!bridgePoly) return null;
                    const isThoughtLink = b.style === "thought" || targetBal.style === "thought";
                    const isWhisperLink = b.style === "whisper" || targetBal.style === "whisper";
                    return (
                      <polygon
                        key={`bridge-${targetBal.id}-${b.id}`}
                        data-testid={`letter-balloon-bridge-${idx}`}
                        points={bridgePoly}
                        fill="rgba(255,255,255,0.92)"
                        stroke={isWhisperLink ? "#475569" : "#10131A"}
                        strokeWidth={isWhisperLink ? "0.55" : "0.7"}
                        strokeDasharray={isThoughtLink || isWhisperLink ? "1.8 1.5" : undefined}
                      />
                    );
                  });
                })()}
                {letterBalloons.map((b, idx) => {
                  // Match backend WYSIWYG: suppress redundant tail on same-speaker linked secondary balloon without explicit tail
                  const linkedPartner = b.linked_to
                    ? letterBalloons.find((other) => other.id === b.linked_to) ?? null
                    : null;
                  const suppressLinkedTail =
                    Boolean(linkedPartner) &&
                    b.tail_target == null &&
                    linkedPartner!.speaker.trim().toLowerCase() === b.speaker.trim().toLowerCase();
                  if (suppressLinkedTail) return null;
                  const rect = b.coords ?? defaultBalloonRect(idx, b.position);
                  const tail = b.tail_target ?? [
                    clamp((rect[0] + rect[2]) / 2, 0.1, 0.9),
                    clamp(rect[3] + 0.08, 0.1, 0.95),
                  ];
                  const poly = computeBalloonTailPolygon(rect, tail);
                  return (
                    <g key={`tail-geom-${b.id}`}>
                      {b.style !== "thought" && (
                        <polygon
                          points={poly}
                          fill="rgba(255,255,255,0.9)"
                          stroke="#10131A"
                          strokeWidth="0.6"
                        />
                      )}
                      <line
                        x1={(rect[0] + rect[2]) * 50}
                        y1={(rect[1] + rect[3]) * 50}
                        x2={tail[0] * 100}
                        y2={tail[1] * 100}
                        stroke="#E5484D"
                        strokeWidth="0.6"
                        strokeDasharray="1.6 1.2"
                      />
                    </g>
                  );
                })}
              </svg>

              {/* Draggable & Resizable Balloons */}
              {letterBalloons.map((b, idx) => {
                const rect = b.coords ?? defaultBalloonRect(idx, b.position);
                const tail = b.tail_target ?? [
                  clamp((rect[0] + rect[2]) / 2, 0.1, 0.9),
                  clamp(rect[3] + 0.08, 0.1, 0.95),
                ];
                const eyeHit = checkRectEyeWarning(rect);
                const isActive =
                  activeLetterItem?.kind === "balloon" && activeLetterItem.id === b.id;
                const bStyle = b.style || "speech";
                const shapeClasses =
                  bStyle === "thought"
                    ? "rounded-full border-dashed bg-white/95"
                    : bStyle === "shout"
                      ? "rounded-sm uppercase tracking-wide bg-amber-50/95 ring-2 ring-amber-400"
                      : bStyle === "whisper"
                        ? "rounded-2xl border-dotted bg-white/75 italic"
                        : "rounded-xl bg-white/90";

                return (
                  <div key={b.id}>
                    <div
                      tabIndex={0}
                      role="button"
                      aria-label={`Balloon ${idx + 1} (${b.speaker}). Drag or use arrow keys to move.`}
                      data-testid={`letter-balloon-${idx}`}
                      onKeyDown={(e) => handleLetterKeyNudge(e, "balloon", b.id, idx)}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        if (!registerLetterPointerDown(e)) return;
                        dragSnapshotRef.current = structuredClone(letterStateRef.current);
                        try {
                          e.currentTarget.setPointerCapture(e.pointerId);
                        } catch {
                          // Synthetic pointer events may not have active OS capture
                        }
                        setActiveLetterItem({ kind: "balloon", id: b.id });
                        dragRef.current = {
                          kind: "balloon",
                          id: b.id,
                          startNorm: rect,
                          startClient: [e.clientX, e.clientY],
                        };
                        letterLongPressRef.current = window.setTimeout(() => {
                          setLetterContext({ kind: "balloon", id: b.id });
                          dragRef.current = null;
                          dragSnapshotRef.current = null;
                        }, 450);
                      }}
                      onLostPointerCapture={() => {
                        dragRef.current = null;
                        dragSnapshotRef.current = null;
                      }}
                      style={{
                        left: `${rect[0] * 100}%`,
                        top: `${rect[1] * 100}%`,
                        width: `${(rect[2] - rect[0]) * 100}%`,
                        height: `${(rect[3] - rect[1]) * 100}%`,
                        zIndex: isActive ? 25 : 10,
                        touchAction: "none",
                        WebkitUserSelect: "none",
                        userSelect: "none",
                        ...(dialogueFontFamily ? { fontFamily: dialogueFontFamily } : {}),
                      }}
                      className={`absolute px-1.5 py-1 text-[#10131A] text-[10px] font-bold leading-tight flex items-center justify-center text-center cursor-grab active:cursor-grabbing shadow-md ${shapeClasses} ${
                        eyeHit
                          ? "ring-2 ring-[#E5484D] border-2 border-[#E5484D]"
                          : isActive
                            ? "ring-2 ring-[#00CEC9] border border-[#10131A]"
                            : "border border-[#10131A]"
                      }`}
                    >
                      <span className="line-clamp-3 pointer-events-none">{b.text}</span>

                      {/* 4 Corner Resize Handles */}
                      {RESIZE_CORNERS.map((corner) => {
                        const posClass =
                          corner === "nw"
                            ? "-top-2 -left-2 cursor-nwse-resize"
                            : corner === "ne"
                              ? "-top-2 -right-2 cursor-nesw-resize"
                              : corner === "sw"
                                ? "-bottom-2 -left-2 cursor-nesw-resize"
                                : "-bottom-2 -right-2 cursor-nwse-resize";
                        return (
                          <button
                            key={corner}
                            type="button"
                            aria-label={`Resize balloon ${idx + 1} ${corner} corner`}
                            data-testid={`letter-balloon-resize-${idx}-${corner}`}
                            onPointerDown={(e) => {
                              e.stopPropagation();
                              if (!registerLetterPointerDown(e)) return;
                              dragSnapshotRef.current = structuredClone(letterStateRef.current);
                              try {
                                e.currentTarget.setPointerCapture(e.pointerId);
                              } catch {
                                // Synthetic pointer events may not have active OS capture
                              }
                              setActiveLetterItem({ kind: "balloon", id: b.id });
                              dragRef.current = {
                                kind: "balloon-resize",
                                id: b.id,
                                corner,
                                startNorm: rect,
                                startClient: [e.clientX, e.clientY],
                              };
                            }}
                            onLostPointerCapture={() => {
                              dragRef.current = null;
                              dragSnapshotRef.current = null;
                            }}
                            style={{ touchAction: "none", WebkitUserSelect: "none", userSelect: "none" }}
                            className={`absolute w-4 h-4 rounded-full bg-[#00CEC9] border-2 border-[#0B0C0F] shadow transition-opacity ${posClass} ${
                              isActive ? "opacity-100" : "opacity-60 hover:opacity-100"
                            }`}
                          />
                        );
                      })}
                    </div>

                    {/* Tail target handle */}
                    <div
                      data-testid={`letter-tail-${idx}`}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        if (!registerLetterPointerDown(e)) return;
                        dragSnapshotRef.current = structuredClone(letterStateRef.current);
                        try {
                          e.currentTarget.setPointerCapture(e.pointerId);
                        } catch {
                          // Synthetic pointer events may not have active OS capture
                        }
                        setActiveLetterItem({ kind: "balloon", id: b.id });
                        dragRef.current = {
                          kind: "tail",
                          id: b.id,
                          startClient: [e.clientX, e.clientY],
                        };
                      }}
                      onLostPointerCapture={() => {
                        dragRef.current = null;
                        dragSnapshotRef.current = null;
                      }}
                      style={{
                        left: `${tail[0] * 100}%`,
                        top: `${tail[1] * 100}%`,
                        zIndex: isActive ? 26 : 15,
                        touchAction: "none",
                        WebkitUserSelect: "none",
                        userSelect: "none",
                      }}
                      className="absolute -translate-x-1/2 -translate-y-1/2 w-10 h-10 min-w-[40px] min-h-[40px] flex items-center justify-center cursor-crosshair"
                    >
                      <span className="w-3.5 h-3.5 rounded-full bg-[#E5484D] border-2 border-white shadow" />
                    </div>
                  </div>
                );
              })}

              {/* Draggable & Resizable Captions */}
              {letterCaptions.map((c, idx) => {
                const rect = c.coords ?? defaultCaptionRect(idx, c.position);
                const eyeHit = checkRectEyeWarning(rect);
                const isActive =
                  activeLetterItem?.kind === "caption" && activeLetterItem.id === c.id;
                return (
                  <div
                    key={c.id}
                    tabIndex={0}
                    role="button"
                    aria-label={`Caption ${idx + 1}. Drag or use arrow keys to move.`}
                    data-testid={`letter-caption-${idx}`}
                    onKeyDown={(e) => handleLetterKeyNudge(e, "caption", c.id, idx)}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!registerLetterPointerDown(e)) return;
                      dragSnapshotRef.current = structuredClone(letterStateRef.current);
                      try {
                        e.currentTarget.setPointerCapture(e.pointerId);
                      } catch {
                        // Synthetic pointer events may not have active OS capture
                      }
                      setActiveLetterItem({ kind: "caption", id: c.id });
                      dragRef.current = {
                        kind: "caption",
                        id: c.id,
                        startNorm: rect,
                        startClient: [e.clientX, e.clientY],
                      };
                      letterLongPressRef.current = window.setTimeout(() => {
                        setLetterContext({ kind: "caption", id: c.id });
                        dragRef.current = null;
                        dragSnapshotRef.current = null;
                      }, 450);
                    }}
                    onLostPointerCapture={() => {
                      dragRef.current = null;
                      dragSnapshotRef.current = null;
                    }}
                    style={{
                      left: `${rect[0] * 100}%`,
                      top: `${rect[1] * 100}%`,
                      width: `${(rect[2] - rect[0]) * 100}%`,
                      height: `${(rect[3] - rect[1]) * 100}%`,
                      zIndex: isActive ? 25 : 10,
                      touchAction: "none",
                      WebkitUserSelect: "none",
                      userSelect: "none",
                      ...(dialogueFontFamily ? { fontFamily: dialogueFontFamily } : {}),
                    }}
                    className={`absolute rounded px-1.5 py-0.5 bg-[#10131A]/90 text-white text-[10px] font-semibold flex items-center justify-center text-center cursor-grab ${
                      eyeHit
                        ? "ring-2 ring-[#E5484D]"
                        : isActive
                          ? "ring-2 ring-[#00CEC9] border border-white/60"
                          : "border border-white/40"
                    }`}
                  >
                    <span className="line-clamp-2 pointer-events-none">{c.text}</span>
                    {RESIZE_CORNERS.map((corner) => {
                      const posClass =
                        corner === "nw"
                          ? "-top-2 -left-2 cursor-nwse-resize"
                          : corner === "ne"
                            ? "-top-2 -right-2 cursor-nesw-resize"
                            : corner === "sw"
                              ? "-bottom-2 -left-2 cursor-nesw-resize"
                              : "-bottom-2 -right-2 cursor-nwse-resize";
                      return (
                        <button
                          key={corner}
                          type="button"
                          aria-label={`Resize caption ${idx + 1} ${corner} corner`}
                          data-testid={`letter-caption-resize-${idx}-${corner}`}
                          onPointerDown={(e) => {
                            e.stopPropagation();
                            if (!registerLetterPointerDown(e)) return;
                            dragSnapshotRef.current = structuredClone(letterStateRef.current);
                            try {
                              e.currentTarget.setPointerCapture(e.pointerId);
                            } catch {
                              // Synthetic pointer events may not have active OS capture
                            }
                            setActiveLetterItem({ kind: "caption", id: c.id });
                            dragRef.current = {
                              kind: "caption-resize",
                              id: c.id,
                              corner,
                              startNorm: rect,
                              startClient: [e.clientX, e.clientY],
                            };
                          }}
                          onLostPointerCapture={() => {
                            dragRef.current = null;
                            dragSnapshotRef.current = null;
                          }}
                          style={{ touchAction: "none", WebkitUserSelect: "none", userSelect: "none" }}
                          className={`absolute w-3.5 h-3.5 rounded-full bg-[#00CEC9] border-2 border-[#0B0C0F] shadow transition-opacity ${posClass} ${
                            isActive ? "opacity-100" : "opacity-55 hover:opacity-100"
                          }`}
                        />
                      );
                    })}
                  </div>
                );
              })}

              {/* Draggable SFX */}
              {letterSfx.map((s, idx) => {
                const pt = s.coords ?? defaultSfxPoint(idx);
                const eyeHit = checkPointEyeWarning(pt);
                const isActive =
                  activeLetterItem?.kind === "sfx" && activeLetterItem.id === s.id;
                return (
                  <div
                    key={s.id}
                    tabIndex={0}
                    role="button"
                    aria-label={`SFX ${idx + 1} (${s.text}). Drag or use arrow keys to move.`}
                    data-testid={`letter-sfx-${idx}`}
                    onKeyDown={(e) => handleLetterKeyNudge(e, "sfx", s.id, idx)}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!registerLetterPointerDown(e)) return;
                      dragSnapshotRef.current = structuredClone(letterStateRef.current);
                      try {
                        e.currentTarget.setPointerCapture(e.pointerId);
                      } catch {
                        // Synthetic pointer events may not have active OS capture
                      }
                      setActiveLetterItem({ kind: "sfx", id: s.id });
                      dragRef.current = {
                        kind: "sfx",
                        id: s.id,
                        startPoint: pt,
                        startClient: [e.clientX, e.clientY],
                      };
                      letterLongPressRef.current = window.setTimeout(() => {
                        setLetterContext({ kind: "sfx", id: s.id });
                        dragRef.current = null;
                        dragSnapshotRef.current = null;
                      }, 450);
                    }}
                    onLostPointerCapture={() => {
                      dragRef.current = null;
                      dragSnapshotRef.current = null;
                    }}
                    style={{
                      left: `${pt[0] * 100}%`,
                      top: `${pt[1] * 100}%`,
                      color: s.color,
                      transform: `translate(-50%, -50%) rotate(${s.angle ?? 0}deg) scale(${s.scale ?? 1})${s.sfx_style === "kinetic_slant" ? " skewX(-12deg)" : ""}`,
                      textShadow:
                        s.sfx_style === "neon_glow"
                          ? `0 0 8px ${s.color}, 0 0 18px ${s.color}, 0 1px 2px ${s.outline_color}`
                          : s.sfx_style === "impact_burst"
                          ? `-2px -2px 0 ${s.outline_color}, 2px -2px 0 ${s.outline_color}, -2px 2px 0 ${s.outline_color}, 2px 2px 0 ${s.outline_color}`
                          : `0 1px 2px ${s.outline_color}`,
                      opacity: s.sfx_style === "whisper_float" ? 0.78 : 1,
                      fontStyle: s.sfx_style === "kinetic_slant" ? "italic" : "normal",
                      letterSpacing: s.sfx_style === "whisper_float" ? "0.14em" : undefined,
                      zIndex: isActive ? 25 : 10,
                      touchAction: "none",
                      WebkitUserSelect: "none",
                      userSelect: "none",
                      ...(sfxFontFamily ? { fontFamily: sfxFontFamily } : {}),
                    }}
                    className={`absolute -translate-x-1/2 -translate-y-1/2 min-w-[40px] min-h-[40px] inline-flex items-center justify-center px-2 py-1 rounded text-xs font-black tracking-wider cursor-grab ${
                      eyeHit ? "ring-2 ring-[#E5484D] bg-black/60" : "bg-black/40"
                    }`}
                  >
                    {Math.abs(s.curve ?? 0) >= 0.05 ? (
                      <svg
                        data-testid={`letter-sfx-curved-${idx}`}
                        viewBox="0 0 220 84"
                        className="w-[144px] h-[56px] overflow-visible pointer-events-none"
                        aria-hidden="true"
                      >
                        <defs>
                          <path
                            id={`${sfxCurveIdPrefix}-${idx}`}
                            d={`M 10,${44 + (s.curve ?? 0) * 16} Q 110,${44 - (s.curve ?? 0) * 38} 210,${44 + (s.curve ?? 0) * 16}`}
                          />
                        </defs>
                        <text
                          fill={s.color}
                          stroke={s.outline_color}
                          strokeWidth={1.6}
                          paintOrder="stroke fill"
                          fontSize={Math.max(10, Math.min(16, Math.floor(185 / Math.max(6, s.text.length))))}
                          fontWeight={900}
                          style={sfxFontFamily ? { fontFamily: sfxFontFamily } : undefined}
                        >
                          <textPath
                            href={`#${sfxCurveIdPrefix}-${idx}`}
                            startOffset="50%"
                            textAnchor="middle"
                          >
                            {s.text}
                          </textPath>
                        </text>
                      </svg>
                    ) : (
                      s.text
                    )}
                  </div>
                );
              })}

              {/* Long-Press Context Menu */}
              {letterContext && (
                <div className="absolute left-1/2 top-2 -translate-x-1/2 z-30 bg-[#12141A] border border-white/[0.14] rounded-xl p-1.5 flex items-center gap-1 shadow-2xl">
                  <button
                    type="button"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      if (letterContext.kind === "balloon") {
                        setLetterBalloons((prev) =>
                          prev.map((b) =>
                            b.id === letterContext.id
                              ? { ...b, coords: null, lock_coords: false }
                              : b
                          )
                        );
                      } else if (letterContext.kind === "caption") {
                        setLetterCaptions((prev) =>
                          prev.map((c) =>
                            c.id === letterContext.id
                              ? { ...c, coords: null, lock_coords: false }
                              : c
                          )
                        );
                      } else {
                        setLetterSfx((prev) =>
                          prev.map((s) =>
                            s.id === letterContext.id ? { ...s, coords: null } : s
                          )
                        );
                      }
                      setLetterContext(null);
                    }}
                    className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#181B22] text-xs text-[#E6E8EC] cursor-pointer"
                  >
                    Reset Auto
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      pushLetterUndoSnapshot();
                      setLetterDirty(true);
                      if (letterContext.kind === "balloon") {
                        setLetterBalloons((prev) =>
                          prev
                            .filter((b) => b.id !== letterContext.id)
                            .map((b) =>
                              b.linked_to === letterContext.id ? { ...b, linked_to: null } : b
                            )
                        );
                      } else if (letterContext.kind === "caption") {
                        setLetterCaptions((prev) =>
                          prev.filter((c) => c.id !== letterContext.id)
                        );
                      } else {
                        setLetterSfx((prev) =>
                          prev.filter((s) => s.id !== letterContext.id)
                        );
                      }
                      setActiveLetterItem((cur) =>
                        cur && cur.kind === letterContext.kind && cur.id === letterContext.id
                          ? null
                          : cur
                      );
                      setLetterContext(null);
                    }}
                    className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#E5484D]/20 text-xs text-[#E5484D] flex items-center gap-1 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    <span>Delete</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {/* MASK MODE OVERLAY */}
          {mode === "mask" && activeSlotMeta && (
            <>
              {/* Inactive slot tap-to-switch targets */}
              {slotMetaList
                .filter((m) => m.slot_id !== resolvedSlotId)
                .map((m) => (
                  <button
                    key={`mask-switch-${m.slot_id}`}
                    type="button"
                    onClick={() => {
                      if (activeMaskPixels > 0) {
                        setPendingSlotSwitch(m.slot_id);
                      } else {
                        onSelectSlot(m.slot_id, { openSheet: false });
                      }
                    }}
                    style={{
                      left: `${(m.bbox[0] / B5_WIDTH) * 100}%`,
                      top: `${(m.bbox[1] / B5_HEIGHT) * 100}%`,
                      width: `${((m.bbox[2] - m.bbox[0]) / B5_WIDTH) * 100}%`,
                      height: `${((m.bbox[3] - m.bbox[1]) / B5_HEIGHT) * 100}%`,
                    }}
                    aria-label={`Switch mask target to ${m.slot_id}`}
                    className="absolute z-10 bg-transparent cursor-pointer"
                  />
                ))}

              <canvas
                ref={maskCanvasRef}
                data-testid="mask-draw-canvas"
                width={maskTargetW}
                height={maskTargetH}
                onPointerDown={handleMaskPointerDown}
                onPointerMove={handleMaskPointerMove}
                onPointerUp={handleMaskPointerUp}
                onPointerCancel={handleMaskPointerCancel}
                onPointerLeave={() => setMaskHoverPt(null)}
                style={{
                  left: `${(activeSlotMeta.bbox[0] / B5_WIDTH) * 100}%`,
                  top: `${(activeSlotMeta.bbox[1] / B5_HEIGHT) * 100}%`,
                  width: `${((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * 100}%`,
                  height: `${((activeSlotMeta.bbox[3] - activeSlotMeta.bbox[1]) / B5_HEIGHT) * 100}%`,
                  opacity: maskOpacity,
                  touchAction: "none",
                }}
                className="absolute z-20 cursor-crosshair"
              />
              {maskHoverPt && (
                <div
                  aria-hidden="true"
                  style={{
                    left: `${(activeSlotMeta.bbox[0] / B5_WIDTH) * 100 + (maskHoverPt.xPct / 100) * (((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * 100)}%`,
                    top: `${(activeSlotMeta.bbox[1] / B5_HEIGHT) * 100 + (maskHoverPt.yPct / 100) * (((activeSlotMeta.bbox[3] - activeSlotMeta.bbox[1]) / B5_HEIGHT) * 100)}%`,
                    width: `${(brushSize / Math.max(64, maskTargetW)) * (((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * 100)}%`,
                    aspectRatio: "1 / 1",
                  }}
                  className={`pointer-events-none absolute z-30 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 ${
                    maskTool === "erase" ? "border-[#00CEC9]" : "border-[#E5484D]"
                  }`}
                />
              )}
            </>
          )}
        </div>

        {/* Floating Lock legend hint on empty projects */}
        {Object.values(page.slots).every((s) => !s.locked) && mode === "view" && (
          <div className="pointer-events-none absolute bottom-3 left-3 hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#12141A]/80 border border-white/[0.08] text-[10px] text-[#8C93A3]">
            <Lock className="w-3 h-3 text-[#E5484D]" />
            <span>Tap panel to edit · Hold to Lock</span>
          </div>
        )}
      </div>
    </div>
  );
}

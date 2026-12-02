import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Brush,
  Check,
  Eraser,
  Lock,
  RotateCcw,
  Sparkles,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  Balloon,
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
  Slot,
} from "../types/api";
import { isQaPassed, isVlmAudited } from "../types/api";
import { getSlotRenderProgress } from "../hooks/useProjectStream";
import { projectFileUrl } from "../api/client";
import {
  B5_HEIGHT,
  B5_WIDTH,
  align64,
  autoAvoidRectsForFaces,
  clamp,
  clampNormPoint,
  clampNormRect,
  countActiveMaskPixels,
  defaultBalloonRect,
  defaultCaptionRect,
  defaultSfxPoint,
  exportAlphaMaskPngBase64,
  getEyeBands,
  rectsIntersect,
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
}

type DragTarget =
  | { kind: "balloon"; id: string; startNorm: NormRect; startClient: [number, number] }
  | { kind: "tail"; id: string; startClient: [number, number] }
  | { kind: "caption"; id: string; startNorm: NormRect; startClient: [number, number] }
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
}: B5CanvasProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 360, h: 511 });
  const [hoveredSlotId, setHoveredSlotId] = useState<string | null>(null);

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

  // Letter mode local drafts
  const activeSlot: Slot | undefined = page.slots[activeSlotId] ?? Object.values(page.slots)[0];
  const resolvedSlotId = activeSlot?.slot_id ?? "s1";

  const slotMetaList: KomaSlotMeta[] = useMemo(() => {
    const base = templateMeta.slots.filter((s) => !s.is_inset);
    const insets = templateMeta.slots.filter((s) => s.is_inset);
    return [...base, ...insets];
  }, [templateMeta]);

  const activeSlotMeta = useMemo(
    () =>
      templateMeta.slots.find((s) => s.slot_id === resolvedSlotId) ??
      templateMeta.slots[0],
    [templateMeta, resolvedSlotId]
  );

  const [letterBalloons, setLetterBalloons] = useState<Balloon[]>([]);
  const [letterCaptions, setLetterCaptions] = useState<Caption[]>([]);
  const [letterSfx, setLetterSfx] = useState<SfxItem[]>([]);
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
  const letterKeyRef = useRef<string>("");
  const dragRef = useRef<DragTarget | null>(null);
  const letterLongPressRef = useRef<number | null>(null);

  useEffect(() => {
    if (mode !== "letter") {
      setLetterDirty(false);
      setLetterContext(null);
      setActiveLetterItem(null);
      dragRef.current = null;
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
    }
  }, [page.page_number, resolvedSlotId, activeSlot, letterDirty]);

  // Mask mode state
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [maskTool, setMaskTool] = useState<"brush" | "erase">("brush");
  const [brushSize, setBrushSize] = useState(44);
  const [denoiseStrength, setDenoiseStrength] = useState(0.42);
  const [inpaintPrompt, setInpaintPrompt] = useState("");
  const [inpaintEngineId, setInpaintEngineId] = useState<string>("");
  const [activeMaskPixels, setActiveMaskPixels] = useState(0);
  const [inpainting, setInpainting] = useState(false);
  const [inpaintLockConfirm, setInpaintLockConfirm] = useState(false);
  const [pendingSlotSwitch, setPendingSlotSwitch] = useState<string | null>(null);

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
    const pad = 8;
    const availW = Math.max(120, rect.width - pad);
    const availH = Math.max(160, rect.height - pad);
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
    if (Math.hypot(e.clientX - drag.startClient[0], e.clientY - drag.startClient[1]) > 5) {
      if (letterLongPressRef.current !== null) {
        window.clearTimeout(letterLongPressRef.current);
        letterLongPressRef.current = null;
      }
    }

    if (drag.kind === "balloon") {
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
    } else if (drag.kind === "caption") {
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
    } else if (drag.kind === "tail") {
      const box = e.currentTarget.getBoundingClientRect();
      const nx = (e.clientX - box.left) / Math.max(1, box.width);
      const ny = (e.clientY - box.top) / Math.max(1, box.height);
      const nextPt = clampNormPoint([nx, ny]);
      setLetterDirty(true);
      setLetterBalloons((prev) =>
        prev.map((b) => (b.id === drag.id ? { ...b, tail_target: nextPt } : b))
      );
    } else if (drag.kind === "sfx") {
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

  const toCanvasCoords = (clientX: number, clientY: number): { x: number; y: number } => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const x = ((clientX - rect.left) / Math.max(1, rect.width)) * canvas.width;
    const y = ((clientY - rect.top) / Math.max(1, rect.height)) * canvas.height;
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
          className="px-2 py-1.5 bg-[#12141A] border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0 z-20"
        >
          <div className="flex items-center gap-2 min-w-0">
            <span className="px-2 py-1 rounded bg-[#181B22] border border-white/[0.08] text-[11px] font-mono font-semibold text-[#E6E8EC]">
              Letter · {resolvedSlotId.toUpperCase()}
            </span>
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
        className="flex-1 min-h-0 w-full flex items-center justify-center relative overflow-hidden bg-[#0B0C0F] select-none"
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

              {/* Tail connector lines */}
              <svg className="absolute inset-0 w-full h-full pointer-events-none overflow-visible">
                {letterBalloons.map((b, idx) => {
                  const rect = b.coords ?? defaultBalloonRect(idx, b.position);
                  const tail = b.tail_target ?? [
                    clamp((rect[0] + rect[2]) / 2, 0.1, 0.9),
                    clamp(rect[3] + 0.08, 0.1, 0.95),
                  ];
                  return (
                    <line
                      key={`line-${b.id}`}
                      x1={`${((rect[0] + rect[2]) / 2) * 100}%`}
                      y1={`${((rect[1] + rect[3]) / 2) * 100}%`}
                      x2={`${tail[0] * 100}%`}
                      y2={`${tail[1] * 100}%`}
                      stroke="#E5484D"
                      strokeWidth="2"
                      strokeDasharray="4 3"
                    />
                  );
                })}
              </svg>

              {/* Draggable Balloons */}
              {letterBalloons.map((b, idx) => {
                const rect = b.coords ?? defaultBalloonRect(idx, b.position);
                const tail = b.tail_target ?? [
                  clamp((rect[0] + rect[2]) / 2, 0.1, 0.9),
                  clamp(rect[3] + 0.08, 0.1, 0.95),
                ];
                const eyeHit = checkRectEyeWarning(rect);
                const isActive =
                  activeLetterItem?.kind === "balloon" && activeLetterItem.id === b.id;

                return (
                  <div key={b.id}>
                    <div
                      data-testid={`letter-balloon-${idx}`}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        if (!registerLetterPointerDown(e)) return;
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
                        }, 450);
                      }}
                      style={{
                        left: `${rect[0] * 100}%`,
                        top: `${rect[1] * 100}%`,
                        width: `${(rect[2] - rect[0]) * 100}%`,
                        height: `${(rect[3] - rect[1]) * 100}%`,
                        zIndex: isActive ? 25 : 10,
                        touchAction: "none",
                        ...(dialogueFontFamily ? { fontFamily: dialogueFontFamily } : {}),
                      }}
                      className={`absolute rounded-xl px-1.5 py-1 bg-white/90 text-[#10131A] text-[10px] font-bold leading-tight flex items-center justify-center text-center cursor-grab active:cursor-grabbing shadow-md ${
                        eyeHit
                          ? "ring-2 ring-[#E5484D] border-2 border-[#E5484D]"
                          : "border border-[#10131A]"
                      }`}
                    >
                      <span className="line-clamp-3">{b.text}</span>
                    </div>

                    {/* Tail target handle */}
                    <div
                      data-testid={`letter-tail-${idx}`}
                      onPointerDown={(e) => {
                        e.stopPropagation();
                        if (!registerLetterPointerDown(e)) return;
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
                      style={{
                        left: `${tail[0] * 100}%`,
                        top: `${tail[1] * 100}%`,
                        zIndex: isActive ? 26 : 15,
                        touchAction: "none",
                      }}
                      className="absolute -translate-x-1/2 -translate-y-1/2 w-10 h-10 min-w-[40px] min-h-[40px] flex items-center justify-center cursor-crosshair"
                    >
                      <span className="w-3.5 h-3.5 rounded-full bg-[#E5484D] border-2 border-white shadow" />
                    </div>
                  </div>
                );
              })}

              {/* Draggable Captions */}
              {letterCaptions.map((c, idx) => {
                const rect = c.coords ?? defaultCaptionRect(idx, c.position);
                const eyeHit = checkRectEyeWarning(rect);
                const isActive =
                  activeLetterItem?.kind === "caption" && activeLetterItem.id === c.id;
                return (
                  <div
                    key={c.id}
                    data-testid={`letter-caption-${idx}`}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!registerLetterPointerDown(e)) return;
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
                      }, 450);
                    }}
                    style={{
                      left: `${rect[0] * 100}%`,
                      top: `${rect[1] * 100}%`,
                      width: `${(rect[2] - rect[0]) * 100}%`,
                      height: `${(rect[3] - rect[1]) * 100}%`,
                      zIndex: isActive ? 25 : 10,
                      touchAction: "none",
                      ...(dialogueFontFamily ? { fontFamily: dialogueFontFamily } : {}),
                    }}
                    className={`absolute rounded px-1.5 py-0.5 bg-[#10131A]/90 text-white text-[10px] font-semibold flex items-center justify-center text-center cursor-grab ${
                      eyeHit ? "ring-2 ring-[#E5484D]" : "border border-white/40"
                    }`}
                  >
                    <span className="line-clamp-2">{c.text}</span>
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
                    data-testid={`letter-sfx-${idx}`}
                    onPointerDown={(e) => {
                      e.stopPropagation();
                      if (!registerLetterPointerDown(e)) return;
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
                      }, 450);
                    }}
                    style={{
                      left: `${pt[0] * 100}%`,
                      top: `${pt[1] * 100}%`,
                      color: s.color,
                      textShadow: `0 1px 2px ${s.outline_color}`,
                      zIndex: isActive ? 25 : 10,
                      touchAction: "none",
                      ...(sfxFontFamily ? { fontFamily: sfxFontFamily } : {}),
                    }}
                    className={`absolute -translate-x-1/2 -translate-y-1/2 min-w-[40px] min-h-[40px] inline-flex items-center justify-center px-2 py-1 rounded text-xs font-black tracking-wider cursor-grab ${
                      eyeHit ? "ring-2 ring-[#E5484D] bg-black/60" : "bg-black/40"
                    }`}
                  >
                    {s.text}
                  </div>
                );
              })}

              {/* Long-Press Context Menu */}
              {letterContext && (
                <div className="absolute left-1/2 top-2 -translate-x-1/2 z-30 bg-[#12141A] border border-white/[0.14] rounded-xl p-1.5 flex items-center gap-1 shadow-2xl">
                  <button
                    type="button"
                    onClick={() => {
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
                      setLetterDirty(true);
                      if (letterContext.kind === "balloon") {
                        setLetterBalloons((prev) =>
                          prev.filter((b) => b.id !== letterContext.id)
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
                style={{
                  left: `${(activeSlotMeta.bbox[0] / B5_WIDTH) * 100}%`,
                  top: `${(activeSlotMeta.bbox[1] / B5_HEIGHT) * 100}%`,
                  width: `${((activeSlotMeta.bbox[2] - activeSlotMeta.bbox[0]) / B5_WIDTH) * 100}%`,
                  height: `${((activeSlotMeta.bbox[3] - activeSlotMeta.bbox[1]) / B5_HEIGHT) * 100}%`,
                  opacity: 0.45,
                  touchAction: "none",
                }}
                className="absolute z-20 cursor-crosshair"
              />
            </>
          )}
        </div>

        {/* Floating Lock legend hint on empty projects */}
        {Object.values(page.slots).every((s) => !s.locked) && mode === "view" && (
          <div className="pointer-events-none absolute bottom-14 left-3 hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#12141A]/80 border border-white/[0.08] text-[10px] text-[#8C93A3]">
            <Lock className="w-3 h-3 text-[#E5484D]" />
            <span>Tap slot to edit · 450ms hold to Lock</span>
          </div>
        )}
      </div>
    </div>
  );
}

import type { NormPoint, NormRect, VlmQaReport } from "../types/api";

export const B5_WIDTH = 1280;
export const B5_HEIGHT = 1816;

export function clamp(val: number, min: number, max: number): number {
  const lo = Math.min(min, max);
  const hi = Math.max(min, max);
  if (!Number.isFinite(val)) return lo;
  return Math.max(lo, Math.min(hi, val));
}

export function round4(val: number): number {
  return Math.round(val * 10000) / 10000;
}

export function align64(val: number): number {
  const n = Math.max(64, Math.round(val / 64) * 64);
  return n;
}

export function clampNormPoint(pt: NormPoint): NormPoint {
  return [round4(clamp(pt[0], 0, 1)), round4(clamp(pt[1], 0, 1))];
}

/**
 * Ensures 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0 with a minimum span.
 */
export function clampNormRect(rect: NormRect, minSpan = 0.04): NormRect {
  const w = clamp(rect[2] - rect[0], minSpan, 1);
  const h = clamp(rect[3] - rect[1], minSpan, 1);
  const x0 = clamp(rect[0], 0, 1 - w);
  const y0 = clamp(rect[1], 0, 1 - h);
  const x1 = clamp(x0 + w, minSpan, 1);
  const y1 = clamp(y0 + h, minSpan, 1);
  return [round4(x0), round4(y0), round4(x1), round4(y1)];
}

export function rectsIntersect(a: NormRect, b: NormRect): boolean {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

export function getEyeBands(qa: VlmQaReport | null | undefined): NormRect[] {
  if (!qa) return [];
  const list: NormRect[] = [];
  if (qa.eye_band_bbox) list.push(qa.eye_band_bbox);
  if (Array.isArray(qa.all_eye_band_bboxes)) {
    for (const r of qa.all_eye_band_bboxes) {
      list.push(r);
    }
  }
  return list;
}

export function defaultBalloonRect(index: number, position?: string): NormRect {
  const pos = (position || "auto").toLowerCase();
  if (pos.includes("bottom")) {
    const x0 = index % 2 === 0 ? 0.06 : 0.56;
    return [x0, 0.52, x0 + 0.38, 0.74];
  }
  if (pos.includes("right")) {
    return [0.56, 0.08 + (index % 2) * 0.28, 0.94, 0.34 + (index % 2) * 0.28];
  }
  const col = index % 2;
  const row = Math.floor(index / 2) % 2;
  const x0 = col === 0 ? 0.06 : 0.54;
  const y0 = row === 0 ? 0.08 : 0.38;
  return [x0, y0, x0 + 0.38, y0 + 0.26];
}

export function defaultCaptionRect(index: number, position?: string): NormRect {
  const pos = (position || "auto").toLowerCase();
  if (pos.includes("top")) {
    return [0.08, 0.04 + (index % 2) * 0.16, 0.92, 0.18 + (index % 2) * 0.16];
  }
  const y0 = 0.78 - (index % 2) * 0.18;
  return [0.08, y0, 0.92, y0 + 0.16];
}

export function defaultSfxPoint(index: number): NormPoint {
  return [
    clamp(0.76 - (index % 2) * 0.24, 0.12, 0.88),
    clamp(0.18 + Math.floor(index / 2) * 0.28, 0.12, 0.88),
  ];
}

/**
 * Counts active mask pixels where alpha > 127 (matching Directive 5 backend threshold).
 */
export function countActiveMaskPixels(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number
): number {
  const img = ctx.getImageData(0, 0, width, height);
  const data = img.data;
  let active = 0;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] > 127) {
      active++;
    }
  }
  return active;
}

/**
 * Exports mask as PNG base64 where active pixels (>127) become opaque white
 * rgba(255,255,255,255) and inactive pixels become transparent rgba(0,0,0,0).
 */
export function exportAlphaMaskPngBase64(
  sourceCanvas: HTMLCanvasElement
): { base64: string; activePixels: number; width: number; height: number } {
  const width = sourceCanvas.width;
  const height = sourceCanvas.height;
  const srcCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  if (!srcCtx) {
    return { base64: "", activePixels: 0, width, height };
  }

  const srcData = srcCtx.getImageData(0, 0, width, height);
  const outCanvas = document.createElement("canvas");
  outCanvas.width = width;
  outCanvas.height = height;
  const outCtx = outCanvas.getContext("2d");
  if (!outCtx) {
    return { base64: "", activePixels: 0, width, height };
  }

  const outData = outCtx.createImageData(width, height);
  const s = srcData.data;
  const d = outData.data;
  let activePixels = 0;

  for (let i = 0; i < s.length; i += 4) {
    if (s[i + 3] > 127) {
      d[i] = 255;
      d[i + 1] = 255;
      d[i + 2] = 255;
      d[i + 3] = 255;
      activePixels++;
    } else {
      d[i] = 0;
      d[i + 1] = 0;
      d[i + 2] = 0;
      d[i + 3] = 0;
    }
  }

  outCtx.putImageData(outData, 0, 0);
  const dataUrl = outCanvas.toDataURL("image/png");
  const base64 = dataUrl.replace(/^data:image\/png;base64,/, "");
  return { base64, activePixels, width, height };
}

function normRectIntersectionArea(a: NormRect, b: NormRect): number {
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]);
  const iy1 = Math.min(a[3], b[3]);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  return (ix1 - ix0) * (iy1 - iy0);
}

/**
 * Deterministically repositions any balloon or caption rect that overlaps detected
 * face/eye guard boxes to the clearest open band/corner within [0.03, 0.97].
 */
export function autoAvoidRectsForFaces(
  items: Array<{ id: string; rect: NormRect }>,
  obstacles: NormRect[]
): Array<{ id: string; rect: NormRect; moved: boolean }> {
  if (items.length === 0 || obstacles.length === 0) {
    return items.map((item) => ({ id: item.id, rect: item.rect, moved: false }));
  }

  const paddedObstacles: NormRect[] = obstacles.map((o) =>
    clampNormRect([o[0] - 0.02, o[1] - 0.02, o[2] + 0.02, o[3] + 0.02], 0.01)
  );
  const placed: NormRect[] = [];

  return items.map((item) => {
    const startRect = clampNormRect(item.rect);
    const hitsObstacle = paddedObstacles.some((obs) => rectsIntersect(startRect, obs));
    if (!hitsObstacle) {
      placed.push(startRect);
      return { id: item.id, rect: startRect, moved: false };
    }

    const w = clamp(startRect[2] - startRect[0], 0.08, 0.92);
    const h = clamp(startRect[3] - startRect[1], 0.06, 0.92);
    const minX = 0.03;
    const maxX = Math.max(minX, 0.97 - w);
    const minY = 0.03;
    const maxY = Math.max(minY, 0.97 - h);
    const curCx = (startRect[0] + startRect[2]) / 2;
    const curCy = (startRect[1] + startRect[3]) / 2;

    const xCandidates = [
      minX,
      maxX,
      clamp((minX + maxX) / 2, minX, maxX),
      clamp(0.25 - w / 2, minX, maxX),
      clamp(0.75 - w / 2, minX, maxX),
    ];
    const yCandidates = [
      minY,
      maxY,
      clamp((minY + maxY) / 2, minY, maxY),
      clamp(0.22 - h / 2, minY, maxY),
      clamp(0.78 - h / 2, minY, maxY),
    ];

    let bestRect = startRect;
    let bestScore = Number.POSITIVE_INFINITY;

    for (const cy of yCandidates) {
      for (const cx of xCandidates) {
        const cand: NormRect = [round4(cx), round4(cy), round4(cx + w), round4(cy + h)];
        let obsOverlap = 0;
        for (const obs of paddedObstacles) {
          obsOverlap += normRectIntersectionArea(cand, obs);
        }
        let siblingOverlap = 0;
        for (const prev of placed) {
          siblingOverlap += normRectIntersectionArea(cand, prev);
        }
        const candCx = (cand[0] + cand[2]) / 2;
        const candCy = (cand[1] + cand[3]) / 2;
        const moveDist = Math.hypot(candCx - curCx, candCy - curCy);
        const score = obsOverlap * 1000 + siblingOverlap * 50 + moveDist;
        if (score < bestScore) {
          bestScore = score;
          bestRect = cand;
        }
      }
    }

    placed.push(bestRect);
    const moved =
      bestRect[0] !== startRect[0] ||
      bestRect[1] !== startRect[1] ||
      bestRect[2] !== startRect[2] ||
      bestRect[3] !== startRect[3];
    return { id: item.id, rect: bestRect, moved };
  });
}

export type ResizeCorner = "nw" | "ne" | "sw" | "se";

/**
 * Resizes a normalized [x0, y0, x1, y1] rect from a specific corner while anchoring
 * the opposite corner and enforcing [minW, minH] bounds strictly within [0.0, 1.0].
 */
export function resizeNormRect(
  startRect: NormRect,
  corner: ResizeCorner,
  dxNorm: number,
  dyNorm: number,
  minW = 0.12,
  minH = 0.08
): NormRect {
  const dx = Number.isFinite(dxNorm) ? dxNorm : 0;
  const dy = Number.isFinite(dyNorm) ? dyNorm : 0;
  let [x0, y0, x1, y1] = startRect;
  if (corner === "nw" || corner === "sw") {
    const upper = Math.max(0, Math.min(startRect[2], startRect[2] - minW));
    x0 = clamp(startRect[0] + dx, 0, upper);
  }
  if (corner === "ne" || corner === "se") {
    const lower = Math.min(1, Math.max(startRect[0], startRect[0] + minW));
    x1 = clamp(startRect[2] + dx, lower, 1);
  }
  if (corner === "nw" || corner === "ne") {
    const upper = Math.max(0, Math.min(startRect[3], startRect[3] - minH));
    y0 = clamp(startRect[1] + dy, 0, upper);
  }
  if (corner === "sw" || corner === "se") {
    const lower = Math.min(1, Math.max(startRect[1], startRect[1] + minH));
    y1 = clamp(startRect[3] + dy, lower, 1);
  }
  return [round4(clamp(x0, 0, 1)), round4(clamp(y0, 0, 1)), round4(clamp(x1, 0, 1)), round4(clamp(y1, 0, 1))];
}

export function nudgeNormRect(rect: NormRect, dx: number, dy: number): NormRect {
  return clampNormRect([rect[0] + dx, rect[1] + dy, rect[2] + dx, rect[3] + dy]);
}

export function nudgeNormPoint(pt: NormPoint, dx: number, dy: number): NormPoint {
  return clampNormPoint([pt[0] + dx, pt[1] + dy]);
}

/**
 * Computes an SVG percentage polygon string (`x1,y1 x2,y2 tx,ty`) for a comic speech tail
 * anchored along the balloon body pointing toward `tailTarget` in normalized [0..1] coords.
 */
export function computeBalloonTailPolygon(rect: NormRect, tailTarget: NormPoint): string {
  const cx = (rect[0] + rect[2]) / 2;
  const cy = (rect[1] + rect[3]) / 2;
  const tx = tailTarget[0];
  const ty = tailTarget[1];
  const dx = tx - cx;
  const dy = ty - cy;
  const len = Math.hypot(dx, dy) || 0.001;
  const perpX = -dy / len;
  const perpY = dx / len;
  const halfBase = clamp(Math.min(rect[2] - rect[0], rect[3] - rect[1]) * 0.16, 0.015, 0.045);

  const bx1 = clamp(cx + perpX * halfBase, rect[0] + 0.01, rect[2] - 0.01);
  const by1 = clamp(cy + perpY * halfBase, rect[1] + 0.01, rect[3] - 0.01);
  const bx2 = clamp(cx - perpX * halfBase, rect[0] + 0.01, rect[2] - 0.01);
  const by2 = clamp(cy - perpY * halfBase, rect[1] + 0.01, rect[3] - 0.01);

  return `${round4(bx1 * 100)},${round4(by1 * 100)} ${round4(bx2 * 100)},${round4(by2 * 100)} ${round4(tx * 100)},${round4(ty * 100)}`;
}

/**
 * Computes an SVG percentage polygon string (in 0..100 viewBox space) for a pinched
 * comic double-balloon bridge neck connecting two linked balloons.
 */
export function computeBalloonBridgePolygon(rectA: NormRect, rectB: NormRect): string {
  const ax = (rectA[0] + rectA[2]) / 2;
  const ay = (rectA[1] + rectA[3]) / 2;
  const bx = (rectB[0] + rectB[2]) / 2;
  const by = (rectB[1] + rectB[3]) / 2;
  const dx = bx - ax;
  const dy = by - ay;
  const dist = Math.hypot(dx, dy);
  if (dist < 0.005) return "";
  const ux = dx / dist;
  const uy = dy / dist;
  const px = -uy;
  const py = ux;

  const midX = (ax + bx) / 2;
  const midY = (ay + by) / 2;
  const endHalf = clamp(
    Math.min(rectA[2] - rectA[0], rectA[3] - rectA[1], rectB[2] - rectB[0], rectB[3] - rectB[1]) * 0.14,
    0.012,
    0.032
  );
  const waistHalf = endHalf * 0.65;

  const pts: Array<[number, number]> = [
    [ax + px * endHalf, ay + py * endHalf],
    [midX + px * waistHalf, midY + py * waistHalf],
    [bx + px * endHalf, by + py * endHalf],
    [bx - px * endHalf, by - py * endHalf],
    [midX - px * waistHalf, midY - py * waistHalf],
    [ax - px * endHalf, ay - py * endHalf],
  ];
  return pts.map(([x, y]) => `${round4(x * 100)},${round4(y * 100)}`).join(" ");
}

/**
 * Inverts a mask canvas ImageData buffer in-place (active alpha > 127 <-> inactive transparent)
 * using the studio crimson overlay color (#E5484D) and returns the new active pixel count.
 */
export function invertMaskImageData(imageData: ImageData): number {
  const data = imageData.data;
  let active = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] > 127) {
      data[i] = 0;
      data[i + 1] = 0;
      data[i + 2] = 0;
      data[i + 3] = 0;
    } else {
      data[i] = 229;
      data[i + 1] = 72;
      data[i + 2] = 77;
      data[i + 3] = 255;
      active++;
    }
  }
  return active;
}

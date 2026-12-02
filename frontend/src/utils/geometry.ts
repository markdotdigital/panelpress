import type { NormPoint, NormRect, VlmQaReport } from "../types/api";

export const B5_WIDTH = 1280;
export const B5_HEIGHT = 1816;

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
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

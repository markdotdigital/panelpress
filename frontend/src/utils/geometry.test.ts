import { describe, expect, it } from "vitest";
import {
  align64,
  autoAvoidRectsForFaces,
  clamp,
  clampNormPoint,
  clampNormRect,
  countActiveMaskPixels,
  defaultBalloonRect,
  defaultCaptionRect,
  defaultSfxPoint,
  getEyeBands,
  rectsIntersect,
  round4,
} from "./geometry";
import type { NormRect, VlmQaReport } from "../types/api";

describe("geometry utilities", () => {
  it("clamps and rounds to 4 decimal places", () => {
    expect(clamp(-0.5, 0, 1)).toBe(0);
    expect(clamp(1.75, 0, 1)).toBe(1);
    expect(clamp(0.42, 0, 1)).toBe(0.42);
    expect(round4(0.123456)).toBe(0.1235);
  });

  it("aligns dimensions to multiples of 64 with a 64px floor", () => {
    expect(align64(0)).toBe(64);
    expect(align64(31)).toBe(64);
    expect(align64(511)).toBe(512);
    expect(align64(768)).toBe(768);
    expect(align64(800)).toBe(832);
  });

  it("clamps normalized points inside [0, 1]", () => {
    expect(clampNormPoint([-0.1, 1.4])).toEqual([0, 1]);
    expect(clampNormPoint([0.33336, 0.75001])).toEqual([0.3334, 0.75]);
  });

  it("clamps normalized rects while preserving minSpan and 0 <= x0 < x1 <= 1", () => {
    const clamped = clampNormRect([0.99, 0.99, 1.05, 1.05]);
    expect(clamped[0]).toBeGreaterThanOrEqual(0);
    expect(clamped[1]).toBeGreaterThanOrEqual(0);
    expect(clamped[2]).toBeLessThanOrEqual(1);
    expect(clamped[3]).toBeLessThanOrEqual(1);
    expect(clamped[2] - clamped[0]).toBeGreaterThanOrEqual(0.04);
    expect(clamped[3] - clamped[1]).toBeGreaterThanOrEqual(0.04);

    const inverted = clampNormRect([0.5, 0.5, 0.5, 0.5], 0.08);
    expect(inverted[2] - inverted[0]).toBeCloseTo(0.08, 4);
    expect(inverted[3] - inverted[1]).toBeCloseTo(0.08, 4);
  });

  it("detects intersecting vs touching or disjoint rects", () => {
    const a: NormRect = [0.1, 0.1, 0.5, 0.5];
    expect(rectsIntersect(a, [0.3, 0.3, 0.7, 0.7])).toBe(true);
    expect(rectsIntersect(a, [0.5, 0.1, 0.8, 0.5])).toBe(false);
    expect(rectsIntersect(a, [0.6, 0.6, 0.9, 0.9])).toBe(false);
  });

  it("aggregates primary and secondary eye bands safely", () => {
    expect(getEyeBands(null)).toEqual([]);
    expect(getEyeBands(undefined)).toEqual([]);
    const qa = {
      eye_band_bbox: [0.2, 0.1, 0.6, 0.2],
      all_eye_band_bboxes: [
        [0.1, 0.2, 0.4, 0.3],
        [0.5, 0.2, 0.8, 0.3],
      ],
    } as unknown as VlmQaReport;
    expect(getEyeBands(qa)).toEqual([
      [0.2, 0.1, 0.6, 0.2],
      [0.1, 0.2, 0.4, 0.3],
      [0.5, 0.2, 0.8, 0.3],
    ]);
  });

  it("produces normalized default balloon, caption, and SFX coordinates", () => {
    for (const pos of ["auto", "bottom", "right"]) {
      for (let i = 0; i < 4; i++) {
        const b = defaultBalloonRect(i, pos);
        expect(b[0]).toBeGreaterThanOrEqual(0);
        expect(b[1]).toBeGreaterThanOrEqual(0);
        expect(b[2]).toBeLessThanOrEqual(1);
        expect(b[3]).toBeLessThanOrEqual(1);
        expect(b[0]).toBeLessThan(b[2]);
        expect(b[1]).toBeLessThan(b[3]);
      }
    }
    for (const pos of ["auto", "top"]) {
      for (let i = 0; i < 2; i++) {
        const c = defaultCaptionRect(i, pos);
        expect(c[0]).toBeLessThan(c[2]);
        expect(c[1]).toBeLessThan(c[3]);
        expect(c[2]).toBeLessThanOrEqual(1);
        expect(c[3]).toBeLessThanOrEqual(1);
      }
    }
    for (let i = 0; i < 4; i++) {
      const s = defaultSfxPoint(i);
      expect(s[0]).toBeGreaterThanOrEqual(0);
      expect(s[0]).toBeLessThanOrEqual(1);
      expect(s[1]).toBeGreaterThanOrEqual(0);
      expect(s[1]).toBeLessThanOrEqual(1);
    }
  });

  it("enforces Directive 5 alpha > 127 pixel counting across 99 vs 100 boundary", () => {
    const makeCtx = (alphas: number[]) => {
      const data = new Uint8ClampedArray(alphas.length * 4);
      alphas.forEach((a, idx) => {
        data[idx * 4] = 255;
        data[idx * 4 + 1] = 255;
        data[idx * 4 + 2] = 255;
        data[idx * 4 + 3] = a;
      });
      return {
        getImageData: () => ({ data }),
      } as unknown as CanvasRenderingContext2D;
    };

    expect(countActiveMaskPixels(makeCtx([0, 127, 128, 255]), 2, 2)).toBe(2);

    const alphas99 = Array.from({ length: 200 }, (_, i) => (i < 99 ? 255 : 127));
    expect(countActiveMaskPixels(makeCtx(alphas99), 20, 10)).toBe(99);

    const alphas100 = Array.from({ length: 200 }, (_, i) => (i < 100 ? 128 : 0));
    expect(countActiveMaskPixels(makeCtx(alphas100), 20, 10)).toBe(100);
  });

  it("relocates eye-overlapping rects cleanly via autoAvoidRectsForFaces", () => {
    const faceEyeObstacle: NormRect = [0.28, 0.25, 0.72, 0.45];
    const items = [
      { id: "colliding", rect: [0.25, 0.22, 0.65, 0.42] as NormRect },
      { id: "clear", rect: [0.05, 0.76, 0.42, 0.94] as NormRect },
    ];
    const solved = autoAvoidRectsForFaces(items, [faceEyeObstacle]);
    expect(solved).toHaveLength(2);
    expect(solved[0].moved).toBe(true);
    expect(rectsIntersect(solved[0].rect, faceEyeObstacle)).toBe(false);
    expect(solved[1].moved).toBe(false);
    expect(solved[1].rect).toEqual(items[1].rect);
  });
});

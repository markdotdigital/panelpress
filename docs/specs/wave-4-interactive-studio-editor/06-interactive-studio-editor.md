# 06 — Wave 4 Interactive Studio Editor (Direct Manipulation in Browser)

**Status:** Canonical Pre-Build Engineering Specification for Wave 4  
**Governing Rules:** `AGENTS.md` (Clean-Room OSS Hygiene, Fail-Fast Directive 5, Protected Node Human-Only Boundary, Print & Canvas Invariants, Required Verification Gates)  
**Companion Specs:**
- [00 — Wave 1 Architecture Overview & 80/20 Coverage Matrix](../wave-1-model-registry-comfyui-tts-openrouter/00-overview-and-market-matrix.md)
- [04 — Wave 2 Cloud Multi-Ref Image Adapters](../wave-2-cloud-multiref-image-adapters/04-cloud-multiref-image-adapters.md)
- [05 — Wave 3 Onboarding, Publishing & Local Native](../wave-3-onboarding-publishing-native/05-onboarding-publishing-local-native.md)

---

## 1. Strategic Overview

Prior milestones established PanelPress's canonical B5 Koma-Wari compositor, normalized `[0.0, 1.0]` lettering coordinates, Directive 5 fail-fast inpainting API, multi-take render history, and cast/location reference sheets. Wave 4 elevates the browser canvas from a batch-review viewer into a responsive, direct-manipulation comic studio editor across three tightly integrated pillars:

1. **Direct Manipulation Lettering Editor (Drag, Corner-Resize, Tail Aiming, & Inline Editing):** Artists can drag AND corner-resize (`NW`/`NE`/`SW`/`SE`) speech balloons and captions directly on the B5 page canvas, aim speech tails via live polygon preview handles, add/edit/style (`speech`, `thought`, `shout`, `whisper`) balloons, captions, and SFX inline without leaving Letter Mode, and nudge selected items with keyboard arrow keys.
2. **Studio-Grade In-Browser Inpaint Mask Brush:** Upgrades Mask Mode on `B5Canvas.tsx` with a 20-step stroke **Undo / Redo** history stack (`Ctrl/Cmd+Z`, `Ctrl/Cmd+Shift+Z`), one-click **Invert Mask**, adjustable crimson mask overlay opacity, live brush cursor ring, 1-tap studio inpaint preset chips, and real-time Directive 5 pixel gating (`>= 100` active pixels, 64px-aligned target dimensions) wired directly to `POST /api/projects/{slug}/slots/{slot_id}/inpaint`.
3. **One-Click Panel Reroll & Reference-Swap Drawer (`PanelQuickDrawer.tsx`):** A fast slide-over studio drawer reachable straight from floating per-slot quick-action pills or the canvas toolbar for one-click fresh-seed rerolls, visual take filmstrip switching (`POST /api/projects/{slug}/slots/{slot_id}/active-render`), visual cast-sheet & location-plate reference toggling with live `N / max_refs` engine budget badges, one-click **"Save Refs & Reroll"**, and instant engine/model override switching.

---

## 2. Non-Negotiable Engineering Invariants (`AGENTS.md`)

1. **Normalized `[0.0, 1.0]` Lettering Coordinates (`AGENTS.md` §4):**
   - All balloon drags, corner resizes (`resizeNormRect`), tail drags, caption drags/resizes, and SFX moves MUST clamp strictly within `[0.0, 1.0]` with `x0 < x1`, `y0 < y1`, and minimum span (`minW = 0.12`, `minH = 0.08` for balloons/captions) so lettering survives template switches and passes backend Pydantic validation without error.
   - Resizing or dragging a balloon/caption sets `lock_coords: true`; "Reset Auto" clears `coords: null, lock_coords: false`.
2. **Fail-Fast Directive 5 Mask Invariants (`AGENTS.md` §2):**
   - Mask canvas resolution stays strictly 64px-aligned (`align64(render.width)`, `align64(render.height)`).
   - "Apply Inpaint" stays disabled until `activeMaskPixels >= 100` (matching backend threshold `luma/alpha > 127`), including after Undo, Redo, Erase, Clear, or Invert operations.
   - Backend `POST /api/projects/{slug}/slots/{slot_id}/inpaint` remains authoritative (HTTP `422` for malformed/under-threshold masks before Protected Node approval checks).
3. **Protected Node & Lock Guards (`AGENTS.md` §3):**
   - Locked/approved panels require explicit human override confirmation (`override_locked: true`) before inpaint or one-click reroll mutates the slot.
   - Cloud/Protected Node renders returning HTTP `202 approval_needed` trigger the human-only `ApprovalAlertBanner`.
4. **Accessibility & Interaction Hygiene:**
   - Dedicated resize/drag handles set `touch-action: none`, `-webkit-user-select: none`, `user-select: none`, and `40px` touch targets.
   - Keyboard arrow-key nudging (`ArrowUp/Down/Left/Right`, `Shift` for `0.01` precision step, default `0.03` step) updates a polite `aria-live="polite"` status region for assistive technology.
   - Existing `data-testid` attributes and View/Letter/Mask interactions remain 100% backward-compatible with all Vitest & Playwright E2E tests.

---

## 3. Feature Track 4A — Direct Manipulation Balloon/Caption Drag, Resize & Inline Editor

### 3.1 Pure Geometry Helpers (`frontend/src/utils/geometry.ts`)
- `ResizeCorner = "nw" | "ne" | "sw" | "se"`
- `resizeNormRect(startRect: NormRect, corner: ResizeCorner, dxNorm: number, dyNorm: number, minW = 0.12, minH = 0.08): NormRect`:
  - Adjusts only the edges belonging to `corner` while anchoring the opposite corner.
  - Enforces `x1 - x0 >= minW`, `y1 - y0 >= minH`, and `0.0 <= x0 < x1 <= 1.0`, `0.0 <= y0 < y1 <= 1.0` with 4-decimal rounding.
- `nudgeNormRect(rect: NormRect, dx: number, dy: number): NormRect` and `nudgeNormPoint(pt: NormPoint, dx: number, dy: number): NormPoint`:
  - Shared clamped movement helpers used by keyboard arrow-key nudging and pointer drag.
- `computeBalloonTailPolygon(rect: NormRect, tailTarget: NormPoint): string`:
  - Computes a crisp SVG polygon string (`"bx1,by1 bx2,by2 tx,ty"`) anchored along the balloon perimeter closest to `tailTarget` for live comic tail rendering in Letter Mode.

### 3.2 `B5Canvas.tsx` Letter Mode Enhancements
- **4 Corner Resize Handles (`nw`, `ne`, `sw`, `se`)** rendered on the currently selected balloon (`data-testid="letter-balloon-resize-{idx}-{corner}"`) and selected caption (`data-testid="letter-caption-resize-{idx}-{corner}"`).
- **Live Visual Style Preview:** Balloons render distinct border/shape cues for `speech` (solid rounded), `thought` (dashed pill + thought dots), `shout` (jagged/amber double border + uppercase), and `whisper` (dotted translucent border).
- **Live Comic Tail Polygon:** Renders filled white/crimson-outlined SVG tail triangle connecting the balloon body to the draggable `letter-tail-{idx}` handle.
- **Inline Lettering Inspector Bar (`data-testid="letter-inline-inspector"`):**
  - **Quick Add buttons:** `+ Balloon`, `+ Caption`, `+ SFX` right inside Letter Mode.
  - When a balloon is selected: inline **Speaker**, **Text**, **Style selector (`speech`/`thought`/`shout`/`whisper`)**, **Reset Auto**, and **Delete** controls.
  - When a caption is selected: inline **Text**, **Reset Auto**, and **Delete**.
  - When an SFX is selected: inline **Text**, **Color**, **Reset Auto**, and **Delete**.
- **Keyboard Movement & Live Announcements:** Focusing any balloon, caption, or SFX item lets the user nudge it via Arrow keys (`Shift` for fine 1% increments) and announces updates via a hidden `aria-live="polite"` region.

---

## 4. Feature Track 4B — Enhanced In-Browser Inpaint Mask Brush (`B5Canvas.tsx`)

- **Stroke Undo / Redo Stack:**
  - Stores up to 20 `ImageData` snapshots in `maskUndoStackRef` / `maskRedoStackRef` whenever a stroke commits or Invert/Clear mutates the mask.
  - Toolbar buttons `Undo` (`data-testid="mask-tool-undo"`) and `Redo` (`data-testid="mask-tool-redo"`) + keyboard shortcuts (`Cmd/Ctrl+Z`, `Cmd/Ctrl+Shift+Z` / `Cmd/Ctrl+Y`) while in Mask Mode.
- **Invert Mask (`data-testid="mask-tool-invert"`):**
  - Pure helper `invertMaskImageData(imageData: ImageData): number` flips pixels with `alpha > 127` to transparent `(0,0,0,0)` and inactive pixels to crimson `(229, 72, 77, 255)`, returning the exact new active pixel count so Directive 5 gating updates immediately.
- **Mask Overlay Opacity Slider (`25%`–`85%`, default `55%`):**
  - Controls canvas CSS opacity without altering underlying alpha values exported to Directive 5 PNGs.
- **Quick Inpaint Preset Chips:**
  - 1-click prompt helpers (`Fix hands`, `Fix face/eyes`, `Clean artifacts`, `Replace background`) plus a resolution badge (`{maskTargetW}×{maskTargetH} · 64px aligned`).
- **Live Brush Cursor Ring:** Renders a non-interactive SVG/DOM circular ring scaled accurately to the brush diameter in canvas screen coordinates.

---

## 5. Feature Track 4C — One-Click Panel Reroll & Reference-Swap Drawer (`PanelQuickDrawer.tsx`)

### 5.1 Entry Points
- **Floating Quick-Action Pill on Selected Slot in View Mode (`data-testid="slot-quick-actions-{slot_id}"`):** Compact, unobtrusive action pill at the bottom-right of the selected slot offering one-click **Reroll**, **Refs / Takes**, **Letter**, and **Inpaint** without obscuring the panel artwork.
- **Toolbar Button (`data-testid="toolbar-quick-drawer-btn"`):** Opens/toggles the `PanelQuickDrawer` for the currently active slot.

### 5.2 Drawer Capabilities (`frontend/src/components/PanelQuickDrawer.tsx`)
1. **One-Click Panel Reroll (`data-testid="quick-reroll-btn"`):**
   - Generates a fresh random seed (`1..2147483647`) and calls `onRenderSlot` on the selected engine/model.
   - Respects lock/approved state with an inline override confirmation bar.
2. **Engine & Model Quick Override:**
   - Inline selector for target image engine (displaying its `max_refs` cap badge, e.g., `14 refs`, `16 refs`, `4 refs`) and checkpoint model override.
3. **Visual Reference-Swap Picker (`data-testid="quick-ref-picker"`):**
   - Lists every available **Cast Sheet** (canonical + variant sheets across `project.cast`) and **Location Plate** (`project.locations`) with live thumbnail previews and active checkmarks.
   - Clicking a cast sheet toggles it in `slot.reference_images` (and syncs `slot.character_profile_ids`); clicking a location plate sets/clears `slot.location_id` and its reference image.
   - Displays a real-time reference budget counter (`{selectedCount} / {maxRefs} refs` when engine has a finite `max_refs` cap, warning gracefully if over budget since backend slices in priority order).
   - **"Save Refs & Reroll" (`data-testid="quick-save-reroll-btn"`):** Persists the swapped references via `PATCH /api/projects/{slug}/pages/{n}/slots/{slot_id}` and immediately triggers a fresh-seed render.
4. **Take Filmstrip Switcher (`data-testid="quick-take-strip"`):**
   - Visual horizontal thumbnail strip of `slot.renders` showing render index, QA score badge, seed, and active highlight; clicking any take calls `POST /api/projects/{slug}/slots/{slot_id}/active-render` and updates the live page composite.
5. **Mode Shortcuts:** Direct jump buttons to **Letter Mode**, **Inpaint Mask Brush**, and **Full Slot Inspector (`SlotSheet`)**.

---

## 6. Verification Matrix (`AGENTS.md` §5)

- **Vitest Unit & Component Tests (`frontend/src/components/wave4Editor.test.tsx`):**
  - `resizeNormRect` across all 4 corners (`nw`, `ne`, `sw`, `se`), minimum-size enforcement, boundary clamping `[0.0, 1.0]`, and `computeBalloonTailPolygon`.
  - `invertMaskImageData` active pixel math and Directive 5 threshold transitions (`0 -> full`, `full -> 0`).
  - `B5Canvas` Letter Mode rendering of resize handles, inline inspector, visual styles, and Mask Mode undo/redo/invert controls.
  - `PanelQuickDrawer` rendering of cast/location reference-swap cards, `max_refs` budget computation, take filmstrip, and one-click reroll / save-and-reroll callbacks.
  - `OnboardingWizardModal` rendering and profile selection/apply flow.
- **Full `AGENTS.md` §5 Gates:**
  - `uv run ruff check src tests`
  - `PANELPRESS_E2E_STRICT=1 uv run pytest -v` (zero skips)
  - `uv run python -O -m pytest ...`
  - `npm --prefix frontend run typecheck && npm --prefix frontend test && npm --prefix frontend run build`

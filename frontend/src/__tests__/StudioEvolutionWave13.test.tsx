import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { B5Canvas } from "../components/B5Canvas";
import { CanvasToolbar } from "../components/CanvasToolbar";
import { computeBalloonBridgePolygon } from "../utils/geometry";
import type { KomaTemplateMeta, Page, PageChromeConfig, Slot } from "../types/api";

const TEMPLATE_RADIAL: KomaTemplateMeta = {
  description: "Centered radial impact 5-panel spread",
  is_cover: false,
  cover_role: null,
  slot_count: 5,
  inset_slots: ["s5"],
  slots: [
    {
      slot_id: "s1",
      role: "top_left_radial_shard",
      bbox: [32, 68, 626, 914],
      polygon: [
        [32, 68],
        [612, 68],
        [626, 914],
        [32, 886],
      ],
      is_inset: false,
      native_size: [768, 960],
    },
  ],
};

function makeWave13Page(): Page {
  const s1: Slot = {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Cyber courier", "chrome visor", "sunset grid", "ink lineart"],
    negative_prompt: "",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.35],
    approval_state: "draft",
    locked: false,
    active_render_id: null,
    renders: [],
    balloons: [
      {
        id: "bal_1",
        speaker: "Nova",
        text: "Signal locked.",
        style: "speech",
        position: "auto",
        coords: [0.08, 0.08, 0.42, 0.28],
        lock_coords: true,
        tail_target: [0.25, 0.38],
        linked_to: null,
      },
      {
        id: "bal_2",
        speaker: "Nova",
        text: "Hold onto your visor!",
        style: "shout",
        position: "auto",
        coords: [0.54, 0.12, 0.92, 0.32],
        lock_coords: true,
        tail_target: [0.7, 0.42],
        linked_to: "bal_1",
      },
    ],
    captions: [],
    sfx: [
      {
        id: "sfx_1",
        text: "WHOOOSH!",
        position: "auto",
        coords: [0.52, 0.78],
        color: "#22D3EE",
        outline_color: "#10131A",
        sfx_style: "neon_glow",
        angle: -6,
        scale: 1.2,
        curve: 0.65,
      },
    ],
    seed: null,
    engine_id: null,
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
  };
  return {
    page_number: 1,
    template_id: "radial_impact_5panel",
    scene_header: "Wave 13 Typography",
    cover_meta: null,
    composite_path: null,
    critic_report: null,
    slots: { s1 },
    snapshots: [],
  };
}

describe("Wave 13: Connected Balloons, Curved SFX, Letter Undo/Redo & Live Print Finish Preview", () => {
  it("computes 6-vertex SVG bridge polygon between separated balloons and empty for coincident boxes", () => {
    const poly = computeBalloonBridgePolygon([0.08, 0.08, 0.42, 0.28], [0.54, 0.12, 0.92, 0.32]);
    const pts = poly.trim().split(/\s+/);
    expect(pts).toHaveLength(6);
    expect(computeBalloonBridgePolygon([0.1, 0.1, 0.3, 0.3], [0.1, 0.1, 0.3, 0.3])).toBe("");
  });

  it("renders Letter Mode with Undo/Redo controls, connected balloon bridge SVG, and curved SVG textPath SFX", () => {
    const html = renderToStaticMarkup(
      <B5Canvas
        slug="wave13-demo"
        page={makeWave13Page()}
        templateMeta={TEMPLATE_RADIAL}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId={null}
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn().mockResolvedValue(undefined)}
        onCommitLettering={vi.fn().mockResolvedValue(undefined)}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn().mockResolvedValue(undefined)}
      />
    );

    expect(html).toContain('data-testid="letter-tool-undo"');
    expect(html).toContain('data-testid="letter-tool-redo"');
    expect(html).toContain('data-testid="letter-balloon-bridge-1"');
    expect(html).toContain('data-testid="letter-sfx-curved-0"');
    expect(html).toContain("<textPath");
    expect(html).toContain("WHOOOSH!");
  });

  it("renders Live Print Finish (16 tactile grades) & Border Style (24 frames) controls in CanvasToolbar", () => {
    const pageChrome: PageChromeConfig = {
      header_accent_color: "#FF2A85",
      header_bg_color: "#120B24",
      border_color: "#00F5D4",
      gutter_color: "#1B1033",
      border_width: 5,
      border_style: "vaporwave_chrome",
      print_finish: "vhs_chromatic_bloom",
    };

    const html = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl=""
        continuityUrl=""
        onComposite={vi.fn()}
        onBlueprintPage={vi.fn()}
        onRenderPage={vi.fn()}
        onExportPdf={vi.fn()}
        onExportContinuity={vi.fn()}
        onOpenCoverMeta={vi.fn()}
        pageChrome={pageChrome}
        onUpdatePageChrome={vi.fn()}
      />
    );

    expect(html).toContain('data-testid="toolbar-chrome-menu"');
    expect(html).toContain('data-testid="toolbar-chrome-toggle"');
    expect(html).toContain('data-testid="toolbar-print-finish-select"');
    expect(html).toContain('data-testid="toolbar-border-style-select"');
    expect(html).toContain('data-testid="toolbar-border-width-slider"');
    expect(html).toContain("VHS Chromatic Bloom");
    expect(html).toContain("Gilded Codex Parchment");
    expect(html).toContain("Vaporwave Chrome");
    expect(html).toContain("Codex Filigree");
    expect(html).toContain("5px");
  });

  it("deduplicates bidirectional balloon bridges and suppresses redundant tail preview for same-speaker linked balloons", () => {
    const page = makeWave13Page();
    // Make link bidirectional and clear secondary tail_target (same speaker Nova)
    page.slots.s1.balloons[0].linked_to = "bal_2";
    page.slots.s1.balloons[1].tail_target = null;

    const html = renderToStaticMarkup(
      <B5Canvas
        slug="wave13-dedup"
        page={page}
        templateMeta={TEMPLATE_RADIAL}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId={null}
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn().mockResolvedValue(undefined)}
        onCommitLettering={vi.fn().mockResolvedValue(undefined)}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn().mockResolvedValue(undefined)}
      />
    );

    const bridgeMatches = html.match(/data-testid="letter-balloon-bridge-\d+"/g) ?? [];
    expect(bridgeMatches).toHaveLength(1);
    // Only balloon #1 draws a dashed tail guide line; balloon #2's redundant tail is suppressed WYSIWYG
    const dashedTailGuides = html.match(/stroke="#E5484D" stroke-width="0.6"/g) ?? [];
    expect(dashedTailGuides).toHaveLength(1);
  });
});

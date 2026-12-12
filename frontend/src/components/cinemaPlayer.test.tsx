import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  buildSpreadPairs,
  ComicPlayerModal,
  computeCinemaCameraTransform,
} from "./ComicPlayerModal";
import { CastBibleModal } from "./CastBibleModal";
import { TopBar } from "./TopBar";
import type { Page, ProjectState } from "../types/api";

function makePage(pageNumber: number, templateId: Page["template_id"]): Page {
  return {
    page_number: pageNumber,
    template_id: templateId,
    scene_header: `SCENE ${pageNumber}`,
    composite_path: `pages/page_${pageNumber}.png`,
    cover_meta: {
      cover_title: "ESPRESSO NOIR",
      cover_subtitle: "The Case of the Stolen Shot",
      issue_badge: "ISSUE #01",
      tagline: "Dark roast. Darker alleys.",
      credits: "PanelPress",
      synopsis: "A raccoon detective chases an espresso machine.",
      dossier_subject: "DOSSIER",
      dossier_fields: [],
      colophon: "PanelPress",
      barcode_code: "123",
      accent_color: "#E5484D",
      hide_inset: false,
    },
    slots: {},
    snapshots: [],
  };
}

function makeProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "demo-noir",
    title: "Espresso Noir",
    subtitle: "Stolen Shot",
    issue_badge: "ISSUE #01",
    synopsis: "A noir raccoon detective story.",
    autonomy_level: 5,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: "piper-tiiny",
    render_mode: "bw_manga",
    reading_direction: "rtl",
    narrator_voice_description: "Smoky noir narrator",
    cast: {
      rue: {
        id: "rue",
        name: "Rue",
        canonical_hair_lock: "masked raccoon detective",
        negative_hair_bans: [],
        default_wardrobe: "rumpled trenchcoat",
        accessories: "brass magnifying glass",
        voice_description: "Raspy mid-low detective drawl",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: [],
        variant_sheets: {},
      },
    },
    pages: [
      makePage(1, "front_cover_hero"),
      makePage(2, "establishing_5panel"),
      makePage(3, "turning_point_4panel"),
      makePage(4, "back_cover_dossier"),
    ],
    chat_history: [],
    pdf_path: "exports/demo-noir.pdf",
    continuity_sheet_path: null,
    created_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:00:00Z",
  };
}

describe("Wave 2 Cinema Player & Voice Cast UI", () => {
  it("computes camera focus transforms and comic flipbook spreads", () => {
    const full = computeCinemaCameraTransform([0, 0, 1, 1], true);
    expect(full).toBe("translate3d(0%, 0%, 0) scale(1)");

    const zoomed = computeCinemaCameraTransform([0.02, 0.04, 0.48, 0.36], true);
    expect(zoomed).toContain("scale(");
    expect(zoomed).toContain("translate3d(");

    const noZoom = computeCinemaCameraTransform([0.02, 0.04, 0.48, 0.36], false);
    expect(noZoom).toBe("translate3d(0%, 0%, 0) scale(1)");

    const pairs = buildSpreadPairs(makeProject().pages);
    expect(pairs.map((p) => p.map((x) => x.page_number))).toEqual([
      [1],
      [2, 3],
      [4],
    ]);
  });

  it("renders ComicPlayerModal theater controls and voice switches", () => {
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={makeProject()}
        cacheBust={1}
        pdfUrl="/api/projects/demo-noir/files/exports/demo-noir.pdf"
      />
    );
    expect(html).toContain('data-testid="comic-player-modal"');
    expect(html).toContain('data-testid="player-mode-cinema"');
    expect(html).toContain('data-testid="player-mode-spread"');
    expect(html).toContain('data-testid="player-voice-cast"');
    expect(html).toContain('data-testid="player-voice-single"');
    expect(html).toContain('data-testid="player-play-pause"');
    expect(html).toContain('data-testid="player-autoadvance-toggle"');
    expect(html).toContain('role="toolbar"');
  });

  it("renders TopBar Play Comic button and CastBibleModal Voice Design + Auto-Cast + Audition controls", () => {
    const project = makeProject();
    const topHtml = renderToStaticMarkup(
      <TopBar
        project={project}
        studioView="canvas"
        onChangeView={vi.fn()}
        dotStatus="online"
        onOpenProjects={vi.fn()}
        onOpenEngines={vi.fn()}
        onOpenPlayer={vi.fn()}
      />
    );
    expect(topHtml).toContain('data-testid="topbar-play-comic-btn"');

    const castHtml = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={vi.fn()}
        project={project}
        cacheBust={1}
        onSaveCast={vi.fn(async () => {})}
        onGenerateCastSheet={vi.fn(async () => {})}
        onRemoveCastSheet={vi.fn(async () => {})}
      />
    );
    expect(castHtml).toContain('data-testid="cast-modal-autocast-voices"');
    expect(castHtml).toContain('data-testid="cast-voice-desc-rue"');
    expect(castHtml).toContain('data-testid="cast-voice-audition-rue"');
    expect(castHtml).toContain("Raspy mid-low detective drawl");
  });
});

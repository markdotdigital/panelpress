import { describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import {
  ComicPlayerModal,
  buildSpreadPairs,
  formatSpreadLabel,
  orderSpreadForDisplay,
} from "../components/ComicPlayerModal";
import { B5Canvas } from "../components/B5Canvas";
import { TopBar } from "../components/TopBar";
import { TelemetryDrawer } from "../components/TelemetryDrawer";
import { PageStrip } from "../components/PageStrip";
import type { KomaTemplateId, KomaTemplateMeta, Page, ProjectState } from "../types/api";

function makePage(pageNumber: number, templateId: KomaTemplateId): Page {
  return {
    page_number: pageNumber,
    template_id: templateId,
    scene_header: `Page ${pageNumber}`,
    cover_meta:
      templateId === "front_cover_hero" || templateId === "back_cover_dossier"
        ? {
            cover_title: "THE GLASS OBSERVATORY",
            cover_subtitle: "ISSUE #01",
            issue_badge: "ISSUE #01",
            tagline: "One eclipse. Zero seconds.",
            credits: "PanelPress",
            synopsis: "A 7-page comic issue.",
            dossier_subject: "ARCHIVE",
            dossier_fields: [],
            colophon: "PanelPress",
            barcode_code: "978-4-08-882026-1",
            accent_color: "#E5484D",
            hide_inset: true,
          }
        : null,
    composite_path: `pages/page_${String(pageNumber).padStart(3, "0")}.png`,
    critic_report: null,
    snapshots: [],
    slots: {
      s1: {
        slot_id: "s1",
        panel_id: `p${pageNumber}_s1`,
        panel_type: "character",
        shot_scale: "medium_shot",
        chunks: ["Hero in observatory", "", "", ""],
        negative_prompt: "",
        character_profile_ids: [],
        reference_images: [],
        lora_name: null,
        lora_strength: 0.75,
        crop_center: [0.5, 0.35],
        seed: null,
        engine_id: null,
        model: null,
        sampler: null,
        steps: null,
        cfg_scale: null,
        clip_skip: null,
        shift: null,
        approval_state: "draft",
        locked: false,
        active_render_id: `r_p${pageNumber}_s1`,
        renders: [],
        balloons: [],
        captions: [],
        sfx: [],
      },
      s2: {
        slot_id: "s2",
        panel_id: `p${pageNumber}_s2`,
        panel_type: "character",
        shot_scale: "close_up",
        chunks: ["", "", "", ""],
        negative_prompt: "",
        character_profile_ids: [],
        reference_images: [],
        lora_name: null,
        lora_strength: 0.75,
        crop_center: [0.5, 0.35],
        seed: null,
        engine_id: null,
        model: null,
        sampler: null,
        steps: null,
        cfg_scale: null,
        clip_skip: null,
        shift: null,
        approval_state: "draft",
        locked: false,
        active_render_id: null,
        renders: [],
        balloons: [],
        captions: [],
        sfx: [],
      },
    },
  };
}

function make7PageIssue(readingDirection: "ltr" | "rtl" = "ltr"): ProjectState {
  return {
    schema_version: 1,
    slug: "glass-observatory-01",
    title: "THE GLASS OBSERVATORY",
    subtitle: "Issue #01",
    issue_badge: "ISSUE #01",
    synopsis: "A complete 7-page comic issue.",
    chat_history: [],
    autonomy_level: 2,
    writing_pacing: "co_write",
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: null,
    default_tts_engine_id: "local-kokoro",
    cast: {},
    locations: {},
    chapter_outline: [],
    continuity: {
      current_time_of_day: "eclipse",
      weather: "clear",
      active_location_id: null,
      character_states: {},
      plot_facts: ["Meridian stopped."],
      last_updated_page: 6,
    },
    pages: [
      makePage(1, "front_cover_hero"),
      makePage(2, "establishing_5panel"),
      makePage(3, "dialogue_duel_5panel"),
      makePage(4, "turning_point_4panel"),
      makePage(5, "climax_resolution_spread"),
      makePage(6, "widescreen_3tier_cinema"),
      makePage(7, "back_cover_dossier"),
    ],
    render_mode: "color",
    reading_direction: readingDirection,
    style_preset: "ligne_claire",
    dialogue_font: "comic_neue",
    sfx_font: "bangers",
    title_font: "bangers",
    pdf_path: "exports/glass-observatory-01_tankobon.pdf",
    cbz_path: "exports/glass-observatory-01.cbz",
    webtoon_zip_path: "exports/glass-observatory-01_webtoon.zip",
    continuity_sheet_path: "exports/continuity_progression_sheet.png",
    narrator_voice_description: "",
    created_at: "2026-12-29T15:00:00Z",
    updated_at: "2026-12-29T15:00:00Z",
  };
}

describe("Wave 15 Issue-Scale Spread Reader, Cover Inset Hygiene & Cockpit Actions", () => {
  it("pairs 7-page issue spreads cleanly and orders LTR vs RTL leaves accurately", () => {
    const ltrIssue = make7PageIssue("ltr");
    const pairs = buildSpreadPairs(ltrIssue.pages);
    expect(pairs.map((p) => p.map((pg) => pg.page_number))).toEqual([
      [1],
      [2, 3],
      [4, 5],
      [6],
      [7],
    ]);

    expect(formatSpreadLabel(pairs[0])).toBe("Front Cover");
    expect(formatSpreadLabel(pairs[0], true)).toBe("FC");
    expect(formatSpreadLabel(pairs[1])).toBe("Pages 2–3");
    expect(formatSpreadLabel(pairs[1], true)).toBe("2–3");
    expect(formatSpreadLabel(pairs[3])).toBe("Page 6");
    expect(formatSpreadLabel(pairs[4])).toBe("Back Cover");
    expect(formatSpreadLabel(pairs[4], true)).toBe("BC");

    // LTR leaves stay [2, 3]; RTL manga spread puts Page 2 on the RIGHT ([3, 2])!
    expect(orderSpreadForDisplay(pairs[1], "ltr").map((p) => p.page_number)).toEqual([2, 3]);
    expect(orderSpreadForDisplay(pairs[1], "rtl").map((p) => p.page_number)).toEqual([3, 2]);
    // Single-page covers stay unchanged in both directions
    expect(orderSpreadForDisplay(pairs[0], "rtl").map((p) => p.page_number)).toEqual([1]);
    expect(orderSpreadForDisplay(pairs[4], "rtl").map((p) => p.page_number)).toEqual([7]);

    // Mobile single-page flipbook mode steps 1 page at a time across all 7 pages
    const mobileLeaves = buildSpreadPairs(ltrIssue.pages, { singlePage: true });
    expect(mobileLeaves.map((p) => p.map((pg) => pg.page_number))).toEqual([
      [1],
      [2],
      [3],
      [4],
      [5],
      [6],
      [7],
    ]);
  });

  it("opens ComicPlayerModal directly in 2-Page Spread Reader with RTL leaf ordering, footer-stacked scrubber, and spread badge", () => {
    const rtlIssue = make7PageIssue("rtl");
    const html = renderToStaticMarkup(
      <ComicPlayerModal
        open={true}
        onClose={vi.fn()}
        project={rtlIssue}
        cacheBust={1}
        initialPageNumber={2}
        initialViewMode="spread"
        pdfUrl="/api/projects/glass-observatory-01/files/exports/glass-observatory-01_tankobon.pdf"
      />
    );

    expect(html).toContain('data-testid="player-spread-stage"');
    expect(html).toContain('data-reading-direction="rtl"');
    expect(html).toContain('data-testid="spread-scrubber"');
    expect(html).toContain('data-testid="spread-pill-0"');
    expect(html).toContain('data-testid="spread-pill-4"');
    expect(html).toContain('data-testid="spread-zoom-toggle"');
    expect(html).toContain('data-testid="player-topbar-view-toggle"');
    // Topbar badge reflects the active spread ("2–3"), not just "P2"
    expect(html).toMatch(/data-testid="player-topbar-page-badge"[^>]*>2–3</);
    // Scrubber sits inside <footer> cleanly ABOVE player-watch-hud (never buried behind footer!)
    const footerStart = html.indexOf("<footer");
    const scrubberIdx = html.indexOf('data-testid="spread-scrubber"');
    const watchHudIdx = html.indexOf('data-testid="player-watch-hud"');
    expect(footerStart).toBeGreaterThan(-1);
    expect(scrubberIdx).toBeGreaterThan(footerStart);
    expect(watchHudIdx).toBeGreaterThan(scrubberIdx);
    // In RTL spread 2-3, Page 3 appears before Page 2 in DOM (left-to-right visual flow)
    const idxP3 = html.indexOf('data-testid="spread-page-3"');
    const idxP2 = html.indexOf('data-testid="spread-page-2"');
    expect(idxP3).toBeGreaterThan(-1);
    expect(idxP2).toBeGreaterThan(idxP3);
    // In RTL, left edge button is Next spread, right edge button is Previous spread
    expect(html).toContain('aria-label="Next spread (RTL)"');
    expect(html).toContain('aria-label="Previous spread (RTL)"');
  });

  it("renders TopBar Read Issue button and Studio Cockpit issue-wide Polish & Export All controls", () => {
    const issue = make7PageIssue("ltr");
    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={issue}
        studioView="canvas"
        onChangeView={vi.fn()}
        dotStatus="online"
        onOpenProjects={vi.fn()}
        onOpenEngines={vi.fn()}
        onOpenReader={vi.fn()}
        onOpenPlayer={vi.fn()}
      />
    );
    expect(topBarHtml).toContain('data-testid="topbar-read-issue-btn"');
    expect(topBarHtml).toContain('data-testid="topbar-play-comic-btn"');

    const cockpitHtml = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={vi.fn()}
        activeProject={issue}
        initialTab="diagnostics"
      />
    );
    expect(cockpitHtml).toContain('data-testid="cockpit-polish-issue-btn"');
    expect(cockpitHtml).toContain('data-testid="cockpit-export-all-btn"');
    expect(cockpitHtml).toContain('data-testid="cockpit-export-multimedia-toggle"');
  });

  it("hides hidden cover inset s2 on interactive B5Canvas when cover_meta.hide_inset is true", () => {
    const issue = make7PageIssue("ltr");
    const coverTpl: KomaTemplateMeta = {
      description: "Front Cover",
      is_cover: true,
      cover_role: "front",
      slot_count: 2,
      inset_slots: ["s2"],
      slots: [
        {
          slot_id: "s1",
          role: "cover_hero",
          bbox: [32, 68, 1248, 1784],
          polygon: [
            [32, 68],
            [1248, 68],
            [1248, 1784],
            [32, 1784],
          ],
          is_inset: false,
          native_size: [1024, 1408],
        },
        {
          slot_id: "s2",
          role: "cover_inset",
          bbox: [820, 1180, 1210, 1620],
          polygon: [
            [820, 1180],
            [1210, 1180],
            [1210, 1620],
            [820, 1620],
          ],
          is_inset: true,
          native_size: [512, 512],
        },
      ],
    };

    const hiddenHtml = renderToStaticMarkup(
      <B5Canvas
        slug={issue.slug}
        page={issue.pages[0]}
        templateMeta={coverTpl}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn()}
        onCommitLettering={vi.fn()}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn()}
      />
    );
    expect(hiddenHtml).toContain('data-testid="panel-slot-s1"');
    expect(hiddenHtml).not.toContain('data-testid="panel-slot-s2"');

    // When hide_inset is false, inset s2 IS visible
    const shownPage: Page = {
      ...issue.pages[0],
      cover_meta: { ...issue.pages[0].cover_meta!, hide_inset: false },
    };
    const shownHtml = renderToStaticMarkup(
      <B5Canvas
        slug={issue.slug}
        page={shownPage}
        templateMeta={coverTpl}
        mode="view"
        activeSlotId="s1"
        renderProgress={{}}
        engines={[]}
        defaultImageEngineId="blueprint-local"
        cacheBust={1}
        onSelectSlot={vi.fn()}
        onSwipePage={vi.fn()}
        onToggleSlotLock={vi.fn()}
        onCommitLettering={vi.fn()}
        onExitLetterMode={vi.fn()}
        onSubmitInpaint={vi.fn()}
      />
    );
    expect(shownHtml).toContain('data-testid="panel-slot-s2"');
  });

  it("excludes hidden cover inset s2 from PageStrip uncomposited slot count badge", () => {
    const issue = make7PageIssue("ltr");
    issue.pages[0].composite_path = null; // Force slot counter badge display
    const templates = {
      front_cover_hero: {
        description: "Front Cover",
        is_cover: true,
        cover_role: "front",
        slot_count: 2,
        inset_slots: ["s2"],
        slots: [],
      },
    } as unknown as Record<KomaTemplateId, KomaTemplateMeta>;

    const html = renderToStaticMarkup(
      <PageStrip
        slug={issue.slug}
        pages={[issue.pages[0]]}
        activePageNumber={1}
        templates={templates}
        cacheBust={1}
        onSelectPage={vi.fn()}
        onAddPage={vi.fn()}
        onClonePage={vi.fn()}
        onDeletePage={vi.fn()}
        onMovePage={vi.fn()}
        onSwitchTemplate={vi.fn()}
      />
    );
    // s1 rendered, hidden s2 excluded => 1/1 (NOT 1/2!)
    expect(html).toContain("1/1");
    expect(html).not.toContain("1/2");
  });
});

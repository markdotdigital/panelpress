import { describe, expect, it } from "vitest";
import { buildStudioTitle, buildStudioUrl, parseStudioUrl } from "./urlState";

describe("urlState helpers", () => {
  it("parses project, page, slot, and tab cleanly", () => {
    expect(parseStudioUrl("/", "")).toEqual({
      slug: null,
      pageNumber: null,
      slotId: null,
      slotTab: "inspect",
    });

    expect(parseStudioUrl("/projects/goldilocks-live-v5/p/4", "")).toEqual({
      slug: "goldilocks-live-v5",
      pageNumber: 4,
      slotId: null,
      slotTab: "inspect",
    });

    expect(
      parseStudioUrl("/projects/goldilocks-live-v5/p/4/s/3", "?tab=director")
    ).toEqual({
      slug: "goldilocks-live-v5",
      pageNumber: 4,
      slotId: "s3",
      slotTab: "director",
    });

    expect(
      parseStudioUrl("/projects/goldilocks-live-v5/p/4/s/s4/", "")
    ).toEqual({
      slug: "goldilocks-live-v5",
      pageNumber: 4,
      slotId: "s4",
      slotTab: "inspect",
    });

    expect(
      parseStudioUrl("/projects/goldilocks-live-v5/p/4/", "?slot=S2&tab=director")
    ).toEqual({
      slug: "goldilocks-live-v5",
      pageNumber: 4,
      slotId: "s2",
      slotTab: "director",
    });

    expect(parseStudioUrl("/projects/my%20comic", "?slot=bad/slot&tab=weird")).toEqual({
      slug: "my comic",
      pageNumber: null,
      slotId: null,
      slotTab: "inspect",
    });

    expect(parseStudioUrl("/projects/demo/p/0", "?slot=s1")).toEqual({
      slug: "demo",
      pageNumber: null,
      slotId: "s1",
      slotTab: "inspect",
    });
  });

  it("builds canonical studio URLs", () => {
    expect(buildStudioUrl({ slug: "goldilocks-live-v5", pageNumber: 4 })).toBe(
      "/projects/goldilocks-live-v5/p/4"
    );
    expect(
      buildStudioUrl({
        slug: "goldilocks-live-v5",
        pageNumber: 4,
        slotId: "s1",
        slotTab: "inspect",
      })
    ).toBe("/projects/goldilocks-live-v5/p/4/s/1");
    expect(
      buildStudioUrl({
        slug: "goldilocks-live-v5",
        pageNumber: 4,
        slotId: "s1",
        slotTab: "director",
      })
    ).toBe("/projects/goldilocks-live-v5/p/4/s/1?tab=director");
    expect(
      buildStudioUrl({
        slug: "goldilocks-live-v5",
        pageNumber: 4,
        slotId: "cover_hero",
        slotTab: "inspect",
      })
    ).toBe("/projects/goldilocks-live-v5/p/4/s/cover_hero");
  });

  it("formats studio document titles", () => {
    expect(buildStudioTitle({})).toBe("PANELPRESS — Studio");
    expect(buildStudioTitle({ projectTitle: "Goldilocks", pageNumber: 4 })).toBe(
      "P4 · Goldilocks — PanelPress"
    );
    expect(
      buildStudioTitle({
        projectTitle: "Goldilocks",
        pageNumber: 4,
        slotId: "s1",
        slotOpen: true,
      })
    ).toBe("P4 S1 · Goldilocks — PanelPress");
    expect(
      buildStudioTitle({
        projectTitle: "Goldilocks",
        pageNumber: 4,
        slotId: "s1",
        slotOpen: false,
      })
    ).toBe("P4 · Goldilocks — PanelPress");
  });
});

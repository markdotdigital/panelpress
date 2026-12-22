export type SlotSheetTab = "inspect" | "director";

export interface StudioUrlState {
  slug: string | null;
  pageNumber: number | null;
  slotId: string | null;
  slotTab: SlotSheetTab;
  watch: boolean;
}

const PROJECT_PATH_RE = /^\/projects\/([^/]+)(?:\/p\/(\d+)(?:\/s\/([^/]+))?)?\/?$/i;
const SAFE_SLOT_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/i;
const NUMERIC_SLOT_PATH_RE = /^\d+$/;
const CANONICAL_S_SLOT_RE = /^s(\d+)$/i;

export function parseStudioUrl(pathname: string, search: string): StudioUrlState {
  const cleanPath = (pathname || "/").trim();
  const match = cleanPath.match(PROJECT_PATH_RE);
  if (!match) {
    return {
      slug: null,
      pageNumber: null,
      slotId: null,
      slotTab: "inspect",
      watch: false,
    };
  }

  let slug: string | null = null;
  try {
    const decoded = decodeURIComponent(match[1]).trim();
    slug = decoded.length > 0 ? decoded : null;
  } catch {
    slug = match[1].trim() || null;
  }

  let pageNumber: number | null = null;
  if (match[2]) {
    const parsedPage = Number.parseInt(match[2], 10);
    if (Number.isFinite(parsedPage) && parsedPage >= 1) {
      pageNumber = parsedPage;
    }
  }

  let pathSlot: string | null = null;
  if (match[3]) {
    let rawPathSlot = "";
    try {
      rawPathSlot = decodeURIComponent(match[3]).trim();
    } catch {
      rawPathSlot = match[3].trim();
    }
    if (NUMERIC_SLOT_PATH_RE.test(rawPathSlot)) {
      pathSlot = `s${rawPathSlot}`;
    } else if (SAFE_SLOT_RE.test(rawPathSlot)) {
      pathSlot = rawPathSlot.toLowerCase();
    }
  }

  const params = new URLSearchParams(search || "");
  const rawQuerySlot = (params.get("slot") ?? "").trim();
  const querySlot = SAFE_SLOT_RE.test(rawQuerySlot) ? rawQuerySlot.toLowerCase() : null;
  const slotId = pathSlot ?? querySlot;
  const rawTab = (params.get("tab") ?? "").trim().toLowerCase();
  const slotTab: SlotSheetTab = rawTab === "director" ? "director" : "inspect";
  const rawWatch = (params.get("watch") ?? "").trim().toLowerCase();
  const watch = rawWatch === "1" || rawWatch === "true";

  return {
    slug,
    pageNumber,
    slotId,
    slotTab,
    watch,
  };
}

export function buildStudioUrl(state: {
  slug: string;
  pageNumber: number;
  slotId?: string | null;
  slotTab?: SlotSheetTab;
  watch?: boolean;
}): string {
  const safePage = Number.isFinite(state.pageNumber)
    ? Math.max(1, Math.floor(state.pageNumber))
    : 1;
  if (state.watch) {
    return `/projects/${encodeURIComponent(state.slug)}/p/${safePage}?watch=1`;
  }
  const cleanSlot = state.slotId ? state.slotId.trim() : "";
  let basePath = `/projects/${encodeURIComponent(state.slug)}/p/${safePage}`;
  if (cleanSlot) {
    const canonMatch = cleanSlot.match(CANONICAL_S_SLOT_RE);
    const slotSegment = canonMatch
      ? canonMatch[1]
      : encodeURIComponent(cleanSlot.toLowerCase());
    basePath = `${basePath}/s/${slotSegment}`;
  }
  if (!cleanSlot || state.slotTab !== "director") {
    return basePath;
  }
  const params = new URLSearchParams();
  params.set("tab", "director");
  return `${basePath}?${params.toString()}`;
}

export function buildStudioTitle(state: {
  projectTitle?: string | null;
  pageNumber?: number | null;
  slotId?: string | null;
  slotOpen?: boolean;
  watch?: boolean;
}): string {
  const title = (state.projectTitle ?? "").trim();
  if (!title) {
    return "PANELPRESS — Studio";
  }
  const pageNum =
    typeof state.pageNumber === "number" && Number.isFinite(state.pageNumber) && state.pageNumber >= 1
      ? Math.floor(state.pageNumber)
      : null;
  if (state.watch) {
    return pageNum ? `P${pageNum} · Watch · ${title} — PanelPress` : `Watch · ${title} — PanelPress`;
  }
  const slotId = (state.slotId ?? "").trim();
  if (pageNum && state.slotOpen && slotId) {
    return `P${pageNum} ${slotId.toUpperCase()} · ${title} — PanelPress`;
  }
  if (pageNum) {
    return `P${pageNum} · ${title} — PanelPress`;
  }
  return `${title} — PanelPress`;
}

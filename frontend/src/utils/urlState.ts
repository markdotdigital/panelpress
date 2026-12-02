export type SlotSheetTab = "inspect" | "director";

export interface StudioUrlState {
  slug: string | null;
  pageNumber: number | null;
  slotId: string | null;
  slotTab: SlotSheetTab;
}

const PROJECT_PATH_RE = /^\/projects\/([^/]+)(?:\/p\/(\d+))?\/?$/i;
const SAFE_SLOT_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/i;

export function parseStudioUrl(pathname: string, search: string): StudioUrlState {
  const cleanPath = (pathname || "/").trim();
  const match = cleanPath.match(PROJECT_PATH_RE);
  if (!match) {
    return {
      slug: null,
      pageNumber: null,
      slotId: null,
      slotTab: "inspect",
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

  const params = new URLSearchParams(search || "");
  const rawSlot = (params.get("slot") ?? "").trim();
  const slotId = SAFE_SLOT_RE.test(rawSlot) ? rawSlot.toLowerCase() : null;
  const rawTab = (params.get("tab") ?? "").trim().toLowerCase();
  const slotTab: SlotSheetTab = rawTab === "director" ? "director" : "inspect";

  return {
    slug,
    pageNumber,
    slotId,
    slotTab,
  };
}

export function buildStudioUrl(state: {
  slug: string;
  pageNumber: number;
  slotId?: string | null;
  slotTab?: SlotSheetTab;
}): string {
  const safePage = Number.isFinite(state.pageNumber)
    ? Math.max(1, Math.floor(state.pageNumber))
    : 1;
  const basePath = `/projects/${encodeURIComponent(state.slug)}/p/${safePage}`;
  const cleanSlot = state.slotId ? state.slotId.trim() : "";
  if (!cleanSlot) {
    return basePath;
  }
  const params = new URLSearchParams();
  params.set("slot", cleanSlot);
  if (state.slotTab === "director") {
    params.set("tab", "director");
  }
  return `${basePath}?${params.toString()}`;
}

export function buildStudioTitle(state: {
  projectTitle?: string | null;
  pageNumber?: number | null;
  slotId?: string | null;
  slotOpen?: boolean;
}): string {
  const title = (state.projectTitle ?? "").trim();
  if (!title) {
    return "PANELPRESS — Studio";
  }
  const pageNum =
    typeof state.pageNumber === "number" && Number.isFinite(state.pageNumber) && state.pageNumber >= 1
      ? Math.floor(state.pageNumber)
      : null;
  const slotId = (state.slotId ?? "").trim();
  if (pageNum && state.slotOpen && slotId) {
    return `P${pageNum} ${slotId.toUpperCase()} · ${title} — PanelPress`;
  }
  if (pageNum) {
    return `P${pageNum} · ${title} — PanelPress`;
  }
  return `${title} — PanelPress`;
}

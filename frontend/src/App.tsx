import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Plug, Plus, ShieldAlert, Sparkles, X } from "lucide-react";
import * as api from "./api/client";
import { ApiError, isApprovalRequiredResponse, projectFileUrl } from "./api/client";
import { getSlotRenderProgress, useProjectStream } from "./hooks/useProjectStream";
import type {
  ActionPlan,
  ActionPlanApproveRequest,
  ActionPlanApproveResponse,
  ApprovalScope,
  AutonomyLevel,
  Balloon,
  CanvasMode,
  Caption,
  CastMember,
  CoverMeta,
  DotStatus,
  EngineEntry,
  EngineModelEntry,
  FontCatalogEntry,
  KomaTemplateId,
  KomaTemplateMeta,
  NormPoint,
  PageAutoPolishResponse,
  PageRenderBatchState,
  ProjectState,
  ProjectSummary,
  SfxItem,
  Slot,
  SlotAutofixResponse,
  SlotQaRequest,
  SlotQaResponse,
  StudioView,
  ToastItem,
  WritingPacingMode,
} from "./types/api";
import { isQaPassed } from "./types/api";
import {
  buildApprovalAlertFrom202,
  isNonImageModelName,
  resolveEngineImageModel,
} from "./utils/slice3";
import {
  buildStudioTitle,
  buildStudioUrl,
  parseStudioUrl,
  type SlotSheetTab,
} from "./utils/urlState";
import { TopBar } from "./components/TopBar";
import { PageStrip } from "./components/PageStrip";
import { CanvasToolbar } from "./components/CanvasToolbar";
import { RenderStatusBanner } from "./components/RenderStatusBanner";
import { B5Canvas } from "./components/B5Canvas";
import { ModePill } from "./components/ModePill";
import { SlotSheet } from "./components/SlotSheet";
import { DirectorChatPane, type DirectorChatPaneProps, type PlanNotice } from "./components/DirectorChatPane";
import type { CinemaViewMode } from "./components/ComicPlayerModal";
import { KeyboardShortcutsModal } from "./components/KeyboardShortcutsModal";
import { DEFAULT_BUNDLED_FONTS, cssFontFamilyFor, ensureFontFacesLoaded } from "./utils/fonts";
import { countMissingCastSheets, getMissingCastMembersForSlots } from "./utils/castRefs";

const ProjectModal = lazy(() =>
  import("./components/ProjectModal").then((m) => ({ default: m.ProjectModal }))
);
const ChapterStudioModal = lazy(() =>
  import("./components/ChapterStudioModal").then((m) => ({ default: m.ChapterStudioModal }))
);
const TelemetryDrawer = lazy(() =>
  import("./components/TelemetryDrawer").then((m) => ({ default: m.TelemetryDrawer }))
);
const ComicPlayerModal = lazy(() =>
  import("./components/ComicPlayerModal").then((m) => ({ default: m.ComicPlayerModal }))
);
const StoryboardWizardModal = lazy(() =>
  import("./components/StoryboardWizardModal").then((m) => ({ default: m.StoryboardWizardModal }))
);
const CastBibleModal = lazy(() =>
  import("./components/CastBibleModal").then((m) => ({ default: m.CastBibleModal }))
);
const EnginesDrawer = lazy(() =>
  import("./components/EnginesDrawer").then((m) => ({ default: m.EnginesDrawer }))
);
const OnboardingWizardModal = lazy(() =>
  import("./components/OnboardingWizardModal").then((m) => ({ default: m.OnboardingWizardModal }))
);
const WorldbookModal = lazy(() =>
  import("./components/WorldbookModal").then((m) => ({ default: m.WorldbookModal }))
);
const McpConnectModal = lazy(() =>
  import("./components/McpConnectModal").then((m) => ({ default: m.McpConnectModal }))
);
const CoverMetaModal = lazy(() =>
  import("./components/CoverMetaModal").then((m) => ({ default: m.CoverMetaModal }))
);
const PanelQuickDrawer = lazy(() =>
  import("./components/PanelQuickDrawer").then((m) => ({ default: m.PanelQuickDrawer }))
);

const ACTIVE_SLUG_KEY = "panelpress.activeSlug";

export function App() {
  const [isDesktop, setIsDesktop] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1024 : false
  );
  const [studioView, setStudioView] = useState<StudioView>("canvas");
  const [canvasMode, setCanvasMode] = useState<CanvasMode>("view");
  const [showCanvasBadges, setShowCanvasBadges] = useState(false);
  const [showRawArt, setShowRawArt] = useState(false);

  const [dotStatus, setDotStatus] = useState<DotStatus>("offline");
  const [templates, setTemplates] = useState<Record<KomaTemplateId, KomaTemplateMeta>>(
    {} as Record<KomaTemplateId, KomaTemplateMeta>
  );
  const [engines, setEngines] = useState<EngineEntry[]>([]);
  const [activeEngineModels, setActiveEngineModels] = useState<EngineModelEntry[]>([]);
  const [activeEngineLoras, setActiveEngineLoras] = useState<EngineModelEntry[]>([]);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [project, setProject] = useState<ProjectState | null>(null);
  const [activePageNumber, setActivePageNumber] = useState<number>(1);
  const [activeSlotId, setActiveSlotId] = useState<string>("s1");
  const [slotSheetOpen, setSlotSheetOpen] = useState(false);
  const [slotSheetTab, setSlotSheetTab] = useState<SlotSheetTab>("inspect");
  const isApplyingPopstateRef = useRef(false);
  const pendingPopstateSlugRef = useRef<string | null>(null);
  const lastSyncedRouteRef = useRef<{
    slug: string;
    pageNumber: number;
    slotId: string;
    slotOpen: boolean;
    slotTab: SlotSheetTab;
    watch: boolean;
  } | null>(null);
  const projectRef = useRef<ProjectState | null>(null);
  const projectsRef = useRef<ProjectSummary[]>([]);
  projectRef.current = project;
  projectsRef.current = projects;

  const [projectsModalOpen, setProjectsModalOpen] = useState(false);
  const [enginesDrawerOpen, setEnginesDrawerOpen] = useState(false);
  const [activityDrawerOpen, setActivityDrawerOpen] = useState(false);
  const [coverModalOpen, setCoverModalOpen] = useState(false);
  const [castModalOpen, setCastModalOpen] = useState(false);
  const [worldbookModalOpen, setWorldbookModalOpen] = useState(false);
  const [chapterModalOpen, setChapterModalOpen] = useState(false);
  const [playerModalOpen, setPlayerModalOpen] = useState(false);
  const [playerInitialViewMode, setPlayerInitialViewMode] = useState<CinemaViewMode>("cinema");
  const [storyboardModalOpen, setStoryboardModalOpen] = useState(false);
  const [onboardingOpen, setOnboardingOpen] = useState(false);
  const [onboardingDismissed, setOnboardingDismissed] = useState(false);
  const [mcpModalOpen, setMcpModalOpen] = useState(false);
  const [shortcutsModalOpen, setShortcutsModalOpen] = useState(false);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [quickDrawerOpen, setQuickDrawerOpen] = useState(false);
  const [bundledFonts, setBundledFonts] = useState<FontCatalogEntry[]>(DEFAULT_BUNDLED_FONTS);

  const [lastPlanPreview, setLastPlanPreview] = useState<ActionPlan | null>(null);
  const [planNotices, setPlanNotices] = useState<Record<string, PlanNotice>>({});
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [busyPlanId, setBusyPlanId] = useState<string | null>(null);
  const [qaBusySlotKey, setQaBusySlotKey] = useState<string | null>(null);
  const [attachActiveSlotImage, setAttachActiveSlotImage] = useState<boolean>(true);
  const attachActiveSlotImageRef = useRef<boolean>(true);
  attachActiveSlotImageRef.current = attachActiveSlotImage;
  const [cacheBust, setCacheBust] = useState<number>(() => Date.now());
  const cacheBustTimerRef = useRef<number | null>(null);
  const bumpCacheBust = useCallback(() => {
    if (cacheBustTimerRef.current !== null) {
      window.clearTimeout(cacheBustTimerRef.current);
    }
    cacheBustTimerRef.current = window.setTimeout(() => {
      cacheBustTimerRef.current = null;
      setCacheBust(Date.now());
    }, 200);
  }, []);
  useEffect(() => {
    return () => {
      if (cacheBustTimerRef.current !== null) {
        window.clearTimeout(cacheBustTimerRef.current);
        cacheBustTimerRef.current = null;
      }
    };
  }, []);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [bootLoading, setBootLoading] = useState(true);
  const [pageBatch, setPageBatch] = useState<PageRenderBatchState | null>(null);
  const [autoPolishJob, setAutoPolishJob] = useState<{
    jobId: string;
    slug: string;
    pageNumber: number;
    progressPct: number | null;
    detail: string;
  } | null>(null);
  const autoPolishPollActiveRef = useRef(false);
  const activeSlugRef = useRef<string | null>(null);
  activeSlugRef.current = project?.slug ?? null;
  const [failedBatch, setFailedBatch] = useState<{
    pageNumber: number;
    slotIds: string[];
    engineId: string;
    engineName: string;
  } | null>(null);
  const stopBatchRef = useRef(false);

  const pushToast = useCallback((kind: ToastItem["kind"], message: string) => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, kind === "error" ? 10000 : 4500);
  }, []);

  const activeTurnRef = useRef<{
    slug: string;
    turnId: string;
    controller: AbortController;
  } | null>(null);

  useEffect(() => {
    const onResize = () => setIsDesktop(window.innerWidth >= 1024);
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      autoPolishPollActiveRef.current = false;
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName ?? "";
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        Boolean(target?.isContentEditable)
      ) {
        return;
      }
      const hasNativeDialogOpen =
        typeof document !== "undefined" && Boolean(document.querySelector("dialog[open]"));
      const anyBlockingModalOpen =
        projectsModalOpen ||
        enginesDrawerOpen ||
        activityDrawerOpen ||
        coverModalOpen ||
        castModalOpen ||
        worldbookModalOpen ||
        chapterModalOpen ||
        playerModalOpen ||
        onboardingOpen ||
        mcpModalOpen ||
        shortcutsModalOpen ||
        storyboardModalOpen ||
        quickDrawerOpen ||
        hasNativeDialogOpen;
      if (e.key === "?") {
        if (!anyBlockingModalOpen || shortcutsModalOpen) {
          e.preventDefault();
          setShortcutsModalOpen((v) => !v);
        }
        return;
      }
      if (e.key === "c" || e.key === "C") {
        if (!anyBlockingModalOpen && projectRef.current) {
          e.preventDefault();
          setCastModalOpen(true);
        }
        return;
      }
      if (anyBlockingModalOpen) return;
      if (e.key === "1") {
        setCanvasMode("view");
      } else if (e.key === "2") {
        setCanvasMode("letter");
      } else if (e.key === "3") {
        setCanvasMode("mask");
      } else if (e.key === " " && projectRef.current) {
        if (target?.closest("button, a, [role='button'], summary")) return;
        e.preventDefault();
        setPlayerModalOpen(true);
      } else if (
        e.key === "ArrowLeft" &&
        projectRef.current &&
        canvasMode === "view" &&
        !slotSheetOpen
      ) {
        const curPages = projectRef.current.pages;
        setActivePageNumber((prev) => {
          const idx = curPages.findIndex((p) => p.page_number === prev);
          return idx > 0 ? curPages[idx - 1].page_number : prev;
        });
      } else if (
        e.key === "ArrowRight" &&
        projectRef.current &&
        canvasMode === "view" &&
        !slotSheetOpen
      ) {
        const curPages = projectRef.current.pages;
        setActivePageNumber((prev) => {
          const idx = curPages.findIndex((p) => p.page_number === prev);
          return idx >= 0 && idx < curPages.length - 1 ? curPages[idx + 1].page_number : prev;
        });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    projectsModalOpen,
    enginesDrawerOpen,
    activityDrawerOpen,
    coverModalOpen,
    castModalOpen,
    worldbookModalOpen,
    chapterModalOpen,
    playerModalOpen,
    onboardingOpen,
    mcpModalOpen,
    shortcutsModalOpen,
    storyboardModalOpen,
    quickDrawerOpen,
    canvasMode,
    slotSheetOpen,
  ]);

  const refreshEnginesAndHealth = useCallback(async () => {
    try {
      const [h, engList] = await Promise.all([api.fetchHealth(false), api.fetchEngines()]);
      setDotStatus(h.dot_status);
      setTemplates(h.koma_templates);
      setEngines(engList);
    } catch {
      setDotStatus("offline");
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.setInterval !== "function") {
      return;
    }
    const id = window.setInterval(() => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") {
        return;
      }
      void refreshEnginesAndHealth();
    }, 8000);
    return () => window.clearInterval(id);
  }, [refreshEnginesAndHealth]);

  const projectLoadSeqRef = useRef(0);

  const loadProjectBySlug = useCallback(
    async (
      slug: string,
      opts?: {
        preferredPage?: number | null;
        preferredSlotId?: string | null;
        openSlotSheet?: boolean;
        preferredSlotTab?: SlotSheetTab;
      }
    ) => {
      const seq = ++projectLoadSeqRef.current;
      const loaded = await api.getProject(slug);
      if (seq !== projectLoadSeqRef.current) return loaded;
      setProject(loaded);
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(ACTIVE_SLUG_KEY, loaded.slug);
      }
      const resolvePage = (prev: number) => {
        if (opts?.preferredPage !== undefined) {
          if (
            opts.preferredPage !== null &&
            loaded.pages.some((p) => p.page_number === opts.preferredPage)
          ) {
            return opts.preferredPage;
          }
          return loaded.pages[0]?.page_number ?? 1;
        }
        return loaded.pages.some((p) => p.page_number === prev)
          ? prev
          : loaded.pages[0]?.page_number ?? 1;
      };
      if (opts?.preferredSlotId !== undefined || opts?.openSlotSheet !== undefined) {
        const targetPageNum = resolvePage(loaded.pages[0]?.page_number ?? 1);
        setActivePageNumber(targetPageNum);
        const targetPage =
          loaded.pages.find((p) => p.page_number === targetPageNum) ?? loaded.pages[0] ?? null;
        const candidateSlotId = opts?.preferredSlotId ?? null;
        if (candidateSlotId && targetPage?.slots[candidateSlotId]) {
          setActiveSlotId(candidateSlotId);
          setSlotSheetOpen(Boolean(opts?.openSlotSheet));
          setSlotSheetTab(opts?.preferredSlotTab ?? "inspect");
        } else {
          setActiveSlotId(Object.keys(targetPage?.slots ?? {})[0] ?? "s1");
          setSlotSheetOpen(false);
          setSlotSheetTab("inspect");
        }
      } else {
        setActivePageNumber(resolvePage);
      }
      return loaded;
    },
    []
  );

  const refreshActiveProject = useCallback(async () => {
    if (!project?.slug) return;
    try {
      await loadProjectBySlug(project.slug);
    } catch {
      // Ignore transient network hiccups during background SSE refresh
    }
  }, [project?.slug, loadProjectBySlug]);

  // Initial bootstrap
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [h, engList, projList, fontsRes] = await Promise.all([
          api.fetchHealth(false),
          api.fetchEngines(),
          api.listProjects(),
          api.fetchFonts().catch(() => null),
        ]);
        if (!active) return;
        setDotStatus(h.dot_status);
        setTemplates(h.koma_templates);
        setEngines(engList);
        setProjects(projList);
        if (fontsRes?.fonts?.length) {
          setBundledFonts(fontsRes.fonts);
          ensureFontFacesLoaded(fontsRes.fonts);
        } else {
          ensureFontFacesLoaded(DEFAULT_BUNDLED_FONTS);
        }

        const initialUrl =
          typeof window !== "undefined" && window.location
            ? parseStudioUrl(window.location.pathname || "/", window.location.search || "")
            : {
                slug: null,
                pageNumber: null,
                slotId: null,
                slotTab: "inspect" as SlotSheetTab,
                watch: false,
              };
        const savedSlug =
          typeof window !== "undefined" && window.localStorage
            ? window.localStorage.getItem(ACTIVE_SLUG_KEY)
            : null;
        const urlSlugValid = Boolean(
          initialUrl.slug && projList.some((p) => p.slug === initialUrl.slug)
        );
        const preferred =
          (urlSlugValid ? initialUrl.slug : null) ??
          projList.find((p) => p.slug === savedSlug)?.slug ??
          projList[0]?.slug ??
          null;
        if (preferred) {
          await loadProjectBySlug(
            preferred,
            urlSlugValid
              ? {
                  preferredPage: initialUrl.pageNumber ?? 1,
                  preferredSlotId: initialUrl.slotId,
                  openSlotSheet: Boolean(initialUrl.slotId),
                  preferredSlotTab: initialUrl.slotTab,
                }
              : undefined
          );
          if (urlSlugValid && initialUrl.watch && active) {
            setPlayerModalOpen(true);
          }
        }
      } catch (err) {
        if (active) {
          pushToast(
            "error",
            err instanceof Error ? err.message : "Failed to connect to PanelPress server"
          );
        }
      } finally {
        if (active) setBootLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [loadProjectBySlug, pushToast]);

  const {
    connected: sseConnected,
    renderProgress,
    setOptimisticRenderProgress,
    clearSlotRenderProgress,
    approvalAlert,
    setApprovalAlert,
    modelDownloads,
    planProgress,
    chapterJob,
    setChapterJob,
    showrunnerStream,
    beginShowrunnerTurn,
    completeShowrunnerTurn,
    resetShowrunnerStream,
    liveEvents,
    clearLiveEvents,
  } = useProjectStream(project?.slug ?? null, {
    onProjectRefresh: () => void refreshActiveProject(),
    onEnginesRefresh: () => void refreshEnginesAndHealth(),
    onCompositeBust: bumpCacheBust,
    onToast: pushToast,
    onShowrunnerPlan: (plan) => setLastPlanPreview(plan),
    onPageCriticCompleted: (pageNumber, report) => {
      if (!report) return;
      setProject((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          pages: prev.pages.map((p) =>
            p.page_number === pageNumber ? { ...p, critic_report: report } : p
          ),
        };
      });
    },
  });

  const activePage = useMemo(() => {
    if (!project) return null;
    return (
      project.pages.find((p) => p.page_number === activePageNumber) ?? project.pages[0] ?? null
    );
  }, [project, activePageNumber]);

  const activeTemplateMeta = useMemo(() => {
    if (!activePage) return null;
    return templates[activePage.template_id] ?? null;
  }, [activePage, templates]);

  const activeSlot: Slot | null = useMemo(() => {
    if (!activePage) return null;
    return activePage.slots[activeSlotId] ?? Object.values(activePage.slots)[0] ?? null;
  }, [activePage, activeSlotId]);

  const activeSlotRole = useMemo(() => {
    if (!activeTemplateMeta || !activeSlot) return "";
    return (
      activeTemplateMeta.slots.find((s) => s.slot_id === activeSlot.slot_id)?.role ?? ""
    );
  }, [activeTemplateMeta, activeSlot]);

  // Keep activeSlotId valid when switching pages/templates
  useEffect(() => {
    if (!activePage) return;
    if (!activePage.slots[activeSlotId]) {
      const firstId = Object.keys(activePage.slots)[0] ?? "s1";
      setActiveSlotId(firstId);
    }
  }, [activePage, activeSlotId]);

  const handleApiError = useCallback(
    (err: unknown, fallbackMsg: string) => {
      if (err instanceof ApiError && err.isUnimplementedRoute) {
        pushToast("warning", `Endpoint pending backend module (${err.status}): ${fallbackMsg}`);
        return;
      }
      pushToast("error", err instanceof Error ? err.message : fallbackMsg);
    },
    [pushToast]
  );

  // Sync browser URL bar & document.title from active project / page / open slot
  useEffect(() => {
    if (bootLoading || !project || !activePage) return;
    const resolvedSlotId = activeSlot?.slot_id ?? activeSlotId;
    if (typeof document !== "undefined") {
      document.title = buildStudioTitle({
        projectTitle: project.title,
        pageNumber: activePage.page_number,
        slotId: resolvedSlotId,
        slotOpen: slotSheetOpen,
        watch: playerModalOpen,
      });
    }
    if (typeof window === "undefined" || !window.location || !window.history) {
      return;
    }
    const nextUrl = buildStudioUrl({
      slug: project.slug,
      pageNumber: activePage.page_number,
      slotId: slotSheetOpen ? resolvedSlotId : null,
      slotTab: slotSheetTab,
      watch: playerModalOpen,
    });
    const currentUrl = `${window.location.pathname || "/"}${window.location.search || ""}`;
    const routeSnapshot = {
      slug: project.slug,
      pageNumber: activePage.page_number,
      slotId: resolvedSlotId,
      slotOpen: slotSheetOpen,
      slotTab: slotSheetTab,
      watch: playerModalOpen,
    };

    if (isApplyingPopstateRef.current) {
      if (pendingPopstateSlugRef.current && pendingPopstateSlugRef.current !== project.slug) {
        return;
      }
      isApplyingPopstateRef.current = false;
      pendingPopstateSlugRef.current = null;
      lastSyncedRouteRef.current = routeSnapshot;
      if (currentUrl !== nextUrl && typeof window.history.replaceState === "function") {
        window.history.replaceState(null, "", nextUrl);
      }
      return;
    }

    if (currentUrl === nextUrl) {
      lastSyncedRouteRef.current = routeSnapshot;
      return;
    }

    const prev = lastSyncedRouteRef.current;
    const onlyTabChanged =
      prev !== null &&
      prev.slug === project.slug &&
      prev.pageNumber === activePage.page_number &&
      prev.slotOpen === slotSheetOpen &&
      prev.watch === playerModalOpen &&
      (!slotSheetOpen || prev.slotId === resolvedSlotId);
    const shouldReplace = prev === null || onlyTabChanged;

    if (shouldReplace) {
      if (typeof window.history.replaceState === "function") {
        window.history.replaceState(null, "", nextUrl);
      }
    } else if (typeof window.history.pushState === "function") {
      window.history.pushState(null, "", nextUrl);
    }
    lastSyncedRouteRef.current = routeSnapshot;
  }, [
    bootLoading,
    project?.slug,
    project?.title,
    activePage?.page_number,
    activeSlot?.slot_id,
    activeSlotId,
    slotSheetOpen,
    slotSheetTab,
    playerModalOpen,
  ]);

  // Handle browser Back / Forward navigation
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.addEventListener !== "function") {
      return;
    }
    const onPopState = () => {
      const parsed = parseStudioUrl(window.location?.pathname ?? "/", window.location?.search ?? "");
      isApplyingPopstateRef.current = true;
      const curProj = projectRef.current;
      if (
        parsed.slug &&
        parsed.slug !== curProj?.slug &&
        projectsRef.current.some((p) => p.slug === parsed.slug)
      ) {
        pendingPopstateSlugRef.current = parsed.slug;
        setLastPlanPreview(null);
        setPlanNotices({});
        setApprovalAlert(null);
        setFailedBatch(null);
        resetShowrunnerStream();
        setPlayerModalOpen(parsed.watch);
        void loadProjectBySlug(parsed.slug, {
          preferredPage: parsed.pageNumber ?? 1,
          preferredSlotId: parsed.slotId,
          openSlotSheet: Boolean(parsed.slotId),
          preferredSlotTab: parsed.slotTab,
        }).catch((err) => {
          isApplyingPopstateRef.current = false;
          pendingPopstateSlugRef.current = null;
          handleApiError(err, "Failed to open project");
        });
        return;
      }
      pendingPopstateSlugRef.current = curProj?.slug ?? null;
      if (!curProj) {
        isApplyingPopstateRef.current = false;
        pendingPopstateSlugRef.current = null;
        return;
      }
      const targetPageNum =
        parsed.pageNumber !== null && curProj.pages.some((p) => p.page_number === parsed.pageNumber)
          ? parsed.pageNumber
          : curProj.pages[0]?.page_number ?? 1;
      const targetPage =
        curProj.pages.find((p) => p.page_number === targetPageNum) ?? curProj.pages[0] ?? null;
      const nextOpen = Boolean(parsed.slotId && targetPage?.slots[parsed.slotId]);
      const nextSlotId = nextOpen && parsed.slotId ? parsed.slotId : activeSlotId;
      const nextTab: SlotSheetTab = nextOpen ? parsed.slotTab : "inspect";

      const prev = lastSyncedRouteRef.current;
      const stateUnchanged =
        prev !== null &&
        prev.slug === curProj.slug &&
        prev.pageNumber === targetPageNum &&
        prev.slotOpen === nextOpen &&
        prev.watch === parsed.watch &&
        (!nextOpen || (prev.slotId === nextSlotId && prev.slotTab === nextTab));

      setActivePageNumber(targetPageNum);
      setPlayerModalOpen(parsed.watch);
      if (nextOpen && parsed.slotId) {
        setActiveSlotId(parsed.slotId);
        setSlotSheetOpen(true);
        setSlotSheetTab(parsed.slotTab);
      } else {
        setSlotSheetOpen(false);
        setSlotSheetTab("inspect");
      }

      if (stateUnchanged) {
        isApplyingPopstateRef.current = false;
        pendingPopstateSlugRef.current = null;
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [loadProjectBySlug, handleApiError, resetShowrunnerStream, activeSlotId]);

  useEffect(() => {
    const curSlug = project?.slug;
    if (!curSlug) {
      setChapterJob(null);
      return;
    }
    let active = true;
    api
      .fetchChapterStatus(curSlug)
      .then((job) => {
        if (active) setChapterJob(job);
      })
      .catch(() => {
        if (active) setChapterJob(null);
      });
    return () => {
      active = false;
    };
  }, [project?.slug, setChapterJob]);

  const clearPlanNotice = useCallback((planId: string) => {
    setPlanNotices((prev) => {
      if (!(planId in prev)) return prev;
      const next = { ...prev };
      delete next[planId];
      return next;
    });
  }, []);

  const handleSelectProject = async (slug: string) => {
    try {
      await loadProjectBySlug(slug, { preferredPage: 1 });
      setSlotSheetOpen(false);
      setSlotSheetTab("inspect");
      setLastPlanPreview(null);
      setPlanNotices({});
      setApprovalAlert(null);
      setFailedBatch(null);
      resetShowrunnerStream();
    } catch (err) {
      handleApiError(err, "Failed to open project");
    }
  };

  const handleCreateProject = async (input: api.CreateProjectInput) => {
    const created = await api.createProject(input);
    const list = await api.listProjects();
    setProjects(list);
    setProject(created);
    window.localStorage.setItem(ACTIVE_SLUG_KEY, created.slug);
    setActivePageNumber(1);
    setActiveSlotId(Object.keys(created.pages[0]?.slots ?? {})[0] ?? "s1");
    setSlotSheetOpen(false);
    setSlotSheetTab("inspect");
    setLastPlanPreview(null);
    setPlanNotices({});
    setApprovalAlert(null);
    resetShowrunnerStream();
    pushToast("success", `Created project '${created.title}'`);
  };

  const handleLoadSampleProject = async () => {
    setSampleLoading(true);
    try {
      const { project: sample, created } = await api.loadSampleProject();
      const list = await api.listProjects();
      setProjects(list);
      setProject(sample);
      window.localStorage.setItem(ACTIVE_SLUG_KEY, sample.slug);
      const targetPage = sample.pages[1] ?? sample.pages[0];
      setActivePageNumber(targetPage?.page_number ?? 1);
      setActiveSlotId(Object.keys(targetPage?.slots ?? {})[0] ?? "s1");
      setSlotSheetOpen(false);
      setSlotSheetTab("inspect");
      setLastPlanPreview(null);
      setPlanNotices({});
      setApprovalAlert(null);
      bumpCacheBust();
      resetShowrunnerStream();
      pushToast(
        "success",
        created
          ? `Loaded interactive sample '${sample.title}'`
          : `Opened sample project '${sample.title}'`
      );
    } catch (err) {
      handleApiError(err, "Failed to load sample issue");
    } finally {
      setSampleLoading(false);
    }
  };

  const handlePatchProject = async (slug: string, patch: api.PatchProjectInput) => {
    const prevProj = projectRef.current;
    const updated = await api.patchProject(slug, patch);
    setProject(updated);
    const list = await api.listProjects();
    setProjects(list);
    const visualSettingsChanged =
      prevProj &&
      prevProj.slug === updated.slug &&
      (prevProj.dialogue_font !== updated.dialogue_font ||
        prevProj.sfx_font !== updated.sfx_font ||
        prevProj.title_font !== updated.title_font ||
        prevProj.style_preset !== updated.style_preset ||
        prevProj.tone_harmonization !== updated.tone_harmonization ||
        JSON.stringify(prevProj.page_chrome ?? null) !==
          JSON.stringify(updated.page_chrome ?? null));
    const hasRenderedArt = Boolean(
      activePage &&
        Object.values(activePage.slots).some((s) => Array.isArray(s.renders) && s.renders.length > 0)
    );
    if (visualSettingsChanged && activePage && (activePage.composite_path || hasRenderedArt)) {
      setBusyAction("composite");
      try {
        await api.compositePage(updated.slug, activePage.page_number, false);
        bumpCacheBust();
        if (!activePage.composite_path) {
          await loadProjectBySlug(updated.slug);
        }
      } catch {
        // Non-fatal if composite refresh cannot run immediately
      } finally {
        setBusyAction((cur) => (cur === "composite" ? null : cur));
      }
    }
  };

  const handleProjectCloned = useCallback(
    async (cloned: ProjectState) => {
      try {
        const list = await api.listProjects();
        setProjects(list);
      } catch {
        // Non-fatal if list refresh fails
      }
      setProject(cloned);
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.setItem(ACTIVE_SLUG_KEY, cloned.slug);
      }
      setActivePageNumber(cloned.pages[0]?.page_number ?? 1);
      setActiveSlotId(Object.keys(cloned.pages[0]?.slots ?? {})[0] ?? "s1");
      setSlotSheetOpen(false);
      setSlotSheetTab("inspect");
      setChapterJob(null);
      setLastPlanPreview(null);
      setPlanNotices({});
      setApprovalAlert(null);
      setFailedBatch(null);
      bumpCacheBust();
      resetShowrunnerStream();
      pushToast("success", `Started ${cloned.title} (${cloned.issue_badge})`);
    },
    [pushToast, resetShowrunnerStream, setApprovalAlert, setChapterJob]
  );

  const activeImageEngineId = project?.default_image_engine_id ?? null;
  const activeImageEngine = useMemo(
    () => engines.find((e) => e.id === activeImageEngineId) ?? null,
    [engines, activeImageEngineId]
  );
  const activeImageModel = useMemo(() => {
    if (!activeImageEngine) return null;
    if (activeImageEngine.role === "both") {
      const extraImg =
        typeof activeImageEngine.extra?.default_image_model === "string"
          ? activeImageEngine.extra.default_image_model.trim()
          : "";
      if (extraImg && !isNonImageModelName(extraImg)) return extraImg;
      if (
        activeImageEngine.default_model &&
        !isNonImageModelName(activeImageEngine.default_model)
      ) {
        return activeImageEngine.default_model;
      }
      return null;
    }
    const candidate =
      activeImageEngine.default_model || activeImageEngine.last_probe?.active_model || null;
    return candidate && !isNonImageModelName(candidate) ? candidate : null;
  }, [activeImageEngine]);

  const activeEngineModelLabels = useMemo(() => {
    const map: Record<string, string> = {};
    for (const m of activeEngineModels) {
      if (m.file && m.name) {
        map[m.file] = m.name;
      }
    }
    return map;
  }, [activeEngineModels]);

  useEffect(() => {
    if (!activeImageEngineId || activeImageEngineId === "blueprint-local") {
      setActiveEngineModels([]);
      setActiveEngineLoras([]);
      return;
    }
    let cancelled = false;
    api
      .fetchEngineModels(activeImageEngineId, { includeCatalog: false, includeVideo: false })
      .then((res) => {
        if (!cancelled) {
          setActiveEngineModels(res.models ?? []);
          setActiveEngineLoras(res.loras ?? []);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setActiveEngineModels([]);
          setActiveEngineLoras([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeImageEngineId]);

  const handleAddPage = async () => {
    if (!project) return;
    try {
      const { page, project: nextProj } = await api.addOrClonePage(
        project.slug,
        project.pages.length + 1,
        { template_id: activePage?.template_id ?? "escalation_hero_insets" }
      );
      setProject(nextProj);
      setActivePageNumber(page.page_number);
      const list = await api.listProjects();
      setProjects(list);
      pushToast("success", `Added Page ${page.page_number}`);
    } catch (err) {
      handleApiError(err, "Failed to add page");
    }
  };

  const handleClonePage = async (pageNumber: number) => {
    if (!project) return;
    try {
      const { page, project: nextProj } = await api.addOrClonePage(
        project.slug,
        pageNumber + 1,
        { clone_from_page: pageNumber, insert_at: pageNumber + 1 }
      );
      setProject(nextProj);
      setActivePageNumber(page.page_number);
      const list = await api.listProjects();
      setProjects(list);
      pushToast("success", `Cloned Page ${pageNumber}`);
    } catch (err) {
      handleApiError(err, "Failed to clone page");
    }
  };

  const handleDeletePage = async (pageNumber: number) => {
    if (!project || project.pages.length <= 1) return;
    try {
      const nextProj = await api.deletePage(project.slug, pageNumber);
      setProject(nextProj);
      setActivePageNumber(Math.min(pageNumber, nextProj.pages.length));
      const list = await api.listProjects();
      setProjects(list);
      pushToast("info", `Deleted Page ${pageNumber}`);
    } catch (err) {
      handleApiError(err, "Failed to delete page");
    }
  };

  const handleMovePage = async (pageNumber: number, moveTo: number) => {
    if (!project) return;
    try {
      const { page, project: nextProj } = await api.patchPage(project.slug, pageNumber, {
        move_to: moveTo,
      });
      setProject(nextProj);
      setActivePageNumber(page.page_number);
    } catch (err) {
      handleApiError(err, "Failed to reorder page");
    }
  };

  const handleSwitchTemplate = async (pageNumber: number, templateId: KomaTemplateId) => {
    if (!project) return;
    try {
      const { page, project: nextProj } = await api.patchPage(project.slug, pageNumber, {
        template_id: templateId,
      });
      setProject(nextProj);
      setActivePageNumber(page.page_number);
      bumpCacheBust();
      pushToast("info", `Switched P${pageNumber} template to ${templateId}`);
    } catch (err) {
      handleApiError(err, "Failed to switch template");
    }
  };

  const handleSaveSlot = async (
    pageNumber: number,
    slotId: string,
    patch: Partial<Slot>
  ) => {
    if (!project) return;
    try {
      const { project: nextProj } = await api.patchPage(project.slug, pageNumber, {
        slots: { [slotId]: patch },
      });
      setProject(nextProj);
      pushToast("success", `Saved ${slotId.toUpperCase()}`);
    } catch (err) {
      handleApiError(err, "Failed to save slot");
      throw err;
    }
  };

  const handleToggleSlotLock = async (pageNumber: number, slotId: string) => {
    if (!project) return;
    try {
      const { slot } = await api.toggleSlotLock(project.slug, slotId, pageNumber);
      await loadProjectBySlug(project.slug);
      pushToast(
        "info",
        slot.locked ? `Locked ${slot.slot_id.toUpperCase()}` : `Unlocked ${slot.slot_id.toUpperCase()}`
      );
    } catch (err) {
      handleApiError(err, "Failed to toggle panel lock");
    }
  };

  const renderingPages = useMemo(() => {
    const pageSet = new Set<number>();
    for (const p of Object.values(renderProgress)) {
      if (typeof p.page_number === "number" && p.page_number > 0) {
        pageSet.add(p.page_number);
      }
    }
    if (pageBatch?.pageNumber) {
      pageSet.add(pageBatch.pageNumber);
    }
    return Array.from(pageSet);
  }, [renderProgress, pageBatch]);

  const executeSlotRender = async (
    pageNumber: number,
    slotId: string,
    opts: {
      engineId?: string | null;
      seed?: number | null;
      overrideLocked?: boolean;
      runQa?: boolean;
    }
  ): Promise<"ok" | "approval_needed" | "error"> => {
    if (!project) return "error";
    const resolvedEngineId =
      opts.engineId ?? project.default_image_engine_id ?? "blueprint-local";
    const engineMeta = engines.find((e) => e.id === resolvedEngineId) ?? null;
    const targetPage = project.pages.find((p) => p.page_number === pageNumber);
    const targetSlot = targetPage?.slots[slotId];
    const resolvedModel = resolveEngineImageModel(engineMeta, targetSlot?.model);
    const payload: api.RenderSlotInput = {
      page_number: pageNumber,
      engine_id: resolvedEngineId,
      seed: opts.seed ?? null,
      override_locked: opts.overrideLocked ?? false,
      run_qa: opts.runQa ?? false,
      require_prompt:
        resolvedEngineId !== "blueprint-local" && engineMeta?.adapter !== "blueprint",
      ensure_cast_sheets:
        resolvedEngineId !== "blueprint-local" && engineMeta?.adapter !== "blueprint",
    };
    setOptimisticRenderProgress(pageNumber, slotId, {
      status: "starting",
      stage: "Loading model / encoding…",
      engine_id: resolvedEngineId,
      engine_name: engineMeta?.name ?? resolvedEngineId,
      model: resolvedModel,
    });
    try {
      const { status, data } = await api.renderSlot(project.slug, slotId, payload);
      if (isApprovalRequiredResponse(status, data)) {
        const alert = buildApprovalAlertFrom202(
          data,
          payload.engine_id ?? "protected-node"
        );
        setApprovalAlert({
          ...alert,
          retrySlot: {
            pageNumber,
            slotId,
            action: "render",
            payload: payload as unknown as Record<string, unknown>,
          },
        });
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        return "approval_needed";
      }
      const generatedSheets = Array.isArray(data.generated_cast_sheets)
        ? (data.generated_cast_sheets as Array<Record<string, unknown>>)
        : [];
      if (generatedSheets.length > 0) {
        const labels = generatedSheets
          .map((item) => String(item.profile_name ?? item.profile_id ?? "").trim())
          .filter(Boolean);
        if (labels.length > 0) {
          pushToast(
            "info",
            `Generated character sheet before rendering: ${labels.join(", ")}`
          );
        }
      }
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      return "ok";
    } catch (err) {
      handleApiError(err, "Panel render failed");
      if (
        err instanceof api.ApiError &&
        err.status === 409 &&
        /lm studio|battery|lid|memory|guard/i.test(err.message) &&
        !/timed out/i.test(err.message)
      ) {
        setEnginesDrawerOpen(true);
      }
      return "error";
    } finally {
      clearSlotRenderProgress(pageNumber, slotId);
    }
  };

  const handleRenderSlot = async (
    pageNumber: number,
    slotId: string,
    opts: {
      engineId?: string | null;
      seed?: number | null;
      overrideLocked?: boolean;
      runQa?: boolean;
    }
  ) => {
    await executeSlotRender(pageNumber, slotId, opts);
  };

  const handleRunSlotQa = async (
    pageNumber: number,
    slotId: string,
    opts: {
      autoReroll: boolean;
      overrideLocked?: boolean;
      engineId?: string | null;
    }
  ) => {
    if (!project) return;
    const key = `${pageNumber}:${slotId}`;
    const targetPage = project.pages.find((p) => p.page_number === pageNumber);
    const targetSlot = targetPage?.slots[slotId];
    const resolvedEngineId =
      opts.engineId !== undefined
        ? opts.engineId
        : (targetSlot?.engine_id ?? project.default_image_engine_id ?? null);
    const payload: SlotQaRequest = {
      page_number: pageNumber,
      use_vlm: true,
      engine_id: resolvedEngineId,
      auto_reroll: opts.autoReroll,
      override_locked: opts.overrideLocked ?? false,
    };
    setQaBusySlotKey(key);
    try {
      const { status, data } = await api.runSlotQa(project.slug, slotId, payload);
      if (isApprovalRequiredResponse(status, data)) {
        const alert = buildApprovalAlertFrom202(
          data,
          resolvedEngineId ?? "protected-node"
        );
        setApprovalAlert({
          ...alert,
          retryQa: { pageNumber, slotId, payload },
        });
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        void refreshEnginesAndHealth();
        return;
      }
      const qaRes = data as SlotQaResponse;
      setProject(qaRes.project);
      bumpCacheBust();
      const passed = isQaPassed(qaRes.qa_report);
      pushToast(
        passed ? "success" : "warning",
        `QA ${qaRes.qa_report.score}/100 (${passed ? "PASS" : "FAIL"})${
          qaRes.rerolled ? ` · rerolled ×${qaRes.attempts}` : ""
        }`
      );
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        void refreshActiveProject();
      }
      handleApiError(err, "Quality check failed");
      throw err;
    } finally {
      setQaBusySlotKey((prev) => (prev === key ? null : prev));
    }
  };

  const handleAutofixSlot = async (
    pageNumber: number,
    slotId: string,
    opts: { overrideLocked?: boolean; engineId?: string | null }
  ) => {
    if (!project) return;
    const key = `${pageNumber}:${slotId}`;
    const targetPage = project.pages.find((p) => p.page_number === pageNumber);
    const targetSlot = targetPage?.slots[slotId];
    const resolvedEngineId =
      opts.engineId !== undefined
        ? opts.engineId
        : (targetSlot?.engine_id ?? project.default_image_engine_id ?? null);
    setQaBusySlotKey(key);
    try {
      const { status, data } = await api.autofixSlot(project.slug, pageNumber, slotId, {
        engine_id: resolvedEngineId,
        override_locked: opts.overrideLocked ?? false,
      });
      if (isApprovalRequiredResponse(status, data)) {
        const alert = buildApprovalAlertFrom202(
          data,
          resolvedEngineId ?? "protected-node"
        );
        setApprovalAlert(alert);
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        void refreshEnginesAndHealth();
        return;
      }
      const fixRes = data as SlotAutofixResponse;
      setProject(fixRes.project);
      bumpCacheBust();
      pushToast(
        fixRes.kept_candidate ? "success" : "info",
        fixRes.kept_candidate
          ? `Auto-fix improved QA ${fixRes.previous_score} -> ${fixRes.new_score}/100`
          : `Kept original take (${fixRes.previous_score}/100 >= candidate ${fixRes.new_score}/100)`
      );
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        void refreshActiveProject();
      }
      handleApiError(err, "Auto-fix failed");
      throw err;
    } finally {
      setQaBusySlotKey((prev) => (prev === key ? null : prev));
    }
  };

  const handleApprovePlan = async (
    planId: string,
    opts?: ActionPlanApproveRequest
  ): Promise<{ status: number; approvalNeeded?: boolean; error?: string }> => {
    if (!project) return { status: 404, error: "No active project" };
    setBusyPlanId(planId);
    clearPlanNotice(planId);
    try {
      const { status, data } = await api.approvePlan(project.slug, planId, opts);
      if (isApprovalRequiredResponse(status, data)) {
        const alert = buildApprovalAlertFrom202(
          data,
          project.default_image_engine_id ?? "protected-node"
        );
        const approvalMessage =
          alert.reason ||
          "This engine requires your approval — approve it in the banner above, or wait for automatic retry.";
        setApprovalAlert({
          ...alert,
          retryPlan: { planId, payload: opts ?? {} },
        });
        setPlanNotices((prev) => ({
          ...prev,
          [planId]: { kind: "approval", message: approvalMessage },
        }));
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        void refreshEnginesAndHealth();
        void refreshActiveProject();
        return { status: 202, approvalNeeded: true, error: alert.reason };
      }
      const approved = data as ActionPlanApproveResponse;
      setProject(approved.project);
      setLastPlanPreview(approved.plan);
      clearPlanNotice(planId);
      bumpCacheBust();
      pushToast("success", `Changes ${approved.plan.status}`);
      return { status };
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      const message = err instanceof Error ? err.message : "Failed to apply changes";
      setPlanNotices((prev) => ({
        ...prev,
        [planId]: {
          kind: status === 409 ? "conflict" : "error",
          message,
        },
      }));
      if (err instanceof ApiError && err.status === 409) {
        await refreshActiveProject();
      }
      handleApiError(err, "Failed to apply changes");
      throw err;
    } finally {
      setBusyPlanId((prev) => (prev === planId ? null : prev));
    }
  };

  const handleRejectPlan = async (planId: string, reason?: string) => {
    if (!project) return;
    setBusyPlanId(planId);
    clearPlanNotice(planId);
    try {
      const res = await api.rejectPlan(
        project.slug,
        planId,
        reason ? { reason } : {}
      );
      setProject(res.project);
      setLastPlanPreview(res.plan);
      clearPlanNotice(planId);
      pushToast("info", "Changes rejected");
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      const message = err instanceof Error ? err.message : "Failed to reject changes";
      setPlanNotices((prev) => ({
        ...prev,
        [planId]: {
          kind: status === 409 ? "conflict" : "error",
          message,
        },
      }));
      if (err instanceof ApiError && err.status === 409) {
        await refreshActiveProject();
      }
      handleApiError(err, "Failed to reject changes");
      throw err;
    } finally {
      setBusyPlanId((prev) => (prev === planId ? null : prev));
    }
  };

  const handleCancelPlan = async (planId: string) => {
    if (!project) return;
    try {
      const res = await api.cancelPlan(project.slug, planId);
      if (res.cancelled) {
        pushToast("warning", "Cancelling changes...");
      } else {
        pushToast("info", "No active execution to cancel");
      }
    } catch (err) {
      handleApiError(err, "Failed to cancel changes");
    }
  };

  const handleSubmitInpaint = async (
    pageNumber: number,
    slotId: string,
    inpaintInput: {
      mask_b64: string;
      prompt: string;
      negative_prompt: string;
      strength: number;
      engine_id: string | null;
      override_locked: boolean;
    }
  ) => {
    if (!project) return;
    const payload: api.InpaintSlotInput = {
      page_number: pageNumber,
      mask_b64: inpaintInput.mask_b64,
      prompt: inpaintInput.prompt,
      negative_prompt: inpaintInput.negative_prompt,
      strength: inpaintInput.strength,
      engine_id: inpaintInput.engine_id ?? project.default_image_engine_id ?? "blueprint-local",
      override_locked: inpaintInput.override_locked,
    };
    try {
      const { status, data } = await api.inpaintSlot(project.slug, slotId, payload);
      if (isApprovalRequiredResponse(status, data)) {
        const alert = buildApprovalAlertFrom202(
          data,
          payload.engine_id ?? "protected-node"
        );
        setApprovalAlert({
          ...alert,
          retrySlot: {
            pageNumber,
            slotId,
            action: "inpaint",
            payload: payload as unknown as Record<string, unknown>,
          },
        });
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        return;
      }
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      pushToast("success", `Inpaint applied (${slotId.toUpperCase()})`);
    } catch (err) {
      handleApiError(err, "Inpaint failed");
    }
  };

  const handleRecenterCrop = async (
    pageNumber: number,
    slotId: string,
    cropCenter: NormPoint,
    renderId?: string | null
  ) => {
    if (!project) return;
    try {
      await api.recenterSlotCrop(project.slug, slotId, pageNumber, cropCenter, renderId);
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      pushToast("success", `Audit crop recentered [${cropCenter[0]}, ${cropCenter[1]}]`);
    } catch (err) {
      handleApiError(err, "Failed to recenter audit crop");
    }
  };

  const handleSelectSlotTake = async (
    pageNumber: number,
    slotId: string,
    renderId: string
  ) => {
    if (!project) return;
    try {
      const res = await api.setSlotActiveRender(project.slug, slotId, renderId, pageNumber);
      setProject(res.project);
      bumpCacheBust();
      pushToast(
        "success",
        `Switched ${slotId.toUpperCase()} active take${res.recomposited ? " & refreshed page" : ""}`
      );
    } catch (err) {
      handleApiError(err, "Failed to switch render take");
    }
  };

  const handleCommitLettering = async (
    pageNumber: number,
    slotId: string,
    lettering: { balloons: Balloon[]; captions: Caption[]; sfx: SfxItem[] }
  ) => {
    if (!project) return;
    try {
      const { project: nextProj } = await api.patchPage(project.slug, pageNumber, {
        slots: { [slotId]: lettering },
      });
      setProject(nextProj);
      try {
        await api.compositePage(project.slug, pageNumber, false);
        bumpCacheBust();
        await loadProjectBySlug(project.slug);
      } catch (compErr) {
        if (!(compErr instanceof ApiError && compErr.isUnimplementedRoute)) {
          throw compErr;
        }
      }
      pushToast("success", "Lettering coordinates committed");
    } catch (err) {
      handleApiError(err, "Failed to commit lettering");
    }
  };

  const handleCompositePage = async () => {
    if (!project || !activePage) return;
    setBusyAction("composite");
    try {
      await api.compositePage(project.slug, activePage.page_number, false);
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      pushToast("success", `Assembled Page ${activePage.page_number}`);
    } catch (err) {
      handleApiError(err, "Composite page failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunPageCritic = async () => {
    if (!project || !activePage) return;
    setBusyAction("page_critic");
    try {
      const res = await api.runPageCritic(project.slug, activePage.page_number, {
        use_vlm: true,
      });
      setProject((prev) => {
        if (!prev || prev.slug !== project.slug) return prev;
        return {
          ...prev,
          pages: prev.pages.map((p) =>
            p.page_number === res.page_number
              ? { ...p, critic_report: res.critic_report }
              : p
          ),
        };
      });
      const issueCount = res.critic_report.issues?.length ?? 0;
      pushToast(
        res.critic_report.passed ? "success" : "warning",
        res.critic_report.passed
          ? `Page ${res.page_number} Critic PASS (${res.critic_report.score}/100)`
          : `Page ${res.page_number} Critic flagged ${issueCount} issue(s) (${res.critic_report.score}/100)`
      );
    } catch (err) {
      handleApiError(err, "Page critic failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleAutoPolishPage = async (overridePageNum?: number) => {
    if (!project || (!activePage && overridePageNum == null)) return;
    const targetSlug = project.slug;
    const targetPageNum = overridePageNum ?? activePage!.page_number;
    const fallbackEngineId = project.default_image_engine_id ?? "protected-node";
    setBusyAction("auto_polish");
    autoPolishPollActiveRef.current = true;
    const finishPolish = async (res: PageAutoPolishResponse | Record<string, unknown>) => {
      const typed = res as {
        page_number?: number;
        before_score?: number;
        after_score?: number;
        fixes_applied?: Array<{ action?: string }>;
      };
      if (activeSlugRef.current === targetSlug) {
        bumpCacheBust();
        await loadProjectBySlug(targetSlug);
      }
      const fixes = Array.isArray(typed.fixes_applied) ? typed.fixes_applied : [];
      const totalChanges = fixes.length;
      const ocrCount = fixes.filter(
        (f) =>
          f &&
          (f.action === "heal_baked_text_inpaint" || f.action === "heal_baked_text_reroll")
      ).length;
      const suffix = ocrCount > 0 ? ` (${ocrCount} OCR healed)` : "";
      pushToast(
        totalChanges > 0 ? "success" : "info",
        totalChanges > 0
          ? `Auto-Polished Page ${typed.page_number ?? targetPageNum}: ${totalChanges} fix(es)${suffix} (${typed.before_score ?? "?"} → ${typed.after_score ?? "?"}/100)`
          : `Page ${typed.page_number ?? targetPageNum} already clean (${typed.after_score ?? "?"}/100)`
      );
    };
    try {
      const initial = await api.autoPolishPage(targetSlug, targetPageNum, {
        use_vlm: false,
        heal_ocr_baked_text: true,
        save_snapshot: true,
        async_mode: true,
      });
      if (!autoPolishPollActiveRef.current) return;
      if (initial.job_id && initial.status === "running") {
        const jid = initial.job_id;
        setAutoPolishJob({
          jobId: jid,
          slug: targetSlug,
          pageNumber: targetPageNum,
          progressPct: 10,
          detail: `Polishing Page ${targetPageNum}...`,
        });
        while (autoPolishPollActiveRef.current && activeSlugRef.current === targetSlug) {
          const st = await api.fetchJobStatus<Record<string, unknown>>(jid);
          if (!autoPolishPollActiveRef.current || activeSlugRef.current !== targetSlug) break;
          setAutoPolishJob({
            jobId: jid,
            slug: targetSlug,
            pageNumber: targetPageNum,
            progressPct: typeof st.progress_pct === "number" ? st.progress_pct : null,
            detail: st.detail || st.stage || `Polishing Page ${targetPageNum}...`,
          });
          if (st.status === "completed") {
            if (st.result) {
              await finishPolish(st.result);
            } else {
              if (activeSlugRef.current === targetSlug) {
                bumpCacheBust();
                await loadProjectBySlug(targetSlug);
              }
              pushToast("success", `Auto-Polished Page ${targetPageNum}.`);
            }
            break;
          }
          if (st.status === "cancelled") {
            pushToast("info", `Auto-Polish cancelled on Page ${targetPageNum}.`);
            break;
          }
          if (st.status === "approval_needed" || st.approval_needed) {
            const alert = buildApprovalAlertFrom202(
              st as unknown as Record<string, unknown>,
              fallbackEngineId
            );
            setApprovalAlert(alert);
            pushToast(
              "warning",
              st.error || `Approval needed for ${alert.engine_id} to heal OCR baked text.`
            );
            break;
          }
          if (st.status === "failed" || st.status !== "running") {
            throw new Error(st.error || "Auto-polish page failed");
          }
          await new Promise((r) => window.setTimeout(r, 400));
        }
      } else {
        await finishPolish(initial);
      }
    } catch (err) {
      if (autoPolishPollActiveRef.current) {
        handleApiError(err, "Auto-polish page failed");
      }
    } finally {
      autoPolishPollActiveRef.current = false;
      setAutoPolishJob(null);
      setBusyAction(null);
    }
  };

  const handleRenderAllSlotsOnPage = async (
    engineOverride?: string,
    opts?: { slotIds?: string[]; onlyUnrendered?: boolean }
  ) => {
    if (!project || !activePage) return;
    const targetPageNum = activePage.page_number;
    const targetEngine =
      engineOverride ?? project.default_image_engine_id ?? "blueprint-local";
    const engineMeta = engines.find((e) => e.id === targetEngine) ?? null;
    const engineName = engineMeta?.name ?? targetEngine;
    const defaultModel = resolveEngineImageModel(engineMeta, null);

    const isBlueprint =
      engineMeta?.adapter === "blueprint" || targetEngine === "blueprint-local";
    const hiddenInsetSet = new Set(
      activeTemplateMeta?.is_cover && activePage.cover_meta?.hide_inset
        ? activeTemplateMeta.inset_slots ?? []
        : []
    );
    const unlockedSlots = Object.values(activePage.slots).filter(
      (s) => !hiddenInsetSet.has(s.slot_id) && !s.locked && s.approval_state !== "approved"
    );
    const hasPrompt = (s: Slot) => s.chunks.some((c) => Boolean(c && c.trim()));
    const baseCandidates = opts?.slotIds
      ? unlockedSlots.filter((s) => opts.slotIds?.includes(s.slot_id))
      : opts?.onlyUnrendered
      ? unlockedSlots.filter((s) => !s.active_render_id && s.renders.length === 0)
      : unlockedSlots;
    const emptySlots = isBlueprint ? [] : baseCandidates.filter((s) => !hasPrompt(s));
    const queuedSlots = isBlueprint ? baseCandidates : baseCandidates.filter(hasPrompt);
    if (queuedSlots.length === 0) {
      pushToast(
        emptySlots.length > 0 ? "warning" : "info",
        emptySlots.length > 0
          ? `No prompt-ready slots on Page ${targetPageNum} (skipped empty: ${emptySlots
              .map((s) => s.slot_id.toUpperCase())
              .join(", ")})`
          : opts?.onlyUnrendered
          ? `All prompt-ready slots on Page ${targetPageNum} are already rendered.`
          : `All slots on Page ${targetPageNum} are locked.`
      );
      return;
    }
    if (emptySlots.length > 0) {
      pushToast(
        "info",
        `Skipping empty-prompt slot(s): ${emptySlots
          .map((s) => s.slot_id.toUpperCase())
          .join(", ")}`
      );
    }

    stopBatchRef.current = false;
    setFailedBatch((prev) => (prev?.pageNumber === targetPageNum ? null : prev));
    setBusyAction(engineOverride === "blueprint-local" ? "blueprint" : "render_page");

    if (!isBlueprint) {
      const missingMembers = getMissingCastMembersForSlots(queuedSlots, project.cast);
      if (missingMembers.length > 0) {
        pushToast(
          "info",
          `Generating ${missingMembers.length} missing character sheet(s) before Page ${targetPageNum}: ${missingMembers
            .map((m) => m.name)
            .join(", ")}…`
        );
        for (const member of missingMembers) {
          if (stopBatchRef.current) {
            pushToast("info", "Stopped batch during character sheet generation");
            setBusyAction(null);
            return;
          }
          const ok = await generateCastSheetWithStatus(member.id);
          if (!ok) {
            setBusyAction(null);
            return;
          }
        }
      }
    }

    for (const slot of queuedSlots) {
      setOptimisticRenderProgress(targetPageNum, slot.slot_id, {
        status: "queued",
        stage: "Queued",
        engine_id: targetEngine,
        engine_name: engineName,
        model: resolveEngineImageModel(engineMeta, slot.model) || defaultModel,
      });
    }
    setPageBatch({
      pageNumber: targetPageNum,
      slotOrder: queuedSlots.map((s) => s.slot_id),
      completedSlots: [],
      failedSlots: [],
      activeSlotId: queuedSlots[0].slot_id,
      engineName,
      model: defaultModel,
      startedAt: Date.now(),
      stopping: false,
    });

    let haltedReason: "stopped" | "approval" | "error" | null = null;
    try {
      for (let idx = 0; idx < queuedSlots.length; idx += 1) {
        const slot = queuedSlots[idx];
        if (stopBatchRef.current) {
          haltedReason = "stopped";
          break;
        }
        const slotModel = slot.model || defaultModel;
        setPageBatch((prev) =>
          prev
            ? { ...prev, activeSlotId: slot.slot_id, model: slotModel }
            : prev
        );
        const outcome = await executeSlotRender(targetPageNum, slot.slot_id, {
          engineId: targetEngine,
          overrideLocked: false,
        });
        if (outcome === "ok") {
          setPageBatch((prev) =>
            prev
              ? {
                  ...prev,
                  completedSlots: [...prev.completedSlots, slot.slot_id],
                }
              : prev
          );
        } else if (outcome === "approval_needed") {
          haltedReason = "approval";
          break;
        } else {
          const remainingIds = queuedSlots.slice(idx).map((s) => s.slot_id);
          setPageBatch((prev) =>
            prev
              ? {
                  ...prev,
                  failedSlots: [...prev.failedSlots, slot.slot_id],
                }
              : prev
          );
          setFailedBatch({
            pageNumber: targetPageNum,
            slotIds: remainingIds,
            engineId: targetEngine,
            engineName,
          });
          haltedReason = "error";
          break;
        }
      }

      if (haltedReason !== "approval" && haltedReason !== "error") {
        setPageBatch((prev) => (prev ? { ...prev, activeSlotId: null } : prev));
        setBusyAction("composite");
        try {
          await api.compositePage(project.slug, targetPageNum, false);
        } catch (compErr) {
          if (!(compErr instanceof ApiError && compErr.isUnimplementedRoute)) {
            throw compErr;
          }
        }
        bumpCacheBust();
        await loadProjectBySlug(project.slug);
        if (haltedReason === "stopped") {
          pushToast("info", `Stopped Page ${targetPageNum} batch`);
        } else {
          setFailedBatch((prev) => (prev?.pageNumber === targetPageNum ? null : prev));
          pushToast("success", `Rendered Page ${targetPageNum}`);
        }
      }
    } catch (err) {
      handleApiError(err, "Page render failed");
    } finally {
      for (const slot of queuedSlots) {
        clearSlotRenderProgress(targetPageNum, slot.slot_id);
      }
      setPageBatch(null);
      setBusyAction(null);
    }
  };

  const handleAuditAllSlotsOnPage = async () => {
    if (!project || !activePage) return;
    const targetPageNum = activePage.page_number;
    const auditSlots = Object.values(activePage.slots).filter((s) => {
      const ren =
        s.renders.find((r) => r.render_id === s.active_render_id) ??
        s.renders[s.renders.length - 1] ??
        null;
      return Boolean(ren);
    });
    if (auditSlots.length === 0) {
      pushToast("info", `No rendered panels on Page ${targetPageNum} to audit.`);
      return;
    }
    stopBatchRef.current = false;
    setBusyAction("audit_page");
    let auditedCount = 0;
    let passedCount = 0;
    let failedCount = 0;
    try {
      for (const slot of auditSlots) {
        if (stopBatchRef.current) break;
        try {
          const payload: SlotQaRequest = {
            page_number: targetPageNum,
            use_vlm: true,
            engine_id: slot.engine_id ?? project.default_image_engine_id ?? null,
            auto_reroll: false,
          };
          const { status, data } = await api.runSlotQa(project.slug, slot.slot_id, payload);
          if (isApprovalRequiredResponse(status, data)) {
            const alert = buildApprovalAlertFrom202(
              data,
              payload.engine_id ?? "protected-node"
            );
            setApprovalAlert({
              ...alert,
              retryQa: { pageNumber: targetPageNum, slotId: slot.slot_id, payload },
            });
            pushToast("warning", `Approval needed for ${alert.engine_id}`);
            void refreshEnginesAndHealth();
            break;
          }
          const qaRep = (data as SlotQaResponse).qa_report;
          auditedCount += 1;
          if (qaRep && isQaPassed(qaRep)) {
            passedCount += 1;
          } else {
            failedCount += 1;
          }
          bumpCacheBust();
          await loadProjectBySlug(project.slug);
        } catch (err) {
          handleApiError(err, `QA audit failed on ${slot.slot_id.toUpperCase()}`);
          failedCount += 1;
        }
      }
      pushToast(
        failedCount > 0 ? "warning" : "success",
        `Audited ${auditedCount}/${auditSlots.length} panel(s) on Page ${targetPageNum} (${passedCount} passed, ${failedCount} flagged)`
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportPdf = async () => {
    if (!project) return;
    setBusyAction("pdf");
    try {
      await api.exportProjectPdf(project.slug);
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      pushToast("success", "Print-ready PDF exported");
    } catch (err) {
      handleApiError(err, "PDF export failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportContinuity = async () => {
    if (!project) return;
    setBusyAction("continuity");
    try {
      await api.exportContinuitySheet(project.slug);
      bumpCacheBust();
      await loadProjectBySlug(project.slug);
      pushToast("success", "Continuity progression sheet exported");
    } catch (err) {
      handleApiError(err, "Continuity sheet export failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportCbz = async () => {
    if (!project) return;
    setBusyAction("cbz");
    try {
      const res = await api.exportCbz(project.slug);
      setProject(res.project);
      bumpCacheBust();
      pushToast("success", `CBZ archive exported (${res.page_count} pages + ComicInfo.xml)`);
    } catch (err) {
      handleApiError(err, "CBZ export failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportWebtoon = async () => {
    if (!project) return;
    setBusyAction("webtoon");
    try {
      const res = await api.exportWebtoon(project.slug, {
        width: 800,
        slice_height: 1280,
        mode: "panels",
      });
      setProject(res.project);
      bumpCacheBust();
      pushToast("success", `Webtoon strip exported (${res.slice_count} slices · ${res.width}px)`);
    } catch (err) {
      handleApiError(err, "Webtoon export failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleApproveEngine = async (
    engineId: string,
    scope: Exclude<ApprovalScope, "none">,
    durationMinutes: number,
    opts?: { extend?: boolean }
  ) => {
    try {
      const matchingAlert =
        approvalAlert && approvalAlert.engine_id === engineId ? approvalAlert : null;
      const shouldExtend = opts?.extend ?? scope === "window";
      const res = await api.grantEngineApproval(engineId, {
        scope,
        duration_minutes: durationMinutes,
        extend: shouldExtend,
        panel_id: matchingAlert?.panel_id ?? null,
        job_id: matchingAlert?.job_id ?? null,
      });
      await refreshEnginesAndHealth();
      const remSec = res.approval?.seconds_remaining;
      const remLabel =
        typeof remSec === "number" && remSec > 0
          ? (() => {
              const totalMins = Math.ceil(remSec / 60);
              const hrs = Math.floor(totalMins / 60);
              const mins = totalMins % 60;
              return hrs > 0 ? `${hrs}h${mins > 0 ? ` ${mins}m` : ""}` : `${totalMins}m`;
            })()
          : `${durationMinutes}m`;
      pushToast("success", `Approved ${engineId} (${scope} · ${remLabel})`);

      if (matchingAlert) {
        const retrySlot = matchingAlert.retrySlot;
        const retryPlan = matchingAlert.retryPlan;
        const retryQa = matchingAlert.retryQa;
        const retryCastSheet = matchingAlert.retryCastSheet;
        setApprovalAlert(null);
        try {
          if (retrySlot && project) {
            if (retrySlot.action === "render") {
              await handleRenderSlot(retrySlot.pageNumber, retrySlot.slotId, {
                engineId: String(retrySlot.payload.engine_id ?? engineId),
                seed: retrySlot.payload.seed as number | null | undefined,
                overrideLocked: Boolean(retrySlot.payload.override_locked),
                runQa: Boolean(retrySlot.payload.run_qa),
              });
            } else {
              await handleSubmitInpaint(retrySlot.pageNumber, retrySlot.slotId, {
                mask_b64: String(retrySlot.payload.mask_b64 ?? ""),
                prompt: String(retrySlot.payload.prompt ?? ""),
                negative_prompt: String(retrySlot.payload.negative_prompt ?? ""),
                strength: Number(retrySlot.payload.strength ?? 0.42),
                engine_id: engineId,
                override_locked: Boolean(retrySlot.payload.override_locked),
              });
            }
          } else if (retryPlan && project) {
            await handleApprovePlan(retryPlan.planId, retryPlan.payload);
          } else if (retryQa && project) {
            await handleRunSlotQa(retryQa.pageNumber, retryQa.slotId, {
              autoReroll: Boolean(retryQa.payload.auto_reroll),
              overrideLocked: Boolean(retryQa.payload.override_locked),
              engineId: retryQa.payload.engine_id,
            });
          } else if (retryCastSheet && project) {
            await handleGenerateCastSheet(retryCastSheet.profileId, {
              stateId: retryCastSheet.stateId ?? undefined,
              engineId: retryCastSheet.engineId,
              model: retryCastSheet.model,
              sheetLayout: retryCastSheet.sheetLayout ?? undefined,
              posePreset: retryCastSheet.posePreset ?? undefined,
              usePoseControlnet: retryCastSheet.usePoseControlnet ?? undefined,
              artStyle: retryCastSheet.artStyle ?? undefined,
              sheetNotes: retryCastSheet.sheetNotes ?? undefined,
              customPrompt: retryCastSheet.customPrompt ?? undefined,
              customNegative: retryCastSheet.customNegative ?? undefined,
              seed: retryCastSheet.seed ?? undefined,
              referenceImagePath: retryCastSheet.referenceImagePath ?? undefined,
            });
          }
        } catch {
          // handleApprovePlan and handleRunSlotQa already report errors via handleApiError before rethrowing
        }
      }
    } catch (err) {
      handleApiError(err, "Failed to grant approval");
    }
  };

  const handlePinCastSheet = async (profileId: string, imagePath: string) => {
    if (!project) return;
    try {
      const { status, data } = await api.pinOrGenerateCastSheet(project.slug, profileId, {
        image_path: imagePath,
      });
      if (!isApprovalRequiredResponse(status, data)) {
        setProject(data.project);
        bumpCacheBust();
        pushToast("success", `Pinned panel as reference for ${profileId}`);
      }
    } catch (err) {
      handleApiError(err, "Failed to pin cast reference");
    }
  };

  const handleRemoveCastSheet = async (
    profileId: string,
    imagePath: string,
    stateId?: string | null
  ) => {
    if (!project) return;
    try {
      const res = await api.removeCastSheet(project.slug, profileId, imagePath, stateId);
      setProject(res.project);
      bumpCacheBust();
      pushToast("info", `Removed reference from ${profileId}`);
    } catch (err) {
      handleApiError(err, "Failed to remove character reference");
    }
  };

  const generateCastSheetWithStatus = async (
    profileId: string,
    opts?: {
      stateId?: string | null;
      state_id?: string | null;
      engineId?: string | null;
      model?: string | null;
      useQwenCharsheet?: boolean;
      sheetLayout?: api.CastSheetPayload["sheet_layout"];
      posePreset?: "a_pose" | "relaxed_standing" | "dynamic";
      usePoseControlnet?: boolean | null;
      artStyle?: string | null;
      sheetNotes?: string | null;
      customPrompt?: string | null;
      customNegative?: string | null;
      seed?: number | null;
      referenceImagePath?: string | null;
    }
  ): Promise<boolean> => {
    if (!project) return false;
    const resolvedStateIdRaw = opts?.stateId ?? opts?.state_id ?? null;
    const resolvedStateId =
      typeof resolvedStateIdRaw === "string" && resolvedStateIdRaw.trim().length > 0
        ? resolvedStateIdRaw.trim()
        : null;
    const requestedEngineId =
      opts?.engineId && opts.engineId.trim().length > 0 ? opts.engineId.trim() : null;
    const requestedModel =
      opts?.model && opts.model.trim().length > 0 ? opts.model.trim() : null;
    const payload: api.CastSheetPayload = { generate: true };
    if (resolvedStateId) {
      payload.state_id = resolvedStateId;
    }
    if (requestedEngineId) {
      payload.engine_id = requestedEngineId;
    }
    if (requestedModel) {
      payload.model = requestedModel;
    }
    if (opts?.useQwenCharsheet) {
      payload.use_qwen_charsheet = true;
    }
    if (opts?.sheetLayout) {
      payload.sheet_layout = opts.sheetLayout;
    }
    if (opts?.posePreset) {
      payload.pose_preset = opts.posePreset;
    }
    if (opts?.usePoseControlnet !== undefined && opts.usePoseControlnet !== null) {
      payload.use_pose_controlnet = opts.usePoseControlnet;
    }
    if (opts?.artStyle !== undefined && opts.artStyle !== null) {
      payload.art_style = opts.artStyle;
    }
    if (opts?.sheetNotes !== undefined && opts.sheetNotes !== null) {
      payload.sheet_notes = opts.sheetNotes;
    }
    if (opts?.customPrompt && opts.customPrompt.trim().length > 0) {
      payload.custom_prompt = opts.customPrompt.trim();
    }
    if (opts?.customNegative && opts.customNegative.trim().length > 0) {
      payload.custom_negative = opts.customNegative.trim();
    }
    if (opts?.seed !== undefined && opts.seed !== null) {
      payload.seed = opts.seed;
    }
    if (opts?.referenceImagePath && opts.referenceImagePath.trim().length > 0) {
      payload.reference_image_path = opts.referenceImagePath.trim();
    }
    try {
      const { status, data } = await api.pinOrGenerateCastSheet(project.slug, profileId, payload);
      if (isApprovalRequiredResponse(status, data)) {
        const fallbackEngineId =
          requestedEngineId ?? project.default_image_engine_id ?? "protected-node";
        const alert = buildApprovalAlertFrom202(data, fallbackEngineId);
        setApprovalAlert({
          ...alert,
          retryCastSheet: {
            profileId,
            stateId: resolvedStateId,
            engineId: requestedEngineId,
            model:
              requestedModel ??
              (opts?.useQwenCharsheet ? "qwen_image_2.1_q8p.ckpt" : null),
            sheetLayout: (opts?.sheetLayout as "auto" | "portrait" | "square" | "turnaround" | undefined) ?? null,
            posePreset: opts?.posePreset ?? null,
            usePoseControlnet: opts?.usePoseControlnet ?? null,
            artStyle: opts?.artStyle ?? null,
            sheetNotes: opts?.sheetNotes ?? null,
            customPrompt: opts?.customPrompt ?? null,
            customNegative: opts?.customNegative ?? null,
            seed: opts?.seed ?? null,
            referenceImagePath: opts?.referenceImagePath ?? null,
          },
        });
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        void refreshEnginesAndHealth();
        return false;
      }
      setProject(data.project);
      bumpCacheBust();
      const modelLabel = data.model ? ` (${data.model.split("/").pop()})` : "";
      pushToast(
        "success",
        resolvedStateId
          ? `Generated look sheet (${resolvedStateId}) for ${profileId}${modelLabel}`
          : `Generated character sheet for ${profileId}${modelLabel}`
      );
      return true;
    } catch (err) {
      handleApiError(err, "Failed to generate character sheet");
      if (err instanceof ApiError && (err.status === 409 || err.status >= 500)) {
        void refreshEnginesAndHealth();
      }
      return false;
    }
  };

  const handleGenerateCastSheet = async (
    profileId: string,
    opts?: {
      stateId?: string | null;
      state_id?: string | null;
      engineId?: string | null;
      model?: string | null;
      useQwenCharsheet?: boolean;
      sheetLayout?: "auto" | "portrait" | "square" | "turnaround";
      posePreset?: "a_pose" | "relaxed_standing" | "dynamic";
      usePoseControlnet?: boolean | null;
      artStyle?: string | null;
      sheetNotes?: string | null;
      customPrompt?: string | null;
      customNegative?: string | null;
      seed?: number | null;
      referenceImagePath?: string | null;
    }
  ): Promise<void> => {
    await generateCastSheetWithStatus(profileId, opts);
  };

  const handleBuildCastTurnaround = async (
    profileId: string,
    opts?: {
      heroImagePath?: string | null;
      engineId?: string | null;
      model?: string | null;
      posePreset?: "a_pose" | "relaxed_standing" | "dynamic";
      seed?: number | null;
      allowInsufficientOverride?: boolean;
    }
  ): Promise<void> => {
    if (!project) return;
    try {
      const { status, data } = await api.buildCastTurnaroundSheet(project.slug, profileId, {
        hero_image_path: opts?.heroImagePath ?? null,
        engine_id: opts?.engineId ?? null,
        model: opts?.model ?? null,
        pose_preset: opts?.posePreset ?? null,
        seed: opts?.seed ?? null,
        allow_insufficient_override: Boolean(opts?.allowInsufficientOverride),
      });
      if (isApprovalRequiredResponse(status, data)) {
        const fallbackEngineId =
          opts?.engineId ?? project.default_image_engine_id ?? "protected-node";
        const alert = buildApprovalAlertFrom202(data, fallbackEngineId);
        setApprovalAlert(alert);
        pushToast("warning", `Approval needed for ${alert.engine_id}`);
        void refreshEnginesAndHealth();
        return;
      }
      setProject(data.project);
      bumpCacheBust();
      const modelLabel = data.model ? ` (${data.model.split("/").pop()})` : "";
      pushToast("success", `Built 3-view turnaround sheet for ${profileId}${modelLabel}`);
    } catch (err) {
      handleApiError(err, "Failed to build 3-view turnaround sheet");
      if (err instanceof ApiError && (err.status === 409 || err.status >= 500)) {
        void refreshEnginesAndHealth();
      }
    }
  };

  const handleSaveCast = async (nextCast: Record<string, CastMember>) => {
    if (!project) return;
    try {
      await handlePatchProject(project.slug, { cast: nextCast });
      pushToast("success", "Saved characters & looks");
    } catch (err) {
      handleApiError(err, "Failed to save cast");
      throw err;
    }
  };

  const handleGenerateMissingCastSheets = async (opts?: {
    engineId?: string | null;
    model?: string | null;
    useQwenCharsheet?: boolean;
    sheetLayout?: "auto" | "portrait" | "square" | "turnaround";
    artStyle?: string | null;
    sheetNotes?: string | null;
    customPrompt?: string | null;
    customNegative?: string | null;
    seed?: number | null;
    referenceImagePath?: string | null;
  }) => {
    if (!project) return;
    const missingIds = Object.entries(project.cast)
      .filter(([, member]) => (member.sheet_paths ?? []).length === 0)
      .map(([profileId]) => profileId);
    if (missingIds.length === 0) {
      pushToast("info", "All cast members already have reference sheets");
      return;
    }
    let completed = 0;
    for (const profileId of missingIds) {
      const ok = await generateCastSheetWithStatus(profileId, opts);
      if (!ok) break;
      completed += 1;
    }
    if (completed > 0) {
      pushToast("success", `Generated ${completed}/${missingIds.length} missing character sheets`);
    }
  };

  const handleRevokeApproval = async (engineId: string) => {
    try {
      await api.revokeEngineApproval(engineId);
      await refreshEnginesAndHealth();
      pushToast("info", `Revoked approval for ${engineId}`);
    } catch (err) {
      handleApiError(err, "Failed to revoke approval");
    }
  };

  const pdfUrl =
    project?.pdf_path ? projectFileUrl(project.slug, project.pdf_path, cacheBust) : "";
  const cbzUrl =
    project?.cbz_path ? projectFileUrl(project.slug, project.cbz_path, cacheBust) : "";
  const webtoonZipUrl = project?.webtoon_zip_path
    ? projectFileUrl(project.slug, project.webtoon_zip_path, cacheBust)
    : "";
  const continuityUrl = project?.continuity_sheet_path
    ? projectFileUrl(project.slug, project.continuity_sheet_path, cacheBust)
    : "";
  const needsOnboardingBanner =
    !bootLoading &&
    !onboardingDismissed &&
    engines.length > 0 &&
    engines.every((e) => !e.enabled || e.adapter === "blueprint");

  const externalBusyEngines = useMemo(
    () =>
      engines
        .filter((e) => {
          const ar = e.active_render;
          if (!ar) return false;
          if (busyAction && project && ar.project_slug === project.slug) {
            return false;
          }
          return true;
        })
        .map((e) => ({
          engineId: e.id,
          engineName: e.name,
          activeRender: e.active_render!,
        })),
    [engines, busyAction, project]
  );

  const busyEngineCount = useMemo(
    () => engines.filter((e) => Boolean(e.active_render)).length,
    [engines]
  );

  const missingSlotCount = useMemo(() => {
    if (!activePage) return 0;
    const allSlots = Object.values(activePage.slots);
    const hasAnyRendered = allSlots.some(
      (s) => Boolean(s.active_render_id) || s.renders.length > 0
    );
    if (!hasAnyRendered) return 0;
    return allSlots.filter(
      (s) =>
        !s.locked &&
        s.approval_state !== "approved" &&
        !s.active_render_id &&
        s.renders.length === 0 &&
        s.chunks.some((c) => Boolean(c && c.trim()))
    ).length;
  }, [activePage]);

  const activeSlotHasRender = Boolean(
    activeSlot && (activeSlot.active_render_id || activeSlot.renders.length > 0)
  );

  const showCanvasPane = isDesktop || studioView === "canvas";
  const showDirectorRail =
    (isDesktop && (studioView === "director" || !slotSheetOpen)) ||
    (!isDesktop && studioView === "director");

  const sharedDirectorChatProps:
    | Omit<
        DirectorChatPaneProps,
        "activePageNumber" | "activeSlotId" | "embeddedInSlot" | "activeSlotHasRender"
      >
    | undefined =
    project && activePage
      ? {
          project,
          engines,
          lastPlanPreview,
          showrunnerStream,
          busyPlanId,
          planNotices,
          planProgress,
          onChangeAutonomy: async (level: AutonomyLevel) => {
            const updated = await api.patchProject(project.slug, {
              autonomy_level: level,
            });
            setProject(updated);
          },
          onChangeWriterEngine: async (engineId) => {
            const updated = await api.patchProject(project.slug, {
              default_writer_engine_id: engineId,
            });
            setProject(updated);
          },
          onChangeWritingPacing: async (pacing: WritingPacingMode) => {
            const updated = await api.patchProject(project.slug, {
              writing_pacing: pacing,
            });
            setProject(updated);
          },
          attachActiveSlotImage,
          onToggleAttachActiveSlotImage: (attach: boolean) => {
            setAttachActiveSlotImage(attach);
          },
          onSendChat: async (text) => {
            const turnId =
              typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
                ? `sr_${crypto.randomUUID()}`
                : `sr_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
            const controller = new AbortController();
            activeTurnRef.current = { slug: project.slug, turnId, controller };
            setLastPlanPreview(null);
            beginShowrunnerTurn(turnId);
            const currentProj = projectRef.current ?? project;
            try {
              const res = await api.runShowrunnerTurn(
                project.slug,
                {
                  prompt: text,
                  engine_id: currentProj.default_writer_engine_id,
                  thread_id: currentProj.active_thread_id ?? undefined,
                  active_page_number: activePage.page_number,
                  active_slot_id: activeSlot?.slot_id ?? null,
                  attach_active_slot_image: attachActiveSlotImageRef.current,
                  autonomy_level: currentProj.autonomy_level,
                  writing_pacing: currentProj.writing_pacing ?? "co_write",
                  turn_id: turnId,
                },
                controller.signal
              );
              setProject(res.project);
              setLastPlanPreview(res.plan);
              if (res.auto_applied) {
                bumpCacheBust();
              }
              completeShowrunnerTurn(true, turnId);
            } catch (err) {
              const aborted =
                (err instanceof DOMException && err.name === "AbortError") ||
                (typeof err === "object" &&
                  err !== null &&
                  "name" in err &&
                  (err as { name?: string }).name === "AbortError");
              completeShowrunnerTurn(false, turnId);
              if (aborted) {
                return;
              }
              handleApiError(err, "AI assistant request failed");
              throw err;
            } finally {
              if (activeTurnRef.current?.turnId === turnId) {
                activeTurnRef.current = null;
              }
            }
          },
          onStopChat: async () => {
            const active = activeTurnRef.current;
            const targetTurnId = active?.turnId;
            if (active) {
              active.controller.abort();
            }
            completeShowrunnerTurn(false, targetTurnId);
            pushToast("info", "Stopped AI assistant");
            try {
              await api.cancelShowrunnerTurn(project.slug, targetTurnId);
            } catch {
              // Ignore cancel network errors when aborting locally
            }
            try {
              const latest = await api.getProject(project.slug);
              setProject(latest);
            } catch {
              // Ignore refresh errors immediately after cancel
            }
          },
          onApprovePlan: handleApprovePlan,
          onRejectPlan: handleRejectPlan,
          onCancelPlan: handleCancelPlan,
          onCreateThread: async (title) => {
            const { project: nextProj } = await api.createChatThread(project.slug, {
              title: title || "New Thread",
              switch: true,
            });
            setProject(nextProj);
            setLastPlanPreview(null);
            resetShowrunnerStream();
          },
          onSwitchThread: async (threadId) => {
            const { project: nextProj } = await api.updateChatThread(project.slug, threadId, {
              activate: true,
            });
            setProject(nextProj);
            setLastPlanPreview(null);
            resetShowrunnerStream();
          },
          onRenameThread: async (threadId, title) => {
            const { project: nextProj } = await api.updateChatThread(project.slug, threadId, {
              title,
            });
            setProject(nextProj);
          },
          onDeleteThread: async (threadId) => {
            const nextProj = await api.deleteChatThread(project.slug, threadId, true);
            setProject(nextProj);
            setLastPlanPreview(null);
            resetShowrunnerStream();
            pushToast("info", "Deleted chat thread");
          },
          onClearChat: async (expirePendingPlans, turnId) => {
            const res = await api.clearChat(project.slug, {
              thread_id: project.active_thread_id ?? undefined,
              turn_id: turnId,
              expire_pending_plans: expirePendingPlans,
            });
            setProject(res.project);
            setLastPlanPreview(null);
            resetShowrunnerStream();
            pushToast("info", turnId ? "Rewound chat thread" : "Cleared chat thread");
          },
          onDistillThread: async (threadId) => {
            const res = await api.distillChatThread(project.slug, threadId, {
              append: true,
            });
            setProject(res.project);
            pushToast("success", "Saved summary to Story Notes");
          },
          onSaveDirectorNotes: async (notes) => {
            const nextProj = await api.patchProject(project.slug, {
              director_notes: notes,
            });
            setProject(nextProj);
            pushToast("success", "Saved Story Notes");
          },
          onOpenWorldbook: () => setWorldbookModalOpen(true),
          onSaveAuthorsNote: async (authorsNote) => {
            const nextProj = await api.patchProject(project.slug, {
              authors_note: authorsNote,
            });
            setProject(nextProj);
            pushToast("success", "Saved Author's Note");
          },
          onToggleSuggestStoryOptions: async (enabled) => {
            const nextProj = await api.patchProject(project.slug, {
              suggest_story_options: enabled,
            });
            setProject(nextProj);
            pushToast(
              "info",
              enabled ? "Co-Write story options enabled" : "Co-Write story options hidden"
            );
          },
          onSwipeTurn: async (threadId, turnId) => {
            const res = await api.swipeChatTurn(project.slug, threadId, turnId, {
              active_page_number: activePage?.page_number ?? 1,
              active_slot_id: activeSlot?.slot_id ?? null,
              attach_active_slot_image: attachActiveSlotImageRef.current,
            });
            setProject(res.project);
            if (res.plan) setLastPlanPreview(res.plan);
            const count = res.turn.swipes?.length ?? 1;
            pushToast("info", `Generated take ${(res.turn.active_swipe_index ?? 0) + 1}/${count}`);
          },
          onSelectTurnSwipe: async (threadId, turnId, swipeIndex) => {
            const res = await api.selectChatTurnSwipe(
              project.slug,
              threadId,
              turnId,
              swipeIndex
            );
            setProject(res.project);
            if (res.plan) setLastPlanPreview(res.plan);
          },
        }
      : undefined;

  return (
    <div className="h-[100dvh] w-full bg-[#0B0C0F] text-[#E6E8EC] flex flex-col overflow-hidden">
      <TopBar
        project={project}
        studioView={studioView}
        onChangeView={(v) => {
          setStudioView(v);
          if (v === "director" && isDesktop) {
            setSlotSheetOpen(false);
          }
        }}
        dotStatus={dotStatus}
        busyEngineCount={busyEngineCount}
        liveEventCount={liveEvents.length}
        onOpenProjects={() => setProjectsModalOpen(true)}
        onOpenEngines={() => setEnginesDrawerOpen(true)}
        onOpenActivity={() => setActivityDrawerOpen(true)}
        onOpenMcp={() => setMcpModalOpen(true)}
        onOpenReader={() => {
          setPlayerInitialViewMode("spread");
          setPlayerModalOpen(true);
        }}
        onOpenPlayer={() => {
          setPlayerInitialViewMode("cinema");
          setPlayerModalOpen(true);
        }}
        onOpenStoryboard={() => setStoryboardModalOpen(true)}
      />

      {/* Protected Node Inline Approval Banner */}
      {approvalAlert && (() => {
        const alertEngine = engines.find((e) => e.id === approvalAlert.engine_id);
        const alertMaxLeaseMinutes = Math.max(
          60,
          Math.min(1440, Math.round(alertEngine?.guard_policy?.max_lease_minutes ?? 1440))
        );
        const alertMaxLeaseHours = Math.max(1, Math.floor(alertMaxLeaseMinutes / 60));
        return (
          <div
            data-testid="approval-alert-banner"
            className={
              castModalOpen || chapterModalOpen || projectsModalOpen || enginesDrawerOpen || mcpModalOpen
                ? "fixed top-3 left-1/2 -translate-x-1/2 w-[min(96vw,780px)] z-[60] rounded-xl px-3 py-2 bg-[#181B22] border border-[#E5484D]/60 shadow-2xl flex items-center justify-between gap-2 text-xs flex-wrap"
                : "px-3 py-2 bg-[#E5484D]/15 border-b border-[#E5484D]/50 flex items-center justify-between gap-2 text-xs shrink-0 z-30 flex-wrap"
            }
          >
            <div className="flex items-center gap-2 min-w-0">
              <ShieldAlert className="w-4 h-4 text-[#E5484D] shrink-0" />
              <span className="truncate">
                <strong>{approvalAlert.engine_id}</strong>: {approvalAlert.reason}
              </span>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => void handleApproveEngine(approvalAlert.engine_id, "panel", 30)}
                className="min-h-[40px] px-2.5 rounded-lg bg-[#E5484D] text-white font-semibold cursor-pointer"
              >
                Approve Panel (30m)
              </button>
              <button
                type="button"
                data-testid="approval-banner-extend-60m"
                onClick={() =>
                  void handleApproveEngine(approvalAlert.engine_id, "window", 60, { extend: true })
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
              >
                +60m Window
              </button>
              <button
                type="button"
                data-testid="approval-banner-24h"
                onClick={() =>
                  void handleApproveEngine(approvalAlert.engine_id, "window", alertMaxLeaseMinutes, {
                    extend: false,
                  })
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-emerald-200 font-semibold cursor-pointer"
              >
                {alertMaxLeaseHours}h Lease
              </button>
              <button
                type="button"
                onClick={() => setApprovalAlert(null)}
                aria-label="Dismiss approval alert"
                className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>
        );
      })()}

      {/* First-Run Hardware Onboarding Banner (non-blocking & dismissible) */}
      {needsOnboardingBanner && (
        <div
          data-testid="onboarding-first-run-banner"
          className="px-3 py-1.5 bg-[#00CEC9]/12 border-b border-[#00CEC9]/35 flex items-center justify-between gap-2 text-xs shrink-0 z-20 flex-wrap"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
            <span className="text-[#E6E8EC] truncate">
              First run detected — connect Mac Silicon, ComfyUI, or BYO-Cloud keys in 2 minutes.
            </span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="banner-open-wizard-btn"
              onClick={() => setOnboardingOpen(true)}
              className="min-h-[32px] px-2.5 rounded-lg bg-[#00CEC9] text-[#0B0C0F] text-[11px] font-semibold cursor-pointer"
            >
              Launch Setup Wizard
            </button>
            <button
              type="button"
              aria-label="Dismiss setup banner"
              onClick={() => setOnboardingDismissed(true)}
              className="min-h-[32px] min-w-[32px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Body */}
      {bootLoading ? (
        <div className="flex-1 flex items-center justify-center text-xs text-[#8C93A3]">
          Loading Studio...
        </div>
      ) : !project || !activePage || !activeTemplateMeta ? (
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center space-y-4">
          <div className="w-12 h-12 rounded-2xl bg-[#12141A] border border-white/[0.08] flex items-center justify-center">
            <span className="w-3.5 h-3.5 rounded-full bg-[#E5484D] shadow-[0_0_12px_rgba(229,72,77,0.7)]" />
          </div>
          <div className="space-y-1 max-w-sm">
            <h1 className="text-base font-semibold text-[#E6E8EC]">PANELPRESS</h1>
            <p className="text-xs text-[#8C93A3]">
              Create a new comic project to start storyboarding, lettering, and rendering B5 pages.
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap justify-center">
            <button
              type="button"
              data-testid="empty-new-project-btn"
              onClick={() => setProjectsModalOpen(true)}
              className="min-h-[44px] px-5 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] text-white text-sm font-semibold flex items-center gap-2 cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              <span>New Project</span>
            </button>
            <button
              type="button"
              data-testid="empty-load-sample-btn"
              disabled={sampleLoading}
              onClick={() => void handleLoadSampleProject()}
              className="min-h-[44px] px-4 rounded-xl bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.14] text-[#E6E8EC] text-sm font-semibold flex items-center gap-2 cursor-pointer disabled:opacity-50"
            >
              <span>{sampleLoading ? "Loading Sample..." : "Load Sample Issue"}</span>
            </button>
            <button
              type="button"
              data-testid="empty-open-wizard-btn"
              onClick={() => setOnboardingOpen(true)}
              className="min-h-[44px] px-4 rounded-xl bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/45 text-[#00CEC9] text-sm font-semibold flex items-center gap-2 cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              <span>Setup Hardware</span>
            </button>
            <button
              type="button"
              data-testid="empty-open-mcp-btn"
              onClick={() => setMcpModalOpen(true)}
              className="min-h-[44px] px-4 rounded-xl bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.14] text-[#E6E8EC] text-sm font-semibold flex items-center gap-2 cursor-pointer"
            >
              <Plug className="w-4 h-4 text-[#00CEC9]" />
              <span>Connect External AI</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex overflow-hidden relative">
          {/* Left / Center: Page Canvas Workspace */}
          {showCanvasPane && (
            <main className="flex-1 min-w-0 min-h-0 flex flex-col relative overflow-hidden">
              <PageStrip
                slug={project.slug}
                pages={project.pages}
                activePageNumber={activePage.page_number}
                renderingPages={renderingPages}
                templates={templates}
                cacheBust={cacheBust}
                onSelectPage={(n) => {
                  setActivePageNumber(n);
                  setCanvasMode("view");
                }}
                onAddPage={handleAddPage}
                onClonePage={handleClonePage}
                onDeletePage={handleDeletePage}
                onMovePage={handleMovePage}
                onSwitchTemplate={handleSwitchTemplate}
                onToggleDynamicGutter={async (pageNumber, enabled) => {
                  if (!project) return;
                  try {
                    const { project: nextProj } = await api.patchPage(project.slug, pageNumber, {
                      dynamic_gutter_crossing: enabled,
                    });
                    setProject(nextProj);
                    pushToast(
                      "success",
                      `Dynamic Gutter Crossing ${enabled ? "enabled" : "disabled"} on Page ${pageNumber}`
                    );
                  } catch (err) {
                    handleApiError(err, "Failed to update Dynamic Gutter Crossing");
                    throw err;
                  }
                }}
                onChangeMusicTheme={async (pageNumber, musicTheme) => {
                  if (!project) return;
                  try {
                    const { project: nextProj } = await api.patchPage(project.slug, pageNumber, {
                      music_theme: musicTheme ?? "auto",
                    });
                    setProject(nextProj);
                    pushToast(
                      "success",
                      musicTheme
                        ? `Page ${pageNumber} score set to ${musicTheme.replace(/_/g, " ")}`
                        : `Page ${pageNumber} score set to Auto (Dynamic Arc)`
                    );
                  } catch (err) {
                    handleApiError(err, "Failed to update Page Musical Score Motif");
                    throw err;
                  }
                }}
              />

              <CanvasToolbar
                isCover={activeTemplateMeta.is_cover}
                busyAction={busyAction}
                missingSlotCount={missingSlotCount}
                showBadges={showCanvasBadges}
                showRawArt={showRawArt}
                pdfPath={project.pdf_path}
                cbzPath={project.cbz_path ?? null}
                webtoonZipPath={project.webtoon_zip_path ?? null}
                continuityPath={project.continuity_sheet_path}
                pdfUrl={pdfUrl}
                cbzUrl={cbzUrl}
                webtoonZipUrl={webtoonZipUrl}
                continuityUrl={continuityUrl}
                castCount={Object.keys(project.cast).length}
                missingCastSheetCount={countMissingCastSheets(project.cast)}
                imageEngines={engines.filter(
                  (e) => e.enabled && (e.role === "image" || e.role === "both")
                )}
                activeImageEngineId={project.default_image_engine_id}
                activeImageModel={activeImageModel}
                imageEngineModels={activeEngineModels}
                onOpenCastBible={() => setCastModalOpen(true)}
                onPlayComic={() => setPlayerModalOpen(true)}
                onOpenChapterStudio={() => setChapterModalOpen(true)}
                chapterJob={chapterJob}
                onChangeImageEngine={(engineId) => {
                  void handlePatchProject(project.slug, {
                    default_image_engine_id: engineId,
                  })
                    .then(() => {
                      pushToast(
                        "info",
                        engineId
                          ? `Default image engine set to ${engineId}`
                          : "Default image engine reset to Auto"
                      );
                    })
                    .catch((err) => handleApiError(err, "Failed to update default image engine"));
                }}
                onChangeImageModel={(modelFile) => {
                  const targetEngineId = project.default_image_engine_id;
                  if (!targetEngineId || targetEngineId === "blueprint-local") return;
                  const targetEngine = engines.find((e) => e.id === targetEngineId);
                  const patchBody =
                    targetEngine?.role === "both"
                      ? {
                          extra: {
                            ...(targetEngine.extra ?? {}),
                            default_image_model: modelFile || null,
                          },
                        }
                      : { default_model: modelFile || null };
                  void api
                    .patchEngine(targetEngineId, patchBody)
                    .then(async () => {
                      await refreshEnginesAndHealth();
                      pushToast(
                        "success",
                        modelFile
                          ? `Active model set to ${modelFile.split("/").pop()}`
                          : "Active model reset to engine auto"
                      );
                    })
                    .catch((err) => handleApiError(err, "Failed to switch render model"));
                }}
                onComposite={() => void handleCompositePage()}
                onBlueprintPage={() => void handleRenderAllSlotsOnPage("blueprint-local")}
                onRenderPage={() => void handleRenderAllSlotsOnPage()}
                onRenderMissing={() =>
                  void handleRenderAllSlotsOnPage(undefined, { onlyUnrendered: true })
                }
                onOpenQuickDrawer={() => setQuickDrawerOpen((v) => !v)}
                onAuditPage={() => void handleAuditAllSlotsOnPage()}
                onExportPdf={() => void handleExportPdf()}
                onExportCbz={() => void handleExportCbz()}
                onExportWebtoon={() => void handleExportWebtoon()}
                onExportContinuity={() => void handleExportContinuity()}
                onOpenCoverMeta={() => setCoverModalOpen(true)}
                onToggleBadges={() => setShowCanvasBadges((v) => !v)}
                onToggleRawArt={() => setShowRawArt((v) => !v)}
                pageChrome={project.page_chrome}
                onUpdatePageChrome={(patch) => {
                  const latest = projectRef.current ?? project;
                  void handlePatchProject(latest.slug, {
                    page_chrome: {
                      ...latest.page_chrome,
                      ...patch,
                    },
                  })
                    .then(() => {
                      pushToast("success", "Updated live print finish & panel frame");
                    })
                    .catch((err) => handleApiError(err, "Failed to update print finish/frame"));
                }}
              />

              {(activePage.composite_path || activePage.critic_report) && (
                <div
                  data-testid="page-critic-bar"
                  className="px-3 py-1 border-b border-white/[0.06] bg-[#0F1117] flex items-center justify-between gap-2 text-[11px] shrink-0"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    {activePage.critic_report ? (
                      <span
                        data-testid="page-critic-badge"
                        title={
                          activePage.critic_report.issues?.length
                            ? activePage.critic_report.issues.map((i) => i.message).join(" · ")
                            : activePage.critic_report.notes || "Post-composite page critic passed"
                        }
                        className={`px-2 py-0.5 rounded border font-mono text-[10px] ${
                          activePage.critic_report.passed
                            ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-200"
                            : "bg-amber-500/15 border-amber-400/50 text-amber-200"
                        }`}
                      >
                        Page Critic: {activePage.critic_report.passed ? "PASS" : "ISSUES"} ·{" "}
                        {activePage.critic_report.score}/100 (
                        {activePage.critic_report.issues?.length ?? 0} issue
                        {(activePage.critic_report.issues?.length ?? 0) === 1 ? "" : "s"})
                      </span>
                    ) : (
                      <span
                        data-testid="page-critic-badge"
                        className="px-2 py-0.5 rounded border border-white/[0.08] bg-white/[0.03] font-mono text-[10px] text-[#8C93A3]"
                      >
                        Page Critic: Not run
                      </span>
                    )}
                    {activePage.critic_report &&
                      !activePage.critic_report.passed &&
                      activePage.critic_report.issues?.[0]?.message && (
                        <span className="text-[10px] text-amber-200/85 truncate">
                          {activePage.critic_report.issues[0].message}
                        </span>
                      )}
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      data-testid="auto-polish-page-btn"
                      disabled={Boolean(busyAction) || !activePage.composite_path}
                      onClick={() => void handleAutoPolishPage()}
                      title="Snapshot and auto-repair lettering/SFX/bounds issues flagged by Page Critic"
                      className="px-2 py-0.5 rounded bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/45 text-[10px] font-medium text-emerald-200 cursor-pointer disabled:opacity-45 shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-400"
                    >
                      {busyAction === "auto_polish" ? "Polishing..." : "Auto-Polish"}
                    </button>
                    <button
                      type="button"
                      data-testid="run-page-critic-btn"
                      disabled={Boolean(busyAction) || !activePage.composite_path}
                      onClick={() => void handleRunPageCritic()}
                      className="px-2 py-0.5 rounded bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[10px] font-medium text-[#E6E8EC] cursor-pointer disabled:opacity-45 shrink-0"
                    >
                      {busyAction === "page_critic" ? "Critiquing..." : "Run Page Critic"}
                    </button>
                  </div>
                </div>
              )}

              {autoPolishJob && (
                <div
                  data-testid="auto-polish-progress-bar"
                  role="status"
                  aria-live="polite"
                  className="mx-3 mb-1.5 px-3 py-2 rounded-lg bg-emerald-500/10 border border-emerald-400/35 flex items-center gap-3"
                >
                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex items-center justify-between gap-2 text-[11px] text-emerald-100">
                      <span className="truncate font-medium">{autoPolishJob.detail}</span>
                      {autoPolishJob.progressPct !== null && (
                        <span className="font-mono text-[10px] shrink-0">
                          {Math.round(autoPolishJob.progressPct)}%
                        </span>
                      )}
                    </div>
                    <progress
                      className="studio-progress w-full h-1.5"
                      aria-label={`Auto-Polish progress for Page ${autoPolishJob.pageNumber}`}
                      max={100}
                      value={
                        autoPolishJob.progressPct !== null && autoPolishJob.progressPct > 0
                          ? autoPolishJob.progressPct
                          : undefined
                      }
                    />
                  </div>
                  <button
                    type="button"
                    data-testid="cancel-auto-polish-btn"
                    onClick={() => {
                      void api.cancelBackgroundJob(autoPolishJob.jobId).catch((err) => {
                        handleApiError(err, "Failed to cancel Auto-Polish");
                      });
                    }}
                    className="px-2.5 py-1 rounded bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/50 text-[10px] font-medium text-[#E6E8EC] cursor-pointer shrink-0"
                  >
                    Cancel
                  </button>
                </div>
              )}

              <RenderStatusBanner
                activePageNumber={activePage.page_number}
                renderProgress={renderProgress}
                batchState={pageBatch}
                busyAction={busyAction}
                externalBusyEngines={externalBusyEngines}
                failedBatch={failedBatch}
                modelLabels={activeEngineModelLabels}
                onStopBatch={() => {
                  stopBatchRef.current = true;
                  setPageBatch((prev) => (prev ? { ...prev, stopping: true } : prev));
                }}
                onJumpToPage={(n) => {
                  setActivePageNumber(n);
                  setCanvasMode("view");
                }}
                onRetryFailed={() => {
                  if (!failedBatch) return;
                  void handleRenderAllSlotsOnPage(failedBatch.engineId, {
                    slotIds: failedBatch.slotIds,
                  });
                }}
                onDismissFailed={() => setFailedBatch(null)}
              />

              <B5Canvas
                slug={project.slug}
                page={activePage}
                templateMeta={activeTemplateMeta}
                mode={canvasMode}
                activeSlotId={activeSlot?.slot_id ?? "s1"}
                renderProgress={renderProgress}
                engines={engines}
                defaultImageEngineId={project.default_image_engine_id}
                cacheBust={cacheBust}
                showViewBadges={showCanvasBadges}
                showRawArt={showRawArt}
                dialogueFontFamily={cssFontFamilyFor(
                  project.dialogue_font ?? "comic_neue",
                  bundledFonts
                )}
                sfxFontFamily={cssFontFamilyFor(
                  project.sfx_font ?? "luckiest_guy",
                  bundledFonts
                )}
                onSelectSlot={(slotId, opts) => {
                  setActiveSlotId(slotId);
                  if (opts?.openSheet) {
                    setSlotSheetOpen(true);
                  }
                }}
                onSwipePage={(delta) => {
                  const next = activePage.page_number + delta;
                  if (next >= 1 && next <= project.pages.length) {
                    setActivePageNumber(next);
                  }
                }}
                onToggleSlotLock={handleToggleSlotLock}
                onCommitLettering={handleCommitLettering}
                onExitLetterMode={() => setCanvasMode("view")}
                onSubmitInpaint={handleSubmitInpaint}
                onQuickRerollSlot={(pageNum, slotId) => {
                  const targetSlot = activePage.slots[slotId];
                  if (targetSlot?.locked || targetSlot?.approval_state === "approved") {
                    setActiveSlotId(slotId);
                    setQuickDrawerOpen(true);
                    return;
                  }
                  const freshSeed = Math.floor(Math.random() * 2147483640) + 1;
                  void handleRenderSlot(pageNum, slotId, { seed: freshSeed });
                }}
                onOpenQuickDrawer={(slotId) => {
                  setActiveSlotId(slotId);
                  setQuickDrawerOpen(true);
                }}
                onSwitchCanvasMode={(nextMode, slotId) => {
                  if (slotId) setActiveSlotId(slotId);
                  if (nextMode !== "view") setSlotSheetOpen(false);
                  setCanvasMode(nextMode);
                }}
              />

              {/* Floating 44px Bottom Mode Pill */}
              <div className="pointer-events-none absolute inset-x-0 bottom-2 pb-[env(safe-area-inset-bottom)] flex justify-center z-20">
                <div className="pointer-events-auto">
                  <ModePill
                    mode={canvasMode}
                    onChangeMode={(next) => {
                      if (next !== "view") {
                        setSlotSheetOpen(false);
                      }
                      setCanvasMode(next);
                    }}
                  />
                </div>
              </div>
            </main>
          )}

          {/* Right Rail (Desktop: SlotSheet or DirectorChat; Mobile: DirectorChat when selected) */}
          {isDesktop && slotSheetOpen && (
            <SlotSheet
              slug={project.slug}
              pageNumber={activePage.page_number}
              slot={activeSlot}
              slotRole={activeSlotRole}
              engines={engines}
              defaultImageEngineId={project.default_image_engine_id}
              installedModels={activeEngineModels}
              installedLoras={activeEngineLoras}
              progress={
                activeSlot
                  ? getSlotRenderProgress(renderProgress, activePage.page_number, activeSlot.slot_id)
                  : undefined
              }
              cacheBust={cacheBust}
              isDesktop={true}
              qaBusy={
                qaBusySlotKey ===
                `${activePage.page_number}:${activeSlot?.slot_id ?? ""}`
              }
              project={project}
              directorChatProps={sharedDirectorChatProps}
              activeTab={slotSheetTab}
              onChangeTab={setSlotSheetTab}
              onPinCastSheet={handlePinCastSheet}
              onRemoveCastSheet={handleRemoveCastSheet}
              onGenerateCastSheet={handleGenerateCastSheet}
              onClose={() => {
                setSlotSheetOpen(false);
                setSlotSheetTab("inspect");
              }}
              onSaveSlot={handleSaveSlot}
              onToggleLock={handleToggleSlotLock}
              onRenderSlot={handleRenderSlot}
              onRecenterCrop={handleRecenterCrop}
              onSelectTake={handleSelectSlotTake}
              onRunSlotQa={handleRunSlotQa}
              onAutofixSlot={handleAutofixSlot}
              onProjectUpdated={(nextProj) => {
                setProject(nextProj);
                setCacheBust(Date.now());
              }}
            />
          )}

          {showDirectorRail && sharedDirectorChatProps && (
            <aside
              className={
                isDesktop
                  ? "w-[390px] xl:w-[420px] shrink-0 h-full border-l border-white/[0.08] overflow-hidden"
                  : "flex-1 min-w-0 min-h-0 overflow-hidden"
              }
            >
              <DirectorChatPane
                {...sharedDirectorChatProps}
                activePageNumber={activePage.page_number}
                activeSlotId={activeSlot?.slot_id ?? null}
                activeSlotHasRender={activeSlotHasRender}
              />
            </aside>
          )}

          {/* Mobile Swipe-Up Slot Sheet */}
          {!isDesktop && studioView === "canvas" && slotSheetOpen && (
            <SlotSheet
              slug={project.slug}
              pageNumber={activePage.page_number}
              slot={activeSlot}
              slotRole={activeSlotRole}
              engines={engines}
              defaultImageEngineId={project.default_image_engine_id}
              installedModels={activeEngineModels}
              installedLoras={activeEngineLoras}
              progress={
                activeSlot
                  ? getSlotRenderProgress(renderProgress, activePage.page_number, activeSlot.slot_id)
                  : undefined
              }
              cacheBust={cacheBust}
              isDesktop={false}
              qaBusy={
                qaBusySlotKey ===
                `${activePage.page_number}:${activeSlot?.slot_id ?? ""}`
              }
              project={project}
              directorChatProps={sharedDirectorChatProps}
              activeTab={slotSheetTab}
              onChangeTab={setSlotSheetTab}
              onPinCastSheet={handlePinCastSheet}
              onRemoveCastSheet={handleRemoveCastSheet}
              onGenerateCastSheet={handleGenerateCastSheet}
              onClose={() => {
                setSlotSheetOpen(false);
                setSlotSheetTab("inspect");
              }}
              onSaveSlot={handleSaveSlot}
              onToggleLock={handleToggleSlotLock}
              onRenderSlot={handleRenderSlot}
              onRecenterCrop={handleRecenterCrop}
              onSelectTake={handleSelectSlotTake}
              onRunSlotQa={handleRunSlotQa}
              onAutofixSlot={handleAutofixSlot}
              onProjectUpdated={(nextProj) => {
                setProject(nextProj);
                setCacheBust(Date.now());
              }}
            />
          )}
        </div>
      )}

      {/* Modals & Drawers */}
      <Suspense fallback={null}>
      {castModalOpen && project && (
        <CastBibleModal
          open={castModalOpen}
          onClose={() => setCastModalOpen(false)}
          project={project}
          engines={engines}
          installedLoras={activeEngineLoras}
          cacheBust={cacheBust}
          onSaveCast={handleSaveCast}
          onGenerateCastSheet={async (profileId, opts) => {
            await handleGenerateCastSheet(profileId, opts);
          }}
          onBuildTurnaroundSheet={handleBuildCastTurnaround}
          onGenerateMissingSheets={handleGenerateMissingCastSheets}
          onRemoveCastSheet={handleRemoveCastSheet}
          onProjectUpdated={setProject}
        />
      )}
        {playerModalOpen && project && (
          <ComicPlayerModal
            open={playerModalOpen}
            onClose={() => setPlayerModalOpen(false)}
            project={project}
            projects={projects}
            engines={engines}
            cacheBust={cacheBust}
            initialPageNumber={activePageNumber}
            initialViewMode={playerInitialViewMode}
            pdfUrl={pdfUrl}
            onProjectUpdated={setProject}
          />
        )}
        {storyboardModalOpen && project && (
          <StoryboardWizardModal
            open={storyboardModalOpen}
            onClose={() => setStoryboardModalOpen(false)}
            project={project}
            templates={templates}
            onProjectUpdated={(updated) => {
              setProject(updated);
              setActivePageNumber(updated.pages[0]?.page_number ?? 1);
              bumpCacheBust();
              pushToast("success", `Scaffolded storyboard (${updated.pages.length} page${updated.pages.length === 1 ? "" : "s"})`);
            }}
          />
        )}
        {chapterModalOpen && project && (
          <ChapterStudioModal
            open={chapterModalOpen}
            onClose={() => setChapterModalOpen(false)}
            project={project}
            engines={engines}
            chapterJob={chapterJob}
            cacheBust={cacheBust}
            onChapterJobChange={setChapterJob}
            onProjectUpdated={setProject}
            onOpenEngineApproval={() => {
              setChapterModalOpen(false);
              setEnginesDrawerOpen(true);
            }}
            onToast={pushToast}
            {...({
              onProjectCloned: (cloned: ProjectState) => void handleProjectCloned(cloned),
            } as Record<string, unknown>)}
          />
        )}
        {projectsModalOpen && (
          <ProjectModal
            open={projectsModalOpen}
            onClose={() => setProjectsModalOpen(false)}
            projects={projects}
            activeProject={project}
            templates={templates}
            engines={engines}
            fonts={bundledFonts}
            onSelectProject={(slug) => void handleSelectProject(slug)}
            onCreateProject={handleCreateProject}
            onPatchProject={handlePatchProject}
            onProjectCloned={(cloned) => void handleProjectCloned(cloned)}
          />
        )}
        {activityDrawerOpen && (
          <TelemetryDrawer
            open={activityDrawerOpen}
            onClose={() => setActivityDrawerOpen(false)}
            activeProject={project}
            sseConnected={sseConnected}
            liveEvents={liveEvents}
            onClearLiveEvents={clearLiveEvents}
            onJumpToPage={(pageNumber, slotId) => {
              setStudioView("canvas");
              setActivePageNumber(pageNumber);
              if (slotId) {
                setActiveSlotId(slotId);
                setSlotSheetOpen(true);
              }
              setActivityDrawerOpen(false);
            }}
            onIssueAction={(hint) => {
              setActivityDrawerOpen(false);
              if (hint === "cast_bible" || hint === "location_bible") {
                setCastModalOpen(true);
              } else if (hint === "watch_mode") {
                setPlayerModalOpen(true);
              }
            }}
            onAutoPolishPage={(pageNumber) => {
              setStudioView("canvas");
              setActivePageNumber(pageNumber);
              setActivityDrawerOpen(false);
              void handleAutoPolishPage(pageNumber);
            }}
            onProjectUpdated={(updated) => {
              setProject(updated);
              bumpCacheBust();
            }}
            onToast={pushToast}
            onToggleProjectTelemetry={async (slug, enabled) => {
              await handlePatchProject(slug, { telemetry_enabled: enabled });
              pushToast("info", `Activity logs ${enabled ? "enabled" : "disabled"} for ${slug}`);
            }}
          />
        )}
        {enginesDrawerOpen && (
          <EnginesDrawer
            open={enginesDrawerOpen}
            onClose={() => setEnginesDrawerOpen(false)}
            engines={engines}
            modelDownloads={modelDownloads}
            onProbeEngine={async (id) => {
              await api.probeEngine(id);
              await refreshEnginesAndHealth();
            }}
            onResetWedged={async (id) => {
              const probe = await api.resetEngineWedged(id);
              await refreshEnginesAndHealth();
              pushToast(
                probe.status === "online" ? "success" : "info",
                `${id} wedged state cleared (${probe.status})`
              );
            }}
            onToggleEnabled={async (id, enabled) => {
              await api.patchEngine(id, { enabled });
              await refreshEnginesAndHealth();
            }}
            onDeleteEngine={async (id) => {
              await api.deleteEngine(id);
              await refreshEnginesAndHealth();
              pushToast("info", `Deleted engine ${id}`);
            }}
            onCreateEngine={async (input) => {
              const created = await api.createEngine(input);
              try {
                await api.probeEngine(created.id);
              } catch {
                // Probe failure shouldn't block creation feedback
              }
              await refreshEnginesAndHealth();
              pushToast("success", `Added engine '${created.name}'`);
            }}
            onApproveEngine={handleApproveEngine}
            onRevokeApproval={handleRevokeApproval}
            onLoadModel={async (engineId, model) => {
              const res = await api.loadEngineModel(engineId, {
                model,
                persist_default: true,
                prewarm: true,
              });
              if (isApprovalRequiredResponse(res.status, res.data)) {
                setApprovalAlert(buildApprovalAlertFrom202(res.data, engineId));
                pushToast("warning", `Approval required to load ${model}`);
                return;
              }
              await refreshEnginesAndHealth();
              pushToast("success", `Loaded model ${model}`);
            }}
            onUnloadModel={async (engineId, model) => {
              const res = await api.unloadEngineModel(engineId, {
                clear_default: false,
                ...(model ? { model } : {}),
              });
              await refreshEnginesAndHealth();
              const summary =
                typeof res.note === "string" && res.note.trim()
                  ? res.note.trim()
                  : typeof res.unload_mode === "string"
                  ? `Unloaded ${model || engineId} (${res.unload_mode})`
                  : `Unloaded active model on ${engineId}`;
              pushToast("info", summary);
            }}
            onOpenOnboardingWizard={() => {
              setEnginesDrawerOpen(false);
              setOnboardingOpen(true);
            }}
            onOpenMcpConnect={() => {
              setEnginesDrawerOpen(false);
              setMcpModalOpen(true);
            }}
            onDownloadModel={async (engineId, modelEntry) => {
              const res = await api.downloadEngineModel(engineId, {
                model: modelEntry.file,
                download_url: modelEntry.download_url ?? undefined,
                async_download: true,
              });
              if (isApprovalRequiredResponse(res.status, res.data)) {
                setApprovalAlert(buildApprovalAlertFrom202(res.data, engineId));
                pushToast("warning", `Approval required to download ${modelEntry.file}`);
                return;
              }
              pushToast("info", `Queued download for ${modelEntry.file}`);
            }}
          />
        )}

        {onboardingOpen && (
          <OnboardingWizardModal
            open={onboardingOpen}
            onClose={() => setOnboardingOpen(false)}
            activeProjectSlug={project?.slug ?? null}
            onCompleted={async (res) => {
              await refreshEnginesAndHealth();
              if (project && res.project_defaults_updated) {
                await loadProjectBySlug(project.slug);
              }
              setOnboardingDismissed(true);
              pushToast(
                "success",
                `Configured ${res.applied_engine_ids.length} engine(s) (${res.profile})`
              );
            }}
          />
        )}

        {mcpModalOpen && (
          <McpConnectModal open={mcpModalOpen} onClose={() => setMcpModalOpen(false)} />
        )}

        {worldbookModalOpen && project && (
          <WorldbookModal
            open={worldbookModalOpen}
            onClose={() => setWorldbookModalOpen(false)}
            project={project}
            activePageNumber={activePage?.page_number ?? 1}
            onSaveWorldbook={async (entries, maxChars) => {
              const nextProj = await api.patchProject(project.slug, {
                worldbook: entries,
                worldbook_max_chars: maxChars,
              });
              setProject(nextProj);
              pushToast("success", `Saved Worldbook (${entries.length})`);
            }}
          />
        )}

        {quickDrawerOpen && project && activePage && (
          <PanelQuickDrawer
            open={quickDrawerOpen}
            slug={project.slug}
            pageNumber={activePage.page_number}
            slot={activeSlot}
            project={project}
            engines={engines}
            defaultImageEngineId={project.default_image_engine_id}
            installedModels={activeEngineModels}
            progress={
              activeSlot
                ? getSlotRenderProgress(renderProgress, activePage.page_number, activeSlot.slot_id)
                : undefined
            }
            cacheBust={cacheBust}
            onClose={() => setQuickDrawerOpen(false)}
            onSaveSlot={handleSaveSlot}
            onRenderSlot={handleRenderSlot}
            onSelectTake={handleSelectSlotTake}
            onSwitchMode={(nextMode) => {
              if (nextMode !== "view") setSlotSheetOpen(false);
              setCanvasMode(nextMode);
            }}
            onOpenFullInspector={() => {
              setSlotSheetTab("inspect");
              setSlotSheetOpen(true);
            }}
          />
        )}

        {coverModalOpen && project && activePage && activeTemplateMeta?.is_cover && (
          <CoverMetaModal
            open={coverModalOpen}
            coverRole={activeTemplateMeta.cover_role}
            coverMeta={activePage.cover_meta}
            projectTitle={project.title}
            projectIssue={project.issue_badge}
            onClose={() => setCoverModalOpen(false)}
            onSave={async (meta: Partial<CoverMeta>) => {
              const { project: nextProj } = await api.patchPage(
                project.slug,
                activePage.page_number,
                { cover_meta: meta }
              );
              setProject(nextProj);
              pushToast("success", "Saved cover metadata");
            }}
          />
        )}
      </Suspense>

      <KeyboardShortcutsModal
        open={shortcutsModalOpen}
        onClose={() => setShortcutsModalOpen(false)}
      />

      {/* Toast Notifications */}
      {toasts.length > 0 && (
        <div
          aria-live="polite"
          className="fixed bottom-16 right-3 z-50 flex flex-col gap-1.5 max-w-[calc(100vw-24px)] sm:max-w-md pointer-events-none"
        >
          {toasts.map((t) => (
            <button
              type="button"
              key={t.id}
              data-testid={`toast-${t.kind}`}
              onClick={() => setToasts((prev) => prev.filter((item) => item.id !== t.id))}
              title="Click to dismiss"
              className={`pointer-events-auto cursor-pointer text-left px-3 py-2 rounded-xl border text-xs shadow-xl backdrop-blur-md break-words ${
                t.kind === "error"
                  ? "bg-[#181B22]/95 border-[#E5484D] text-[#E6E8EC]"
                  : t.kind === "warning"
                  ? "bg-[#181B22]/95 border-amber-400/70 text-[#E6E8EC]"
                  : t.kind === "success"
                  ? "bg-[#181B22]/95 border-emerald-500/60 text-[#E6E8EC]"
                  : "bg-[#181B22]/95 border-white/[0.12] text-[#E6E8EC]"
              }`}
            >
              {t.message}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

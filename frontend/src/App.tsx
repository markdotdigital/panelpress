import { useCallback, useEffect, useMemo, useState } from "react";
import { Plus, ShieldAlert, X } from "lucide-react";
import * as api from "./api/client";
import { ApiError, projectFileUrl } from "./api/client";
import { useProjectStream } from "./hooks/useProjectStream";
import type {
  ActionPlan,
  ApprovalScope,
  AutonomyLevel,
  Balloon,
  CanvasMode,
  Caption,
  CoverMeta,
  DotStatus,
  EngineEntry,
  KomaTemplateId,
  KomaTemplateMeta,
  NormPoint,
  ProjectState,
  ProjectSummary,
  SfxItem,
  Slot,
  StudioView,
  ToastItem,
} from "./types/api";
import { TopBar } from "./components/TopBar";
import { ProjectModal } from "./components/ProjectModal";
import { PageStrip } from "./components/PageStrip";
import { CanvasToolbar } from "./components/CanvasToolbar";
import { B5Canvas } from "./components/B5Canvas";
import { ModePill } from "./components/ModePill";
import { SlotSheet } from "./components/SlotSheet";
import { EnginesDrawer } from "./components/EnginesDrawer";
import { DirectorChatPane } from "./components/DirectorChatPane";
import { CoverMetaModal } from "./components/CoverMetaModal";

const ACTIVE_SLUG_KEY = "panelpress.activeSlug";

export function App() {
  const [isDesktop, setIsDesktop] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1024 : false
  );
  const [studioView, setStudioView] = useState<StudioView>("canvas");
  const [canvasMode, setCanvasMode] = useState<CanvasMode>("view");

  const [dotStatus, setDotStatus] = useState<DotStatus>("offline");
  const [templates, setTemplates] = useState<Record<KomaTemplateId, KomaTemplateMeta>>(
    {} as Record<KomaTemplateId, KomaTemplateMeta>
  );
  const [engines, setEngines] = useState<EngineEntry[]>([]);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [project, setProject] = useState<ProjectState | null>(null);
  const [activePageNumber, setActivePageNumber] = useState<number>(1);
  const [activeSlotId, setActiveSlotId] = useState<string>("s1");
  const [slotSheetOpen, setSlotSheetOpen] = useState(false);

  const [projectsModalOpen, setProjectsModalOpen] = useState(false);
  const [enginesDrawerOpen, setEnginesDrawerOpen] = useState(false);
  const [coverModalOpen, setCoverModalOpen] = useState(false);

  const [lastPlanPreview, setLastPlanPreview] = useState<ActionPlan | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [cacheBust, setCacheBust] = useState<number>(() => Date.now());
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [bootLoading, setBootLoading] = useState(true);

  const pushToast = useCallback((kind: ToastItem["kind"], message: string) => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, kind, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  useEffect(() => {
    const onResize = () => setIsDesktop(window.innerWidth >= 1024);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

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

  const loadProjectBySlug = useCallback(async (slug: string) => {
    const loaded = await api.getProject(slug);
    setProject(loaded);
    window.localStorage.setItem(ACTIVE_SLUG_KEY, loaded.slug);
    setActivePageNumber((prev) =>
      loaded.pages.some((p) => p.page_number === prev)
        ? prev
        : loaded.pages[0]?.page_number ?? 1
    );
    return loaded;
  }, []);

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
        const [h, engList, projList] = await Promise.all([
          api.fetchHealth(false),
          api.fetchEngines(),
          api.listProjects(),
        ]);
        if (!active) return;
        setDotStatus(h.dot_status);
        setTemplates(h.koma_templates);
        setEngines(engList);
        setProjects(projList);

        const savedSlug = window.localStorage.getItem(ACTIVE_SLUG_KEY);
        const preferred =
          projList.find((p) => p.slug === savedSlug)?.slug ?? projList[0]?.slug ?? null;
        if (preferred) {
          await loadProjectBySlug(preferred);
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

  const { renderProgress, approvalAlert, setApprovalAlert } = useProjectStream(
    project?.slug ?? null,
    {
      onProjectRefresh: () => void refreshActiveProject(),
      onEnginesRefresh: () => void refreshEnginesAndHealth(),
      onCompositeBust: () => setCacheBust(Date.now()),
      onToast: pushToast,
    }
  );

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

  const handleSelectProject = async (slug: string) => {
    try {
      await loadProjectBySlug(slug);
      setSlotSheetOpen(false);
      setLastPlanPreview(null);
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
    setLastPlanPreview(null);
    pushToast("success", `Created project '${created.title}'`);
  };

  const handlePatchProject = async (slug: string, patch: api.PatchProjectInput) => {
    const updated = await api.patchProject(slug, patch);
    setProject(updated);
    const list = await api.listProjects();
    setProjects(list);
  };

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
      setCacheBust(Date.now());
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

  const handleRenderSlot = async (
    pageNumber: number,
    slotId: string,
    opts: { engineId?: string | null; seed?: number | null; overrideLocked?: boolean }
  ) => {
    if (!project) return;
    const payload: api.RenderSlotInput = {
      page_number: pageNumber,
      engine_id: opts.engineId ?? project.default_image_engine_id ?? "blueprint-local",
      seed: opts.seed ?? null,
      override_locked: opts.overrideLocked ?? false,
    };
    try {
      const { status, data } = await api.renderSlot(project.slug, slotId, payload);
      if (status === 202 || data.approval_needed) {
        const engineId = String(
          data.engine_id ?? payload.engine_id ?? "protected-node"
        );
        const scope: ApprovalScope =
          data.scope === "panel" || data.scope === "batch" || data.scope === "window"
            ? data.scope
            : "panel";
        setApprovalAlert({
          engine_id: engineId,
          scope,
          panel_id: typeof data.panel_id === "string" ? data.panel_id : null,
          job_id: typeof data.job_id === "string" ? data.job_id : null,
          reason: String(
            data.error ?? data.reason ?? "Protected node requires human approval"
          ),
          retrySlot: {
            pageNumber,
            slotId,
            action: "render",
            payload: payload as unknown as Record<string, unknown>,
          },
        });
        pushToast("warning", `Approval needed for ${engineId}`);
        return;
      }
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
    } catch (err) {
      handleApiError(err, "Slot render failed");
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
      if (status === 202 || data.approval_needed) {
        const engineId = String(data.engine_id ?? payload.engine_id ?? "protected-node");
        const scope: ApprovalScope =
          data.scope === "panel" || data.scope === "batch" || data.scope === "window"
            ? data.scope
            : "panel";
        setApprovalAlert({
          engine_id: engineId,
          scope,
          panel_id: typeof data.panel_id === "string" ? data.panel_id : null,
          job_id: typeof data.job_id === "string" ? data.job_id : null,
          reason: String(
            data.error ?? data.reason ?? "Protected node requires human approval"
          ),
          retrySlot: {
            pageNumber,
            slotId,
            action: "inpaint",
            payload: payload as unknown as Record<string, unknown>,
          },
        });
        pushToast("warning", `Approval needed for ${engineId}`);
        return;
      }
      setCacheBust(Date.now());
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
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
      pushToast("success", `Audit crop recentered [${cropCenter[0]}, ${cropCenter[1]}]`);
    } catch (err) {
      handleApiError(err, "Failed to recenter audit crop");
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
        setCacheBust(Date.now());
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
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
      pushToast("success", `Composited Page ${activePage.page_number}`);
    } catch (err) {
      handleApiError(err, "Composite page failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRenderAllSlotsOnPage = async (engineOverride?: string) => {
    if (!project || !activePage) return;
    setBusyAction(engineOverride === "blueprint-local" ? "blueprint" : "render_page");
    try {
      const targetEngine =
        engineOverride ?? project.default_image_engine_id ?? "blueprint-local";
      for (const slot of Object.values(activePage.slots)) {
        if (slot.locked || slot.approval_state === "approved") continue;
        await handleRenderSlot(activePage.page_number, slot.slot_id, {
          engineId: targetEngine,
          overrideLocked: false,
        });
      }
      try {
        await api.compositePage(project.slug, activePage.page_number, false);
      } catch (compErr) {
        if (!(compErr instanceof ApiError && compErr.isUnimplementedRoute)) {
          throw compErr;
        }
      }
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
      pushToast("success", `Rendered Page ${activePage.page_number}`);
    } catch (err) {
      handleApiError(err, "Page render failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleExportPdf = async () => {
    if (!project) return;
    setBusyAction("pdf");
    try {
      await api.exportProjectPdf(project.slug);
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
      pushToast("success", "300 DPI Tankobon PDF exported");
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
      setCacheBust(Date.now());
      await loadProjectBySlug(project.slug);
      pushToast("success", "Continuity progression sheet exported");
    } catch (err) {
      handleApiError(err, "Continuity sheet export failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleApproveEngine = async (
    engineId: string,
    scope: Exclude<ApprovalScope, "none">,
    durationMinutes: number
  ) => {
    try {
      const matchingAlert =
        approvalAlert && approvalAlert.engine_id === engineId ? approvalAlert : null;
      await api.grantEngineApproval(engineId, {
        scope,
        duration_minutes: durationMinutes,
        panel_id: matchingAlert?.panel_id ?? null,
        job_id: matchingAlert?.job_id ?? null,
      });
      await refreshEnginesAndHealth();
      pushToast("success", `Approved ${engineId} (${scope} ${durationMinutes}m)`);

      if (matchingAlert) {
        const retry = matchingAlert.retrySlot;
        setApprovalAlert(null);
        if (retry && project) {
          if (retry.action === "render") {
            await handleRenderSlot(retry.pageNumber, retry.slotId, {
              engineId: String(retry.payload.engine_id ?? engineId),
              seed: retry.payload.seed as number | null | undefined,
              overrideLocked: Boolean(retry.payload.override_locked),
            });
          } else {
            await handleSubmitInpaint(retry.pageNumber, retry.slotId, {
              mask_b64: String(retry.payload.mask_b64 ?? ""),
              prompt: String(retry.payload.prompt ?? ""),
              negative_prompt: String(retry.payload.negative_prompt ?? ""),
              strength: Number(retry.payload.strength ?? 0.42),
              engine_id: engineId,
              override_locked: Boolean(retry.payload.override_locked),
            });
          }
        }
      }
    } catch (err) {
      handleApiError(err, "Failed to grant approval");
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
  const continuityUrl = project?.continuity_sheet_path
    ? projectFileUrl(project.slug, project.continuity_sheet_path, cacheBust)
    : "";

  const showCanvasPane = isDesktop || studioView === "canvas";
  const showDirectorRail =
    (isDesktop && (studioView === "director" || !slotSheetOpen)) ||
    (!isDesktop && studioView === "director");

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
        onOpenProjects={() => setProjectsModalOpen(true)}
        onOpenEngines={() => setEnginesDrawerOpen(true)}
      />

      {/* Protected Node Inline Approval Banner */}
      {approvalAlert && (
        <div
          data-testid="approval-alert-banner"
          className="px-3 py-2 bg-[#E5484D]/15 border-b border-[#E5484D]/50 flex items-center justify-between gap-2 text-xs shrink-0 z-30 flex-wrap"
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
              onClick={() => void handleApproveEngine(approvalAlert.engine_id, "window", 60)}
              className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
            >
              +1h Window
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
      )}

      {/* Main Body */}
      {bootLoading ? (
        <div className="flex-1 flex items-center justify-center text-xs text-[#8C93A3]">
          Loading Darkroom Studio...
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
          <button
            type="button"
            data-testid="empty-new-project-btn"
            onClick={() => setProjectsModalOpen(true)}
            className="min-h-[44px] px-5 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] text-white text-sm font-semibold flex items-center gap-2 cursor-pointer"
          >
            <Plus className="w-4 h-4" />
            <span>New Project</span>
          </button>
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
              />

              <CanvasToolbar
                isCover={activeTemplateMeta.is_cover}
                busyAction={busyAction}
                pdfPath={project.pdf_path}
                continuityPath={project.continuity_sheet_path}
                pdfUrl={pdfUrl}
                continuityUrl={continuityUrl}
                onComposite={() => void handleCompositePage()}
                onBlueprintPage={() => void handleRenderAllSlotsOnPage("blueprint-local")}
                onRenderPage={() => void handleRenderAllSlotsOnPage()}
                onExportPdf={() => void handleExportPdf()}
                onExportContinuity={() => void handleExportContinuity()}
                onOpenCoverMeta={() => setCoverModalOpen(true)}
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
              progress={activeSlot ? renderProgress[activeSlot.slot_id] : undefined}
              cacheBust={cacheBust}
              isDesktop={true}
              onClose={() => setSlotSheetOpen(false)}
              onSaveSlot={handleSaveSlot}
              onToggleLock={handleToggleSlotLock}
              onRenderSlot={handleRenderSlot}
              onRecenterCrop={handleRecenterCrop}
            />
          )}

          {showDirectorRail && (
            <aside
              className={
                isDesktop
                  ? "w-[390px] xl:w-[420px] shrink-0 h-full border-l border-white/[0.08] overflow-hidden"
                  : "flex-1 min-w-0 min-h-0 overflow-hidden"
              }
            >
              <DirectorChatPane
                project={project}
                engines={engines}
                activePageNumber={activePage.page_number}
                activeSlotId={activeSlot?.slot_id ?? null}
                lastPlanPreview={lastPlanPreview}
                onChangeAutonomy={async (level: AutonomyLevel) => {
                  const updated = await api.patchProject(project.slug, {
                    autonomy_level: level,
                  });
                  setProject(updated);
                }}
                onChangeWriterEngine={async (engineId) => {
                  const updated = await api.patchProject(project.slug, {
                    default_writer_engine_id: engineId,
                  });
                  setProject(updated);
                }}
                onSendChat={async (text) => {
                  const res = await api.sendDirectorChat(project.slug, {
                    prompt: text,
                    engine_id: project.default_writer_engine_id,
                    active_page_number: activePage.page_number,
                    active_slot_id: activeSlot?.slot_id ?? null,
                    autonomy_level: project.autonomy_level,
                  });
                  setProject(res.project);
                  setLastPlanPreview(res.plan_preview);
                }}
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
              progress={activeSlot ? renderProgress[activeSlot.slot_id] : undefined}
              cacheBust={cacheBust}
              isDesktop={false}
              onClose={() => setSlotSheetOpen(false)}
              onSaveSlot={handleSaveSlot}
              onToggleLock={handleToggleSlotLock}
              onRenderSlot={handleRenderSlot}
              onRecenterCrop={handleRecenterCrop}
            />
          )}
        </div>
      )}

      {/* Modals & Drawers */}
      {projectsModalOpen && (
        <ProjectModal
          open={projectsModalOpen}
          onClose={() => setProjectsModalOpen(false)}
          projects={projects}
          activeProject={project}
          templates={templates}
          engines={engines}
          onSelectProject={(slug) => void handleSelectProject(slug)}
          onCreateProject={handleCreateProject}
          onPatchProject={handlePatchProject}
        />
      )}

      <EnginesDrawer
        open={enginesDrawerOpen}
        onClose={() => setEnginesDrawerOpen(false)}
        engines={engines}
        onProbeEngine={async (id) => {
          await api.probeEngine(id);
          await refreshEnginesAndHealth();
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
      />

      {project && activePage && activeTemplateMeta?.is_cover && (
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

      {/* Toast Notifications */}
      {toasts.length > 0 && (
        <div
          aria-live="polite"
          className="fixed top-14 right-3 z-50 flex flex-col gap-1.5 max-w-[calc(100vw-24px)] sm:max-w-xs pointer-events-none"
        >
          {toasts.map((t) => (
            <div
              key={t.id}
              data-testid={`toast-${t.kind}`}
              className={`px-3 py-2 rounded-xl border text-xs shadow-xl backdrop-blur-md ${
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
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

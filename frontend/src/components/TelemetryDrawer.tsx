import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  ExternalLink,
  FileDown,
  Info,
  Radio,
  RefreshCw,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import {
  autoPolishIssue,
  cancelBackgroundJob,
  clearRecentTelemetry,
  exportAllIssueFormats,
  fetchJobStatus,
  fetchProjectDiagnostics,
  fetchRecentTelemetry,
  fetchSlopAudit,
  projectFileUrl,
  rewriteDialogueWritersRoom,
  runStoryCoherenceAudit,
} from "../api/client";
import type {
  LiveStreamEvent,
  ProjectDiagnosticsResponse,
  ProjectState,
  TelemetryEvent,
  WritersRoomSlopAudit,
  WritersRoomStoryAuditResponse,
} from "../types/api";

export type CockpitTab = "activity" | "diagnostics" | "live";

interface TelemetryDrawerProps {
  open: boolean;
  onClose: () => void;
  activeProject: ProjectState | null;
  onToggleProjectTelemetry?: (slug: string, enabled: boolean) => Promise<void>;
  initialTab?: CockpitTab;
  sseConnected?: boolean;
  liveEvents?: LiveStreamEvent[];
  onClearLiveEvents?: () => void;
  onJumpToPage?: (pageNumber: number, slotId?: string) => void;
  onAutoPolishPage?: (pageNumber: number) => void;
  onIssueAction?: (hint: string) => void;
  onProjectUpdated?: (proj: ProjectState) => void;
  onToast?: (kind: "success" | "info" | "warning" | "error", message: string) => void;
}

const COCKPIT_TABS: ReadonlyArray<{ id: CockpitTab; label: string }> = [
  { id: "activity", label: "Activity Log" },
  { id: "diagnostics", label: "Diagnostics" },
  { id: "live", label: "Live Stream" },
];

function formatEventTime(ts: string | undefined): string {
  if (!ts) return "—";
  try {
    const d = new Date(ts);
    if (Number.isNaN(d.getTime())) return ts;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return ts;
  }
}

function summarizeChips(ev: Record<string, unknown>): Array<{ label: string; warn?: boolean }> {
  const chips: Array<{ label: string; warn?: boolean }> = [];
  if (typeof ev.page_number === "number") chips.push({ label: `p${ev.page_number}` });
  if (typeof ev.slot_id === "string" && ev.slot_id) chips.push({ label: ev.slot_id.toUpperCase() });
  if (typeof ev.model === "string" && ev.model) {
    chips.push({ label: ev.model.split("/").pop() || ev.model });
  }
  if (typeof ev.seed === "number") chips.push({ label: `seed ${ev.seed}` });
  if (typeof ev.stage === "string" && ev.stage) chips.push({ label: ev.stage });
  if (typeof ev.kind === "string" && ev.kind) chips.push({ label: ev.kind });
  if (typeof ev.step === "number" && typeof ev.total_steps === "number" && ev.total_steps > 0) {
    chips.push({ label: `step ${ev.step}/${ev.total_steps}` });
  }
  if (typeof ev.progress_pct === "number") chips.push({ label: `${Math.round(ev.progress_pct)}%` });
  if (typeof ev.duration_sec === "number" && ev.duration_sec > 0) {
    chips.push({ label: `${ev.duration_sec.toFixed(1)}s` });
  }
  if (typeof ev.qa_score === "number") {
    chips.push({
      label: `QA ${ev.qa_score}${ev.qa_passed === false ? " FAIL" : ""}`,
      warn: ev.qa_passed === false,
    });
  } else if (typeof ev.score === "number") {
    chips.push({
      label: `Score ${ev.score}${ev.passed === false ? " FAIL" : ""}`,
      warn: ev.passed === false,
    });
  }
  if (typeof ev.steps === "number") chips.push({ label: `${ev.steps} steps` });
  if (typeof ev.tool_calls === "number") chips.push({ label: `${ev.tool_calls} tools` });
  if (typeof ev.tool_name === "string" && ev.tool_name) chips.push({ label: ev.tool_name });
  if (ev.unverified_claim_warning) {
    chips.push({ label: "Unverified claim warning", warn: true });
  }
  if (typeof ev.error === "string" && ev.error) {
    chips.push({ label: ev.error.slice(0, 64), warn: true });
  }
  return chips;
}

export function TelemetryDrawer({
  open,
  onClose,
  activeProject,
  onToggleProjectTelemetry,
  initialTab = "activity",
  sseConnected = false,
  liveEvents = [],
  onClearLiveEvents,
  onJumpToPage,
  onAutoPolishPage,
  onIssueAction,
  onProjectUpdated,
  onToast,
}: TelemetryDrawerProps) {
  const tabIdPrefix = useId();
  const [activeTab, setActiveTab] = useState<CockpitTab>(initialTab);
  const [scope, setScope] = useState<"project" | "all">(activeProject ? "project" : "all");
  const [events, setEvents] = useState<TelemetryEvent[]>([]);
  const [loading, setLoading] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [toggling, setToggling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [diagnostics, setDiagnostics] = useState<ProjectDiagnosticsResponse | null>(null);
  const [diagLoading, setDiagLoading] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [issuePolishBusy, setIssuePolishBusy] = useState(false);
  const [exportAllBusy, setExportAllBusy] = useState(false);
  const [slopAuditBusy, setSlopAuditBusy] = useState(false);
  const [storyAuditBusy, setStoryAuditBusy] = useState(false);
  const [writersRoomBusy, setWritersRoomBusy] = useState(false);
  const [slopAudit, setSlopAudit] = useState<WritersRoomSlopAudit | null>(null);
  const [storyAudit, setStoryAudit] = useState<WritersRoomStoryAuditResponse | null>(null);
  const [exportIncludeMedia, setExportIncludeMedia] = useState(false);
  const [issueActionStatus, setIssueActionStatus] = useState<string | null>(null);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const diagReqSeqRef = useRef(0);
  const issueActionSeqRef = useRef(0);
  const activeSlugRef = useRef<string | null>(activeProject?.slug ?? null);
  const tabRefs = useRef<Record<CockpitTab, HTMLButtonElement | null>>({
    activity: null,
    diagnostics: null,
    live: null,
  });

  const activeSlug = activeProject?.slug ?? null;
  activeSlugRef.current = activeSlug;
  const effectiveSlug = scope === "project" && activeSlug ? activeSlug : null;

  // Never display stale diagnostics or apply in-flight issue actions from a previously opened project
  useEffect(() => {
    diagReqSeqRef.current += 1;
    issueActionSeqRef.current += 1;
    setDiagnostics(null);
    setDiagError(null);
    setIssueActionStatus(null);
    setIssuePolishBusy(false);
    setExportAllBusy(false);
    setSlopAuditBusy(false);
    setStoryAuditBusy(false);
    setWritersRoomBusy(false);
    setSlopAudit(null);
    setStoryAudit(null);
  }, [activeSlug]);

  useEffect(() => {
    return () => {
      issueActionSeqRef.current += 1;
    };
  }, []);

  const pollIssueJob = useCallback(
    async <TResult,>(
      jobId: string,
      reqSlug: string,
      seq: number,
      fallbackLabel: string
    ): Promise<TResult | null> => {
      for (let attempt = 0; attempt < 600; attempt += 1) {
        if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
          return null;
        }
        const st = await fetchJobStatus<TResult>(jobId);
        if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
          return null;
        }
        const pct =
          typeof st.progress_pct === "number" ? ` (${Math.round(st.progress_pct)}%)` : "";
        if (st.detail) {
          setIssueActionStatus(`${st.detail}${pct}`);
        } else {
          setIssueActionStatus(`${fallbackLabel}${pct}`);
        }
        if (st.status === "completed") {
          return (st.result ?? null) as TResult | null;
        }
        if (st.status === "approval_needed") {
          throw new Error(
            st.error || `${fallbackLabel} paused: human approval required for Protected Node engine`
          );
        }
        if (st.status === "failed" || st.status === "cancelled") {
          throw new Error(st.error || `${fallbackLabel} ${st.status}`);
        }
        await new Promise((resolve) => setTimeout(resolve, 450));
      }
      throw new Error(`${fallbackLabel} timed out while waiting for background job`);
    },
    []
  );

  useEffect(() => {
    if (open) {
      setActiveTab(initialTab);
    }
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const eventsReqSeqRef = useRef(0);

  const loadEvents = useCallback(async () => {
    const reqSeq = ++eventsReqSeqRef.current;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchRecentTelemetry({
        slug: effectiveSlug,
        limit: 100,
      });
      if (eventsReqSeqRef.current !== reqSeq) return;
      setEvents(res.events ?? []);
    } catch (err) {
      if (eventsReqSeqRef.current !== reqSeq) return;
      setError(err instanceof Error ? err.message : "Failed to load activity log");
    } finally {
      if (eventsReqSeqRef.current === reqSeq) {
        setLoading(false);
      }
    }
  }, [effectiveSlug]);

  const loadDiagnostics = useCallback(async () => {
    if (!activeSlug) {
      setDiagnostics(null);
      return;
    }
    const reqSeq = ++diagReqSeqRef.current;
    const reqSlug = activeSlug;
    setDiagLoading(true);
    setDiagError(null);
    try {
      const res = await fetchProjectDiagnostics(reqSlug);
      if (diagReqSeqRef.current !== reqSeq) return;
      if (res && typeof res.readiness_score === "number" && res.slug === reqSlug) {
        setDiagnostics(res);
      } else {
        setDiagnostics(null);
      }
    } catch (err) {
      if (diagReqSeqRef.current !== reqSeq) return;
      setDiagError(err instanceof Error ? err.message : "Failed to load issue diagnostics");
    } finally {
      if (diagReqSeqRef.current === reqSeq) {
        setDiagLoading(false);
      }
    }
  }, [activeSlug]);

  useEffect(() => {
    if (!open) return;
    if (!activeProject && scope === "project") {
      setScope("all");
      return;
    }
    if (activeTab === "activity") {
      void loadEvents();
    }
    if (activeSlug) {
      void loadDiagnostics();
    }
  }, [open, activeProject, activeSlug, scope, activeTab, loadEvents, loadDiagnostics]);

  // Auto-refresh diagnostics & active jobs when mutating SSE events arrive while drawer is open
  const latestLiveEventId = liveEvents[0]?.id ?? null;
  const latestLiveEventType = liveEvents[0]?.event ?? "";
  useEffect(() => {
    if (!open || !activeSlug || !latestLiveEventId) return;
    const shouldRefresh =
      latestLiveEventType === "render.completed" ||
      latestLiveEventType === "render.failed" ||
      latestLiveEventType === "page.composited" ||
      latestLiveEventType === "page.critic_completed" ||
      latestLiveEventType === "cast_sheet.generated" ||
      latestLiveEventType === "location_sheet.generated" ||
      latestLiveEventType === "video.export.progress" ||
      latestLiveEventType === "video.export.completed" ||
      latestLiveEventType === "slot.shootout.completed" ||
      latestLiveEventType.startsWith("chapter.");
    if (!shouldRefresh) return;
    const timer = window.setTimeout(() => {
      void loadDiagnostics();
    }, 450);
    return () => window.clearTimeout(timer);
  }, [open, activeSlug, latestLiveEventId, latestLiveEventType, loadDiagnostics]);

  const activeDiagnostics =
    diagnostics && activeSlug && diagnostics.slug === activeSlug ? diagnostics : null;
  const activeRunningJobs = (activeDiagnostics?.active_jobs ?? []).filter(
    (j) => j.status === "running"
  );

  // Auto-poll background job progress while viewing Live Stream with running jobs
  useEffect(() => {
    if (!open || activeTab !== "live" || !activeSlug || activeRunningJobs.length === 0) return;
    const id = window.setInterval(() => {
      void loadDiagnostics();
    }, 2500);
    return () => window.clearInterval(id);
  }, [open, activeTab, activeSlug, activeRunningJobs.length, loadDiagnostics]);

  if (!open) return null;

  const telemetryOn = activeProject ? activeProject.telemetry_enabled !== false : false;

  const handleClear = async () => {
    if (!activeProject) return;
    setClearing(true);
    setError(null);
    try {
      await clearRecentTelemetry(activeProject.slug);
      await loadEvents();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear activity log");
    } finally {
      setClearing(false);
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = COCKPIT_TABS.findIndex((t) => t.id === activeTab);
    let nextIdx = idx;
    if (e.key === "ArrowRight") nextIdx = (idx + 1) % COCKPIT_TABS.length;
    else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + COCKPIT_TABS.length) % COCKPIT_TABS.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = COCKPIT_TABS.length - 1;
    else return;
    e.preventDefault();
    const nextTab = COCKPIT_TABS[nextIdx].id;
    setActiveTab(nextTab);
    tabRefs.current[nextTab]?.focus();
  };

  return (
    <div
      data-testid="telemetry-drawer"
      role="dialog"
      aria-modal="true"
      aria-label="Studio Cockpit & Activity Log"
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex justify-end"
    >
      <div className="w-full max-w-xl h-full bg-[#12141A] border-l border-white/[0.08] shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Activity className="w-4 h-4 text-[#00CEC9] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E6E8EC] truncate">
              Studio Cockpit &amp; Telemetry
            </h2>
            {activeDiagnostics && activeProject && (
              <span
                data-testid="cockpit-header-score"
                className={`px-1.5 py-0.5 rounded border text-[10px] font-mono font-semibold ${
                  activeDiagnostics.status === "ready"
                    ? "bg-emerald-500/15 border-emerald-400/40 text-emerald-300"
                    : "bg-amber-500/15 border-amber-400/40 text-amber-200"
                }`}
              >
                {activeDiagnostics.readiness_score}/100
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close studio cockpit drawer"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Accessible Tablist (non-color underline indicator + keyboard navigation) */}
        <div
          role="tablist"
          aria-label="Studio Cockpit sections"
          onKeyDown={handleTabKeyDown}
          className="px-3 pt-1 border-b border-white/[0.08] bg-[#0B0C0F]/80 flex items-center gap-1 overflow-x-auto no-scrollbar shrink-0"
        >
          {COCKPIT_TABS.map((tab) => {
            const selected = activeTab === tab.id;
            const tabElId = `${tabIdPrefix}-tab-${tab.id}`;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[tab.id] = el;
                }}
                id={tabElId}
                type="button"
                role="tab"
                tabIndex={selected ? 0 : -1}
                aria-selected={selected}
                data-testid={`cockpit-tab-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`relative min-h-[38px] px-3 text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer border-b-2 transition-colors focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[#00CEC9] ${
                  selected
                    ? "border-[#00CEC9] text-[#E6E8EC]"
                    : "border-transparent text-[#8C93A3] hover:text-[#E6E8EC]"
                }`}
              >
                {tab.id === "activity" && <Activity className="w-3.5 h-3.5" aria-hidden="true" />}
                {tab.id === "diagnostics" && (
                  <ClipboardCheck className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                {tab.id === "live" && <Radio className="w-3.5 h-3.5" aria-hidden="true" />}
                <span>{tab.label}</span>
                {tab.id === "activity" && (
                  <span className="px-1.5 py-0.2 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
                    {events.length}
                  </span>
                )}
                {tab.id === "diagnostics" && activeDiagnostics && (
                  <span
                    className={`px-1.5 py-0.2 rounded text-[10px] font-mono border ${
                      activeDiagnostics.issues.some((i) => i.severity === "error")
                        ? "bg-[#E5484D]/20 border-[#E5484D]/45 text-[#E5484D]"
                        : activeDiagnostics.issues.some((i) => i.severity === "warning")
                        ? "bg-amber-500/15 border-amber-400/40 text-amber-200"
                        : "bg-emerald-500/15 border-emerald-400/35 text-emerald-300"
                    }`}
                  >
                    {activeDiagnostics.issues_total ?? activeDiagnostics.issues.length}
                  </span>
                )}
                {tab.id === "live" && (
                  <span
                    className={`px-1.5 py-0.2 rounded text-[10px] font-mono border ${
                      sseConnected
                        ? "bg-emerald-500/15 border-emerald-400/35 text-emerald-300"
                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                    }`}
                  >
                    {liveEvents.length + activeRunningJobs.length}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Tab 1: Persisted Activity & Telemetry History */}
        <div
          role="tabpanel"
          aria-labelledby={`${tabIdPrefix}-tab-activity`}
          hidden={activeTab !== "activity"}
          className={activeTab === "activity" ? "flex-1 min-h-0 flex flex-col" : ""}
        >
          <div className="px-4 py-2.5 border-b border-white/[0.08] flex items-center justify-between gap-2 flex-wrap bg-[#0B0C0F]/60 shrink-0">
            <div className="flex items-center gap-1">
              <button
                type="button"
                data-testid="telemetry-scope-project"
                disabled={!activeProject}
                onClick={() => setScope("project")}
                className={`min-h-[36px] px-2.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-40 ${
                  scope === "project"
                    ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]"
                    : "text-[#8C93A3] border border-white/[0.08]"
                }`}
              >
                {activeProject ? activeProject.title : "Project"}
              </button>
              <button
                type="button"
                data-testid="telemetry-scope-all"
                onClick={() => setScope("all")}
                className={`min-h-[36px] px-2.5 rounded-lg text-xs font-medium cursor-pointer ${
                  scope === "all"
                    ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]"
                    : "text-[#8C93A3] border border-white/[0.08]"
                }`}
              >
                All Projects
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="telemetry-refresh-btn"
                disabled={loading}
                onClick={() => void loadEvents()}
                className="min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`}
                  aria-hidden="true"
                />
                <span>Refresh</span>
              </button>
              {activeProject && (
                <button
                  type="button"
                  data-testid="telemetry-clear-btn"
                  disabled={clearing}
                  onClick={() => void handleClear()}
                  className="min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#E5484D]/20 border border-white/[0.08] text-xs text-[#E5484D] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{clearing ? "Clearing..." : "Clear"}</span>
                </button>
              )}
            </div>
          </div>

          {activeProject && onToggleProjectTelemetry && (
            <div className="px-4 py-2 border-b border-white/[0.08] flex items-center justify-between gap-2 bg-[#12141A] shrink-0">
              <span className="text-[11px] text-[#8C93A3] truncate">
                Logging for <strong className="text-[#E6E8EC]">{activeProject.slug}</strong>
              </span>
              <label className="flex items-center gap-2 text-xs font-medium text-[#E6E8EC] cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="telemetry-drawer-toggle"
                  disabled={toggling}
                  checked={telemetryOn}
                  onChange={async (e) => {
                    const next = e.target.checked;
                    setToggling(true);
                    try {
                      await onToggleProjectTelemetry(activeProject.slug, next);
                    } finally {
                      setToggling(false);
                    }
                  }}
                  className="accent-[#E5484D] w-4 h-4"
                />
                <span>{telemetryOn ? "ON" : "OFF"}</span>
              </label>
            </div>
          )}

          <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2">
            {error && (
              <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
                {error}
              </div>
            )}

            {!loading && events.length === 0 ? (
              <div className="py-10 text-center text-xs text-[#8C93A3]">
                {activeProject && !telemetryOn && scope === "project"
                  ? "Activity logging is OFF for this project."
                  : "No recorded events yet."}
              </div>
            ) : (
              events.map((ev, idx) => {
                const chips = summarizeChips(ev);
                const isWarn = chips.some((c) => c.warn);
                return (
                  <details
                    key={`${ev.ts ?? "t"}-${ev.event}-${idx}`}
                    data-testid="telemetry-event-row"
                    className={`rounded-xl border p-2.5 ${
                      isWarn
                        ? "bg-[#E5484D]/10 border-[#E5484D]/40"
                        : "bg-[#181B22] border-white/[0.08]"
                    }`}
                  >
                    <summary className="cursor-pointer list-none flex items-start justify-between gap-2">
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] font-mono text-[10px] font-semibold text-[#00CEC9]">
                            {ev.event}
                          </span>
                          {ev.slug && (
                            <span className="text-[10px] font-mono text-[#8C93A3]">{ev.slug}</span>
                          )}
                        </div>
                        {chips.length > 0 && (
                          <div className="flex items-center gap-1 flex-wrap">
                            {chips.map((c, cIdx) => (
                              <span
                                key={cIdx}
                                className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                                  c.warn
                                    ? "bg-[#E5484D]/20 text-[#E5484D] border border-[#E5484D]/40"
                                    : "bg-[#0B0C0F]/80 text-[#E6E8EC] border border-white/[0.06]"
                                }`}
                              >
                                {c.label}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                      <span className="text-[10px] font-mono text-[#8C93A3] shrink-0">
                        {formatEventTime(ev.ts)}
                      </span>
                    </summary>
                    <pre className="mt-2 p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.06] text-[10px] font-mono text-[#8C93A3] overflow-x-auto">
                      {JSON.stringify(ev, null, 2)}
                    </pre>
                  </details>
                );
              })
            )}
          </div>
        </div>

        {/* Tab 2: Issue Diagnostics & Continuity */}
        <div
          role="tabpanel"
          aria-labelledby={`${tabIdPrefix}-tab-diagnostics`}
          hidden={activeTab !== "diagnostics"}
          data-testid="cockpit-diagnostics-panel"
          className={activeTab === "diagnostics" ? "flex-1 min-h-0 overflow-y-auto p-3 space-y-3" : ""}
        >
          {!activeProject ? (
            <div className="py-10 text-center text-xs text-[#8C93A3]">
              Open or create a project to inspect issue diagnostics and continuity.
            </div>
          ) : (
            <>
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    data-testid="cockpit-readiness-score"
                    className={`px-2.5 py-1 rounded-lg border text-sm font-mono font-bold ${
                      activeDiagnostics?.status === "ready"
                        ? "bg-emerald-500/15 border-emerald-400/45 text-emerald-300"
                        : activeDiagnostics?.status === "needs_attention"
                        ? "bg-amber-500/15 border-amber-400/45 text-amber-200"
                        : "bg-[#181B22] border-white/[0.1] text-[#C5CBD8]"
                    }`}
                  >
                    {activeDiagnostics ? `${activeDiagnostics.readiness_score}/100` : "—"}
                  </span>
                  <div className="min-w-0">
                    <h3 className="text-xs font-semibold text-[#E6E8EC] truncate">
                      {activeDiagnostics?.title || activeProject.title}
                    </h3>
                    <div className="text-[10px] text-[#8C93A3] font-mono">
                      Status:{" "}
                      <span className="uppercase text-[#E6E8EC]">
                        {activeDiagnostics?.status?.replace(/_/g, " ") || "loading"}
                      </span>
                      {activeDiagnostics?.style_preset ? ` · ${activeDiagnostics.style_preset}` : ""}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  data-testid="cockpit-diagnostics-refresh"
                  disabled={diagLoading}
                  onClick={() => void loadDiagnostics()}
                  className="min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 ${diagLoading ? "animate-spin" : ""}`}
                    aria-hidden="true"
                  />
                  <span>Refresh</span>
                </button>
              </div>

              {diagError && (
                <div role="alert" className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
                  {diagError}
                </div>
              )}

              {issueActionStatus && (
                <div
                  role="status"
                  aria-live="polite"
                  data-testid="cockpit-issue-action-status"
                  className="p-2 rounded-lg bg-emerald-500/10 border border-emerald-400/35 text-[11px] text-emerald-200"
                >
                  {issueActionStatus}
                </div>
              )}

              {/* Issue-Wide Quick Actions */}
              {activeSlug && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <button
                      type="button"
                      data-testid="cockpit-polish-issue-btn"
                      disabled={issuePolishBusy || exportAllBusy}
                      onClick={async () => {
                        const reqSlug = activeSlug;
                        const seq = ++issueActionSeqRef.current;
                        setIssuePolishBusy(true);
                        setDiagError(null);
                        setIssueActionStatus("Starting issue-wide auto-polish...");
                        try {
                          const init = await autoPolishIssue(reqSlug, {
                            use_vlm: false,
                            save_snapshot: true,
                            async_mode: true,
                          });
                          if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                            return;
                          }
                          const res = init.job_id
                            ? await pollIssueJob<typeof init>(
                                init.job_id,
                                reqSlug,
                                seq,
                                "Issue auto-polish"
                              )
                            : init;
                          if (
                            !res ||
                            issueActionSeqRef.current !== seq ||
                            activeSlugRef.current !== reqSlug
                          ) {
                            return;
                          }
                          if (res.project) onProjectUpdated?.(res.project);
                          const msg = `Polished ${res.pages_polished} page(s) · avg ${res.avg_score}/100 · ${res.total_fixes} fix(es)`;
                          setIssueActionStatus(msg);
                          onToast?.("success", msg);
                          await loadDiagnostics();
                        } catch (err) {
                          if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                            return;
                          }
                          const msg = err instanceof Error ? err.message : "Issue auto-polish failed";
                          setDiagError(msg);
                          setIssueActionStatus(null);
                          onToast?.("error", msg);
                        } finally {
                          if (issueActionSeqRef.current === seq && activeSlugRef.current === reqSlug) {
                            setIssuePolishBusy(false);
                          }
                        }
                      }}
                      className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/40 text-xs font-medium text-emerald-200 flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Sparkles className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>{issuePolishBusy ? "Polishing Issue..." : "Polish Issue"}</span>
                    </button>
                    <button
                      type="button"
                      data-testid="cockpit-export-all-btn"
                      disabled={exportAllBusy || issuePolishBusy}
                      onClick={async () => {
                        const reqSlug = activeSlug;
                        const seq = ++issueActionSeqRef.current;
                        setExportAllBusy(true);
                        setDiagError(null);
                        setIssueActionStatus("Starting all-format issue export...");
                        try {
                          const init = await exportAllIssueFormats(reqSlug, {
                            include_covers: true,
                            include_audio_drama: exportIncludeMedia,
                            include_motion_comic: exportIncludeMedia,
                            async_mode: true,
                          });
                          if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                            return;
                          }
                          const res = init.job_id
                            ? await pollIssueJob<typeof init>(
                                init.job_id,
                                reqSlug,
                                seq,
                                "All-format export"
                              )
                            : init;
                          if (
                            !res ||
                            issueActionSeqRef.current !== seq ||
                            activeSlugRef.current !== reqSlug
                          ) {
                            return;
                          }
                          if (res.project) onProjectUpdated?.(res.project);
                          const fmts = (res.formats_exported ?? []).join(", ").toUpperCase();
                          const msg = `Exported ${res.page_count}-page bundle (${fmts})`;
                          setIssueActionStatus(msg);
                          onToast?.("success", msg);
                          await loadDiagnostics();
                        } catch (err) {
                          if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                            return;
                          }
                          const msg = err instanceof Error ? err.message : "Export bundle failed";
                          setDiagError(msg);
                          setIssueActionStatus(null);
                          onToast?.("error", msg);
                        } finally {
                          if (issueActionSeqRef.current === seq && activeSlugRef.current === reqSlug) {
                            setExportAllBusy(false);
                          }
                        }
                      }}
                      className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/40 text-xs font-medium text-[#00CEC9] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <FileDown className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>{exportAllBusy ? "Exporting Bundle..." : "Export All Formats"}</span>
                    </button>
                  </div>
                  <label className="inline-flex items-center gap-1.5 text-[11px] text-[#8C93A3] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      data-testid="cockpit-export-multimedia-toggle"
                      checked={exportIncludeMedia}
                      disabled={exportAllBusy || issuePolishBusy}
                      onChange={(e) => setExportIncludeMedia(e.target.checked)}
                      className="accent-[#00CEC9] cursor-pointer"
                    />
                    <span>Include Audio Drama WAV &amp; Motion Comic MP4 in export bundle</span>
                  </label>

                  {/* Writers' Room Anti-Slop Audit & Dialogue Rewrite */}
                  <div className="pt-1.5 border-t border-white/[0.06] space-y-1.5">
                    <div className="flex items-center gap-2 flex-wrap">
                      <button
                        type="button"
                        data-testid="cockpit-slop-audit-btn"
                        disabled={slopAuditBusy || storyAuditBusy || writersRoomBusy}
                        onClick={async () => {
                          const reqSlug = activeSlug;
                          const seq = ++issueActionSeqRef.current;
                          setSlopAuditBusy(true);
                          setDiagError(null);
                          try {
                            const res = await fetchSlopAudit(reqSlug);
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            setSlopAudit(res.audit);
                            const msg = `Slop Audit: ${res.audit.slop_issue_count} issue(s) · ${res.audit.silent_panel_pct}% silent · ${res.audit.median_words_per_balloon}w median`;
                            setIssueActionStatus(msg);
                            onToast?.(res.audit.passed ? "success" : "info", msg);
                          } catch (err) {
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            const msg = err instanceof Error ? err.message : "Slop audit failed";
                            setDiagError(msg);
                            onToast?.("error", msg);
                          } finally {
                            if (issueActionSeqRef.current === seq && activeSlugRef.current === reqSlug) {
                              setSlopAuditBusy(false);
                            }
                          }
                        }}
                        className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.12] text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <ClipboardCheck className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" aria-hidden="true" />
                        <span>{slopAuditBusy ? "Auditing Dialogue..." : "Slop Audit"}</span>
                      </button>
                      <button
                        type="button"
                        data-testid="cockpit-story-audit-btn"
                        disabled={storyAuditBusy || slopAuditBusy || writersRoomBusy}
                        onClick={async () => {
                          const reqSlug = activeSlug;
                          const seq = ++issueActionSeqRef.current;
                          setStoryAuditBusy(true);
                          setDiagError(null);
                          setIssueActionStatus("Running Cold-Reader story coherence table read...");
                          try {
                            const res = await runStoryCoherenceAudit(reqSlug, { use_llm: true, save: true });
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            setStoryAudit(res);
                            const clarityVal = res.clarity_score ?? res.cold_reader?.clarity_score;
                            const natVal = res.naturalness_score ?? res.cold_reader?.naturalness_score;
                            const dualTxt =
                              typeof clarityVal === "number" && typeof natVal === "number"
                                ? ` (Clarity ${clarityVal} · Naturalness ${natVal})`
                                : "";
                            const msg = `Story Coherence: ${res.combined_score}/100${dualTxt} · ${res.deterministic.issue_count} coherence issue(s)`;
                            setIssueActionStatus(msg);
                            onToast?.(res.passed ? "success" : "info", msg);
                          } catch (err) {
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            const msg = err instanceof Error ? err.message : "Story coherence audit failed";
                            setDiagError(msg);
                            onToast?.("error", msg);
                          } finally {
                            if (issueActionSeqRef.current === seq && activeSlugRef.current === reqSlug) {
                              setStoryAuditBusy(false);
                            }
                          }
                        }}
                        className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.12] text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Info className="w-3.5 h-3.5 text-[#F4C542] shrink-0" aria-hidden="true" />
                        <span>{storyAuditBusy ? "Reading Cold..." : "Story Audit"}</span>
                      </button>
                      <button
                        type="button"
                        data-testid="cockpit-writers-room-rewrite-btn"
                        disabled={writersRoomBusy || slopAuditBusy || storyAuditBusy}
                        onClick={async () => {
                          const reqSlug = activeSlug;
                          const seq = ++issueActionSeqRef.current;
                          setWritersRoomBusy(true);
                          setDiagError(null);
                          setIssueActionStatus("Starting 4-Pass Writers' Room (Spine → Beats → Scenes → Cold-Reader)...");
                          try {
                            const init = await rewriteDialogueWritersRoom(reqSlug, {
                              deterministic_only: false,
                              max_editor_passes: 2,
                              pipeline_mode: "full_4pass",
                              run_cold_reader: true,
                              async_mode: true,
                            });
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            const res = init.job_id
                              ? await pollIssueJob<typeof init>(
                                  init.job_id,
                                  reqSlug,
                                  seq,
                                  "4-Pass Writers' Room"
                                )
                              : init;
                            if (
                              !res ||
                              issueActionSeqRef.current !== seq ||
                              activeSlugRef.current !== reqSlug
                            ) {
                              return;
                            }
                            setSlopAudit(res.after);
                            if (res.coherence_after) {
                              const crObj =
                                res.cold_reader_after &&
                                typeof res.cold_reader_after === "object"
                                  ? (res.cold_reader_after as Record<string, unknown>)
                                  : null;
                              const crInner =
                                crObj &&
                                crObj.cold_reader &&
                                typeof crObj.cold_reader === "object"
                                  ? (crObj.cold_reader as WritersRoomStoryAuditResponse["cold_reader"])
                                  : null;
                              const combined =
                                crObj && typeof crObj.combined_score === "number"
                                  ? crObj.combined_score
                                  : res.coherence_after.coherence_score;
                              const passed =
                                crObj && typeof crObj.passed === "boolean"
                                  ? crObj.passed
                                  : res.coherence_after.passed;
                              const clarityScore =
                                typeof crObj?.clarity_score === "number"
                                  ? crObj.clarity_score
                                  : typeof crInner?.clarity_score === "number"
                                    ? crInner.clarity_score
                                    : null;
                              const naturalnessScore =
                                typeof crObj?.naturalness_score === "number"
                                  ? crObj.naturalness_score
                                  : typeof crInner?.naturalness_score === "number"
                                    ? crInner.naturalness_score
                                    : null;
                              setStoryAudit({
                                ok: true,
                                slug: reqSlug,
                                used_llm: Boolean(crInner),
                                engine_id: res.engine_id,
                                model: res.model,
                                combined_score: combined,
                                clarity_score: clarityScore,
                                naturalness_score: naturalnessScore,
                                passed,
                                deterministic: res.coherence_after,
                                cold_reader: crInner,
                                story_spine: res.story_spine ?? null,
                                page_beats: res.page_beats ?? [],
                              });
                            }
                            if (res.project) onProjectUpdated?.(res.project);
                            const msg = `Writers' Room Rewrite: ${res.before.slop_issue_count} → ${res.after.slop_issue_count} slop issues · ${res.after.silent_panel_pct}% silent · ${res.after.median_words_per_balloon}w median`;
                            setIssueActionStatus(msg);
                            onToast?.("success", msg);
                            await loadDiagnostics();
                          } catch (err) {
                            if (issueActionSeqRef.current !== seq || activeSlugRef.current !== reqSlug) {
                              return;
                            }
                            const msg = err instanceof Error ? err.message : "Writers' Room rewrite failed";
                            setDiagError(msg);
                            setIssueActionStatus(null);
                            onToast?.("error", msg);
                          } finally {
                            if (issueActionSeqRef.current === seq && activeSlugRef.current === reqSlug) {
                              setWritersRoomBusy(false);
                            }
                          }
                        }}
                        className="flex-1 min-h-[36px] px-2.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/45 text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Sparkles className="w-3.5 h-3.5 text-[#E5484D] shrink-0" aria-hidden="true" />
                        <span>{writersRoomBusy ? "Rewriting Dialogue..." : "Rewrite Dialogue"}</span>
                      </button>
                    </div>
                    {storyAudit && (
                      <div
                        data-testid="cockpit-story-audit-summary"
                        className="p-2 rounded-lg bg-[#181B22] border border-white/[0.08] space-y-1 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-[#E6E8EC]">
                            Cold-Reader Story Coherence
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded border font-mono text-[10px] font-bold ${
                              storyAudit.passed
                                ? "bg-emerald-500/15 border-emerald-400/40 text-emerald-300"
                                : "bg-amber-500/15 border-amber-400/40 text-amber-200"
                            }`}
                          >
                            {storyAudit.combined_score}/100
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-2 font-mono text-[10px] text-[#A6ADBC]">
                          {typeof (storyAudit.clarity_score ?? storyAudit.cold_reader?.clarity_score) === "number" && (
                            <span data-testid="cockpit-story-clarity-score">
                              Clarity: {storyAudit.clarity_score ?? storyAudit.cold_reader?.clarity_score}
                            </span>
                          )}
                          {typeof (storyAudit.naturalness_score ?? storyAudit.cold_reader?.naturalness_score) === "number" && (
                            <span data-testid="cockpit-story-naturalness-score">
                              Naturalness: {storyAudit.naturalness_score ?? storyAudit.cold_reader?.naturalness_score}
                            </span>
                          )}
                          <span>Parrots: {storyAudit.deterministic.metrics.sample_line_parrots}</span>
                          <span>Jumps: {storyAudit.deterministic.metrics.unbridged_jumps}</span>
                          <span>Avg: {storyAudit.deterministic.metrics.avg_words_per_page}w/pg</span>
                          <span>Spine: {storyAudit.deterministic.metrics.has_story_spine ? "Locked" : "Missing"}</span>
                        </div>
                        {storyAudit.cold_reader?.cold_reader_summary && (
                          <p className="text-[10px] text-[#C8CDD8] leading-snug">
                            {storyAudit.cold_reader.cold_reader_summary}
                          </p>
                        )}
                      </div>
                    )}
                    {slopAudit && (
                      <div
                        data-testid="cockpit-slop-audit-summary"
                        className="p-2 rounded-lg bg-[#181B22] border border-white/[0.08] space-y-1 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-[#E6E8EC]">
                            Writers&apos; Room Dialogue Audit
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded border font-mono text-[10px] font-bold ${
                              slopAudit.passed
                                ? "bg-emerald-500/15 border-emerald-400/40 text-emerald-300"
                                : "bg-amber-500/15 border-amber-400/40 text-amber-200"
                            }`}
                          >
                            {slopAudit.slop_issue_count} issue{slopAudit.slop_issue_count === 1 ? "" : "s"}
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-2 font-mono text-[10px] text-[#A6ADBC]">
                          <span>Silent: {slopAudit.silent_panel_pct}%</span>
                          <span>Median: {slopAudit.median_words_per_balloon}w/balloon</span>
                          <span>Balloons: {slopAudit.balloon_count}</span>
                          <span>Captions: {slopAudit.caption_count}</span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {activeDiagnostics && (
                <>
                  {/* 4 KPI Summary Cards */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    <div className="p-2 rounded-xl bg-[#181B22] border border-white/[0.08]">
                      <div className="text-[10px] text-[#8C93A3]">Cast Sheets</div>
                      <div className="text-sm font-mono font-semibold text-[#E6E8EC]">
                        {activeDiagnostics.cast_sheets}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#181B22] border border-white/[0.08]">
                      <div className="text-[10px] text-[#8C93A3]">Locations</div>
                      <div className="text-sm font-mono font-semibold text-[#E6E8EC]">
                        {activeDiagnostics.location_sheets}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#181B22] border border-white/[0.08]">
                      <div className="text-[10px] text-[#8C93A3]">Rendered / QA</div>
                      <div className="text-sm font-mono font-semibold text-[#E6E8EC]">
                        {activeDiagnostics.slots_rendered}
                      </div>
                      <div className="text-[9.5px] font-mono text-[#8C93A3]">
                        QA {activeDiagnostics.slots_qa_passed} · OCR {activeDiagnostics.ocr_warning_count}
                      </div>
                    </div>
                    <div className="p-2 rounded-xl bg-[#181B22] border border-white/[0.08]">
                      <div className="text-[10px] text-[#8C93A3]">Audio Ready</div>
                      <div className="text-sm font-mono font-semibold text-[#00CEC9]">
                        {activeDiagnostics.audio ? `${Math.round(activeDiagnostics.audio.ready_pct)}%` : "n/a"}
                      </div>
                      {activeDiagnostics.audio && (
                        <div className="text-[9.5px] font-mono text-[#8C93A3]">
                          {activeDiagnostics.audio.cached_count}/{activeDiagnostics.audio.spoken_count} cues
                          {activeDiagnostics.audio.sfx_cue_count > 0
                            ? ` · ${activeDiagnostics.audio.sfx_cue_count} SFX`
                            : ""}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Actionable Issues */}
                  <div
                    data-testid="cockpit-issues-list"
                    className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2.5 space-y-2"
                  >
                    <div className="flex items-center justify-between">
                      <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
                        Actionable Checks ({activeDiagnostics.issues_total ?? activeDiagnostics.issues.length})
                      </h4>
                      {activeDiagnostics.issues.length === 0 && (
                        <span className="text-[11px] text-emerald-300 flex items-center gap-1">
                          <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>All clear</span>
                        </span>
                      )}
                    </div>
                    {activeDiagnostics.issues.length > 0 && (
                      <ul className="space-y-1.5">
                        {activeDiagnostics.issues.map((issue, idx) => (
                          <li
                            key={`${issue.code}-${issue.page_number ?? 0}-${issue.slot_id ?? ""}-${idx}`}
                            className={`p-2 rounded-lg border text-[11px] flex items-center justify-between gap-2 ${
                              issue.severity === "error"
                                ? "bg-[#E5484D]/12 border-[#E5484D]/45 text-[#E6E8EC]"
                                : issue.severity === "warning"
                                ? "bg-amber-500/10 border-amber-400/35 text-amber-100"
                                : "bg-[#0B0C0F]/70 border-white/[0.06] text-[#C5CBD8]"
                            }`}
                          >
                            <div className="flex items-start gap-1.5 min-w-0">
                              {issue.severity === "info" ? (
                                <Info className="w-3.5 h-3.5 text-[#00CEC9] shrink-0 mt-0.5" aria-hidden="true" />
                              ) : (
                                <AlertTriangle
                                  className={`w-3.5 h-3.5 shrink-0 mt-0.5 ${
                                    issue.severity === "error" ? "text-[#E5484D]" : "text-amber-300"
                                  }`}
                                  aria-hidden="true"
                                />
                              )}
                              <span className="break-words">{issue.message}</span>
                            </div>
                            <div className="flex items-center gap-1 shrink-0">
                              {issue.page_number != null && onJumpToPage && (
                                <button
                                  type="button"
                                  data-testid={`cockpit-jump-p${issue.page_number}-${idx}`}
                                  onClick={() => onJumpToPage(issue.page_number!, issue.slot_id)}
                                  className="min-h-[28px] px-2 rounded bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.1] text-[10px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                                >
                                  <ExternalLink className="w-2.5 h-2.5" aria-hidden="true" />
                                  <span>
                                    p{issue.page_number}
                                    {issue.slot_id ? ` ${issue.slot_id.toUpperCase()}` : ""}
                                  </span>
                                </button>
                              )}
                              {issue.page_number == null &&
                                onIssueAction &&
                                (issue.action_hint === "cast_bible" ||
                                  issue.action_hint === "location_bible" ||
                                  issue.action_hint === "watch_mode") && (
                                  <button
                                    type="button"
                                    data-testid={`cockpit-action-${issue.action_hint}-${idx}`}
                                    onClick={() => onIssueAction(issue.action_hint!)}
                                    className="min-h-[28px] px-2 rounded bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.1] text-[10px] font-medium text-[#00CEC9] flex items-center gap-1 cursor-pointer"
                                  >
                                    <ExternalLink className="w-2.5 h-2.5" aria-hidden="true" />
                                    <span>
                                      {issue.action_hint === "watch_mode" ? "Watch" : "Bible"}
                                    </span>
                                  </button>
                                )}
                              {issue.action_hint === "auto_polish" &&
                                issue.page_number != null &&
                                onAutoPolishPage && (
                                  <button
                                    type="button"
                                    data-testid={`cockpit-polish-p${issue.page_number}-${idx}`}
                                    onClick={() => onAutoPolishPage(issue.page_number!)}
                                    className="min-h-[28px] px-2 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-400/45 text-[10px] font-semibold text-emerald-200 flex items-center gap-1 cursor-pointer"
                                  >
                                    <Sparkles className="w-2.5 h-2.5" aria-hidden="true" />
                                    <span>Polish</span>
                                  </button>
                                )}
                            </div>
                          </li>
                        ))}
                      </ul>
                    )}
                    {(activeDiagnostics.issues_total ?? 0) > activeDiagnostics.issues.length && (
                      <p className="text-[10px] text-[#8C93A3] font-mono">
                        Showing top {activeDiagnostics.issues.length} of {activeDiagnostics.issues_total} checks.
                      </p>
                    )}
                  </div>

                  {/* Per-Page Health Matrix */}
                  <div
                    data-testid="cockpit-pages-matrix"
                    className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2.5 space-y-2 overflow-x-auto"
                  >
                    <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
                      Page Health Matrix ({activeDiagnostics.pages.length})
                    </h4>
                    <table className="w-full text-left border-collapse text-[11px]">
                      <caption className="sr-only">
                        Per-page render, critic score, and OCR baked-text health
                      </caption>
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[10px] text-[#8C93A3]">
                          <th scope="col" className="py-1 pr-2 font-medium">Page</th>
                          <th scope="col" className="py-1 pr-2 font-medium">Rendered</th>
                          <th scope="col" className="py-1 pr-2 font-medium">Critic</th>
                          <th scope="col" className="py-1 pr-2 font-medium">OCR</th>
                          <th scope="col" className="py-1 font-medium text-right">Go</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {activeDiagnostics.pages.map((pg) => (
                          <tr key={pg.page_number} className="text-[#E6E8EC]">
                            <td className="py-1.5 pr-2 font-mono">
                              <span className="font-semibold">p{pg.page_number}</span>
                              <span className="ml-1.5 text-[9.5px] text-[#8C93A3]">
                                {pg.template_id}
                              </span>
                            </td>
                            <td className="py-1.5 pr-2 font-mono">
                              {pg.rendered}
                              {pg.composited ? (
                                <span className="ml-1 text-emerald-300" title="Composited">
                                  ✓
                                </span>
                              ) : null}
                            </td>
                            <td className="py-1.5 pr-2 font-mono">
                              {pg.critic_score != null ? (
                                <span
                                  className={
                                    pg.critic_passed ? "text-emerald-300" : "text-[#E5484D]"
                                  }
                                >
                                  {pg.critic_score}
                                </span>
                              ) : (
                                <span className="text-[#6B7280]">—</span>
                              )}
                            </td>
                            <td className="py-1.5 pr-2 font-mono">
                              {pg.ocr_warnings > 0 ? (
                                <span className="text-amber-300">{pg.ocr_warnings} warn</span>
                              ) : (
                                <span className="text-emerald-300">clean</span>
                              )}
                            </td>
                            <td className="py-1.5 text-right">
                              {onJumpToPage && (
                                <button
                                  type="button"
                                  data-testid={`cockpit-matrix-jump-p${pg.page_number}`}
                                  aria-label={`Jump to page ${pg.page_number}`}
                                  onClick={() => onJumpToPage(pg.page_number)}
                                  className="min-h-[26px] px-2 rounded bg-[#0B0C0F] hover:bg-[#1F232C] border border-white/[0.1] text-[10px] text-[#00CEC9] cursor-pointer"
                                >
                                  Open
                                </button>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {/* Continuity & Exports */}
                  <div
                    data-testid="cockpit-continuity-panel"
                    className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2.5 space-y-2 text-[11px]"
                  >
                    <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
                      Continuity &amp; Export Readiness
                    </h4>
                    <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                      {activeDiagnostics.continuity.current_time_of_day && (
                        <span className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[#E6E8EC]">
                          Time: {activeDiagnostics.continuity.current_time_of_day}
                        </span>
                      )}
                      {activeDiagnostics.continuity.weather && (
                        <span className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[#E6E8EC]">
                          Weather: {activeDiagnostics.continuity.weather}
                        </span>
                      )}
                      <span className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[#A6ADBC]">
                        Facts: {activeDiagnostics.continuity.plot_facts_count}
                      </span>
                      <span className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[#A6ADBC]">
                        Outline Beats: {activeDiagnostics.continuity.chapter_outline_count}
                      </span>
                    </div>
                    {activeDiagnostics.continuity.plot_facts.length > 0 && (
                      <ul className="list-disc pl-4 space-y-0.5 text-[10.5px] text-[#C5CBD8]">
                        {activeDiagnostics.continuity.plot_facts.slice(-4).map((fact, idx) => (
                          <li key={idx}>{fact}</li>
                        ))}
                      </ul>
                    )}
                    <div className="flex flex-wrap gap-1.5 pt-1 border-t border-white/[0.06] text-[10px] font-mono">
                      {[
                        {
                          label: "PDF",
                          path: activeDiagnostics.exports.pdf_path,
                        },
                        {
                          label: "CBZ",
                          path: activeDiagnostics.exports.cbz_path,
                        },
                        {
                          label: "Webtoon",
                          path: activeDiagnostics.exports.webtoon_zip_path,
                        },
                        {
                          label: "Continuity Sheet",
                          path: activeDiagnostics.exports.continuity_sheet_path,
                        },
                        {
                          label: "Audio WAV",
                          path: activeDiagnostics.exports.audio_drama_path ?? null,
                        },
                        {
                          label: `MP4 (${activeDiagnostics.exports.video_exports_count})`,
                          path:
                            activeDiagnostics.exports.video_exports.length > 0
                              ? `exports/${activeDiagnostics.exports.video_exports[0]}`
                              : null,
                        },
                      ].map((exp) =>
                        exp.path && activeSlug ? (
                          <a
                            key={exp.label}
                            href={projectFileUrl(
                              activeSlug,
                              exp.path,
                              activeProject?.updated_at
                                ? Date.parse(activeProject.updated_at) || undefined
                                : undefined
                            )}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="px-2 py-0.5 rounded border bg-emerald-500/15 border-emerald-400/40 text-emerald-300 hover:bg-emerald-500/25 inline-flex items-center gap-1"
                          >
                            <span>{exp.label}</span>
                            <ExternalLink className="w-2.5 h-2.5" aria-hidden="true" />
                          </a>
                        ) : (
                          <span
                            key={exp.label}
                            className="px-2 py-0.5 rounded border bg-[#0B0C0F] border-white/[0.08] text-[#6B7280]"
                          >
                            {exp.label}
                          </span>
                        )
                      )}
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>

        {/* Tab 3: Live SSE Stream & Active Background Jobs */}
        <div
          role="tabpanel"
          aria-labelledby={`${tabIdPrefix}-tab-live`}
          hidden={activeTab !== "live"}
          data-testid="cockpit-live-panel"
          className={activeTab === "live" ? "flex-1 min-h-0 overflow-y-auto p-3 space-y-3" : ""}
        >
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2 text-xs">
              <span
                className={`w-2.5 h-2.5 rounded-full ${
                  sseConnected ? "bg-emerald-400 animate-pulse" : "bg-[#6B7280]"
                }`}
                aria-hidden="true"
              />
              <span className="font-medium text-[#E6E8EC]">
                {sseConnected ? "Live SSE Connected" : "SSE Disconnected"}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              {activeProject && (
                <button
                  type="button"
                  data-testid="cockpit-live-refresh-jobs"
                  disabled={diagLoading}
                  onClick={() => void loadDiagnostics()}
                  className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                >
                  <RefreshCw
                    className={`w-3 h-3 ${diagLoading ? "animate-spin" : ""}`}
                    aria-hidden="true"
                  />
                  <span>Sync Jobs</span>
                </button>
              )}
              {onClearLiveEvents && liveEvents.length > 0 && (
                <button
                  type="button"
                  data-testid="cockpit-live-clear"
                  onClick={onClearLiveEvents}
                  className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#E5484D]/20 border border-white/[0.08] text-xs text-[#E5484D] cursor-pointer"
                >
                  Clear Feed
                </button>
              )}
            </div>
          </div>

          {diagError && (
            <div role="alert" className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {diagError}
            </div>
          )}

          {/* Active & Recent Background Jobs */}
          <div
            data-testid="cockpit-active-jobs"
            className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2.5 space-y-2"
          >
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
              Background &amp; MCP Jobs ({activeDiagnostics?.active_jobs?.length ?? 0})
            </h3>
            {!activeDiagnostics?.active_jobs?.length ? (
              <p className="text-[11px] text-[#8C93A3]">No active or recent background jobs.</p>
            ) : (
              <ul className="space-y-2">
                {activeDiagnostics.active_jobs.map((job) => (
                  <li
                    key={job.job_id}
                    className="p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] space-y-1 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="px-1.5 py-0.2 rounded bg-[#181B22] font-mono text-[10px] text-[#00CEC9]">
                          {job.kind}
                        </span>
                        <span
                          className={`font-mono text-[10px] uppercase ${
                            job.status === "running"
                              ? "text-amber-300"
                              : job.status === "completed"
                              ? "text-emerald-300"
                              : "text-[#E5484D]"
                          }`}
                        >
                          {job.status}
                        </span>
                        {typeof job.elapsed_s === "number" && (
                          <span className="font-mono text-[10px] text-[#8C93A3]">
                            {job.elapsed_s.toFixed(1)}s
                          </span>
                        )}
                      </div>
                      {job.status === "running" && (
                        <button
                          type="button"
                          disabled={cancellingJobId === job.job_id}
                          onClick={async () => {
                            setCancellingJobId(job.job_id);
                            setDiagError(null);
                            try {
                              await cancelBackgroundJob(job.job_id);
                              await loadDiagnostics();
                            } catch (err) {
                              setDiagError(
                                err instanceof Error ? err.message : "Failed to cancel background job"
                              );
                            } finally {
                              setCancellingJobId(null);
                            }
                          }}
                          className="min-h-[26px] px-2 rounded bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/45 text-[10px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                        >
                          <Square className="w-2.5 h-2.5" aria-hidden="true" />
                          <span>Cancel</span>
                        </button>
                      )}
                    </div>
                    {job.status === "running" && (
                      <progress
                        className="studio-progress w-full h-1.5"
                        max={100}
                        value={
                          typeof job.progress_pct === "number" && job.progress_pct > 0
                            ? job.progress_pct
                            : undefined
                        }
                      />
                    )}
                    {(job.detail || job.stage || job.error) && (
                      <div className="text-[10px] text-[#A6ADBC] truncate">
                        {job.error || job.detail || job.stage}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Live SSE Feed */}
          <div data-testid="cockpit-live-events" className="space-y-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
              Real-Time SSE Event Feed ({liveEvents.length})
            </h3>
            {liveEvents.length === 0 ? (
              <div className="py-8 text-center text-xs text-[#8C93A3] rounded-xl bg-[#181B22]/50 border border-white/[0.06]">
                Listening for live renders, critic scores, exports, and agent tool calls...
              </div>
            ) : (
              liveEvents.map((ev) => {
                const chips = summarizeChips(ev.data);
                return (
                  <div
                    key={ev.id}
                    data-testid="cockpit-live-event-row"
                    className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2 space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] font-mono text-[10px] font-semibold text-[#00CEC9]">
                        {ev.event}
                      </span>
                      <span className="text-[10px] font-mono text-[#8C93A3]">
                        {formatEventTime(ev.ts)}
                      </span>
                    </div>
                    {chips.length > 0 && (
                      <div className="flex flex-wrap gap-1">
                        {chips.map((c, idx) => (
                          <span
                            key={idx}
                            className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                              c.warn
                                ? "bg-[#E5484D]/20 text-[#E5484D] border border-[#E5484D]/40"
                                : "bg-[#0B0C0F] text-[#E6E8EC] border border-white/[0.06]"
                            }`}
                          >
                            {c.label}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

import { useState, type FormEvent } from "react";
import {
  ArrowRight,
  BookMarked,
  CheckCircle2,
  Clapperboard,
  FileWarning,
  Layers,
  MapPin,
  Pause,
  Play,
  Plus,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type {
  ChapterProductionJob,
  ChapterStartRequest,
  CloneNextChapterRequest,
  EngineEntry,
  LocationProfile,
  PageCriticReport,
  ProjectState,
  ScriptLintReport,
} from "../types/api";
import {
  approveChapterGreenlight,
  cancelChapterProduction,
  cloneNextChapter,
  deleteLocation,
  generateLocationSheet,
  isApprovalRequiredResponse,
  lintProjectScript,
  pauseChapterProduction,
  projectFileUrl,
  resumeChapterProduction,
  startChapterProduction,
  upsertLocation,
} from "../api/client";

type ChapterTab = "queue" | "outline" | "locations";

interface ChapterStudioModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  engines: EngineEntry[];
  chapterJob: ChapterProductionJob | null;
  cacheBust: number;
  onChapterJobChange: (job: ChapterProductionJob | null) => void;
  onProjectUpdated: (proj: ProjectState) => void;
  onProjectCloned?: (project: ProjectState) => void;
  onOpenEngineApproval?: (engineId?: string | null) => void;
  onToast: (kind: "info" | "success" | "warning" | "error", message: string) => void;
}

function statusPillClasses(status: string | undefined): string {
  switch (status) {
    case "running":
      return "bg-emerald-500/20 border-emerald-500/40 text-emerald-200";
    case "paused_approval":
      return "bg-amber-500/20 border-amber-400/50 text-amber-200";
    case "paused_greenlight":
      return "bg-teal-500/20 border-teal-400/50 text-teal-200";
    case "paused":
      return "bg-sky-500/20 border-sky-400/40 text-sky-200";
    case "completed":
      return "bg-[#00CEC9]/20 border-[#00CEC9]/40 text-[#00CEC9]";
    case "failed":
      return "bg-[#E5484D]/20 border-[#E5484D]/50 text-[#E5484D]";
    default:
      return "bg-white/[0.06] border-white/[0.12] text-[#8C93A3]";
  }
}

export function ChapterStudioModal({
  open,
  onClose,
  project,
  engines,
  chapterJob,
  cacheBust,
  onChapterJobChange,
  onProjectUpdated,
  onProjectCloned,
  onOpenEngineApproval,
  onToast,
}: ChapterStudioModalProps) {
  const [tab, setTab] = useState<ChapterTab>("queue");
  const [routingMode, setRoutingMode] = useState<"hybrid" | "project_default">("hybrid");
  const [selectedEngineId, setSelectedEngineId] = useState<string>("");
  const [castSheetModel, setCastSheetModel] = useState<string>("");
  const [greenlightCheckpoint, setGreenlightCheckpoint] = useState(false);
  const [pipelineMode, setPipelineMode] = useState<"overlapped" | "sequential">("overlapped");
  const [autoCleanScript, setAutoCleanScript] = useState(true);
  const [strictLint, setStrictLint] = useState(false);
  const [runWritersRoom, setRunWritersRoom] = useState(false);
  const [runQa, setRunQa] = useState(true);
  const [runAudio, setRunAudio] = useState(true);
  const [exportPdf, setExportPdf] = useState(true);
  const [forceRerender, setForceRerender] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [lintReport, setLintReport] = useState<ScriptLintReport | null>(null);

  const [nextTitle, setNextTitle] = useState("");
  const [nextSlug, setNextSlug] = useState("");
  const [nextPageCount, setNextPageCount] = useState<number>(() =>
    Math.max(1, project.pages.length || 4)
  );
  const [nextIncludeCovers, setNextIncludeCovers] = useState(false);
  const [nextCarryStates, setNextCarryStates] = useState(true);

  const [locId, setLocId] = useState("");
  const [locName, setLocName] = useState("");
  const [locDesc, setLocDesc] = useState("");
  const [locMood, setLocMood] = useState("");
  const [locStyle, setLocStyle] = useState("");
  const [busyLocId, setBusyLocId] = useState<string | null>(null);

  if (!open) return null;

  const locations = Object.values(project.locations ?? {});
  const outline = project.chapter_outline ?? [];
  const continuity = project.continuity;
  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const isRunning = chapterJob?.status === "running";
  const isPausedGreenlight = chapterJob?.status === "paused_greenlight";
  const isPaused =
    chapterJob?.status === "paused" ||
    chapterJob?.status === "paused_approval" ||
    chapterJob?.status === "failed";
  const pct =
    chapterJob && chapterJob.total_steps > 0
      ? Math.min(100, Math.round((chapterJob.completed_steps / chapterJob.total_steps) * 100))
      : 0;
  const criticEntries = Object.entries(chapterJob?.page_critic_reports ?? {})
    .map(([pageNum, report]) => ({
      pageNumber: Number(pageNum),
      report: report as PageCriticReport,
    }))
    .sort((a, b) => a.pageNumber - b.pageNumber);
  const criticPassedCount = criticEntries.filter((entry) => entry.report.passed).length;

  const handleStart = async () => {
    setBusyAction("start");
    try {
      const payload: ChapterStartRequest = {
        routing_mode: routingMode,
        engine_id: selectedEngineId || undefined,
        cast_sheet_model: castSheetModel || undefined,
        greenlight_checkpoint: greenlightCheckpoint,
        pipeline_mode: pipelineMode,
        auto_clean_script: autoCleanScript,
        strict_lint: strictLint,
        run_writers_room: runWritersRoom,
        run_qa: runQa,
        max_autofix_per_slot: 1,
        run_audio: runAudio,
        export_pdf: exportPdf,
        force_rerender: forceRerender,
      };
      const job = await startChapterProduction(project.slug, payload);
      onChapterJobChange(job);
      onToast("success", "Chapter production queue started");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to start chapter job");
    } finally {
      setBusyAction(null);
    }
  };

  const handleApproveGreenlight = async () => {
    setBusyAction("greenlight");
    try {
      const res = await approveChapterGreenlight(project.slug);
      onChapterJobChange(res.job);
      onToast("success", "Greenlight approved — continuing chapter production");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to approve greenlight");
    } finally {
      setBusyAction(null);
    }
  };

  const handleLintScript = async () => {
    setBusyAction("lint");
    try {
      const res = await lintProjectScript(project.slug, {
        auto_clean: autoCleanScript,
        strict: false,
      });
      setLintReport(res.report);
      if (res.project) {
        onProjectUpdated(res.project);
      }
      if (res.report.blocking_count > 0) {
        onToast(
          "warning",
          `Script lint found ${res.report.blocking_count} blocking issue(s)`
        );
      } else if (res.report.auto_cleaned_count > 0) {
        onToast(
          "success",
          `Script lint auto-cleaned ${res.report.auto_cleaned_count} item(s)`
        );
      } else {
        onToast("success", "Script lint passed cleanly");
      }
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to lint project script");
    } finally {
      setBusyAction(null);
    }
  };

  const handleStartNextChapter = async (e?: FormEvent) => {
    if (e) e.preventDefault();
    setBusyAction("clone");
    try {
      const payload: CloneNextChapterRequest = {
        ...(nextTitle.trim() ? { title: nextTitle.trim() } : {}),
        ...(nextSlug.trim() ? { new_slug: nextSlug.trim() } : {}),
        page_count: Math.max(1, Math.min(64, Number(nextPageCount) || 4)),
        include_covers: nextIncludeCovers,
        carry_character_states: nextCarryStates,
      };
      const res = await cloneNextChapter(project.slug, payload);
      if (onProjectCloned) {
        onProjectCloned(res.project);
      } else {
        onProjectUpdated(res.project);
      }
      setNextTitle("");
      setNextSlug("");
      onToast("success", `Started ${res.project.title} (${res.project.issue_badge})`);
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to start next chapter");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePause = async () => {
    setBusyAction("pause");
    try {
      const job = await pauseChapterProduction(project.slug);
      onChapterJobChange(job);
      onToast("info", "Pause requested after active step");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to pause chapter job");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResume = async () => {
    setBusyAction("resume");
    try {
      const job = await resumeChapterProduction(project.slug);
      onChapterJobChange(job);
      onToast("success", "Resumed chapter production from checkpoint");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to resume chapter job");
    } finally {
      setBusyAction(null);
    }
  };

  const handleCancel = async () => {
    setBusyAction("cancel");
    try {
      const job = await cancelChapterProduction(project.slug);
      onChapterJobChange(job);
      onToast("warning", "Cancelled chapter production job");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to cancel chapter job");
    } finally {
      setBusyAction(null);
    }
  };

  const handleAddLocation = async () => {
    if (!locName.trim()) {
      onToast("warning", "Location name is required");
      return;
    }
    setBusyLocId("__new__");
    try {
      const updated = await upsertLocation(project.slug, {
        ...(locId.trim() ? { id: locId.trim() } : {}),
        name: locName.trim(),
        visual_description: locDesc.trim(),
        lighting_mood: locMood.trim(),
        art_style: locStyle.trim(),
      });
      onProjectUpdated(updated);
      setLocId("");
      setLocName("");
      setLocDesc("");
      setLocMood("");
      setLocStyle("");
      onToast("success", "Saved Location Bible entry");
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to save location");
    } finally {
      setBusyLocId(null);
    }
  };

  const handleDeleteLocation = async (id: string) => {
    setBusyLocId(id);
    try {
      const updated = await deleteLocation(project.slug, id);
      onProjectUpdated(updated);
      onToast("info", `Deleted location ${id}`);
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to delete location");
    } finally {
      setBusyLocId(null);
    }
  };

  const handleGeneratePlate = async (loc: LocationProfile) => {
    setBusyLocId(loc.id);
    try {
      const res = await generateLocationSheet(project.slug, loc.id, {
        engine_id: selectedEngineId || undefined,
      });
      if (isApprovalRequiredResponse(res.status, res.data)) {
        onToast("warning", res.data.error || "Engine requires human approval");
        onOpenEngineApproval?.(res.data.engine_id);
        return;
      }
      if ("project" in res.data && res.data.project) {
        onProjectUpdated(res.data.project);
      }
      onToast("success", `Generated establishing plate for ${loc.name}`);
    } catch (err) {
      onToast("error", err instanceof Error ? err.message : "Failed to render location plate");
    } finally {
      setBusyLocId(null);
    }
  };

  return (
    <div
      data-testid="chapter-studio-modal"
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
    >
      <div className="w-full max-w-4xl max-h-[88vh] bg-[#0F1117] border border-white/[0.1] rounded-2xl shadow-2xl flex flex-col overflow-hidden text-[#E6E8EC]">
        <div className="px-5 py-3.5 border-b border-white/[0.08] flex items-center justify-between bg-[#141720]">
          <div className="flex items-center gap-2.5">
            <Clapperboard className="w-5 h-5 text-[#E5484D]" />
            <div>
              <h2 className="text-sm font-semibold tracking-tight">
                PanelPress Chapters — Longform Production
              </h2>
              <p className="text-[11px] text-[#8C93A3]">
                {project.pages.length} page(s) · {outline.length} scene beat(s) · {locations.length} location(s)
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close Chapters Modal"
            onClick={onClose}
            className="p-1.5 rounded-lg text-[#8C93A3] hover:text-white hover:bg-white/[0.06] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-5 pt-2.5 border-b border-white/[0.08] flex items-center gap-2 bg-[#12151D]">
          <button
            type="button"
            data-testid="chapter-tab-queue"
            onClick={() => setTab("queue")}
            className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors flex items-center gap-1.5 cursor-pointer ${
              tab === "queue"
                ? "border-[#E5484D] text-white"
                : "border-transparent text-[#8C93A3] hover:text-white"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Production Queue</span>
          </button>
          <button
            type="button"
            data-testid="chapter-tab-outline"
            onClick={() => setTab("outline")}
            className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors flex items-center gap-1.5 cursor-pointer ${
              tab === "outline"
                ? "border-[#E5484D] text-white"
                : "border-transparent text-[#8C93A3] hover:text-white"
            }`}
          >
            <BookMarked className="w-3.5 h-3.5" />
            <span>Outline & Continuity ({outline.length})</span>
          </button>
          <button
            type="button"
            data-testid="chapter-tab-locations"
            onClick={() => setTab("locations")}
            className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors flex items-center gap-1.5 cursor-pointer ${
              tab === "locations"
                ? "border-[#E5484D] text-white"
                : "border-transparent text-[#8C93A3] hover:text-white"
            }`}
          >
            <MapPin className="w-3.5 h-3.5" />
            <span>Location Bible ({locations.length})</span>
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 space-y-4">
          {tab === "queue" && (
            <div className="space-y-4">
              {chapterJob && (
                <div
                  data-testid="chapter-job-status-card"
                  className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase ${statusPillClasses(chapterJob.status)}`}
                      >
                        {chapterJob.status}
                      </span>
                      <span className="text-xs font-mono text-[#8C93A3]">
                        stage: {chapterJob.stage}
                      </span>
                      {chapterJob.current_model && (
                        <span className="text-[11px] font-mono text-[#00CEC9]">
                          {chapterJob.current_model}
                        </span>
                      )}
                    </div>
                    <span className="text-xs font-mono text-[#E6E8EC]">
                      {chapterJob.completed_steps} / {Math.max(1, chapterJob.total_steps)} ({pct}%)
                    </span>
                  </div>

                  <div className="w-full h-2 rounded-full bg-white/[0.06] overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-[#E5484D] to-[#00CEC9] transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>

                  <p className="text-xs text-[#C5CBD6]">
                    {chapterJob.current_message || "Ready."}
                  </p>

                  <div className="flex flex-wrap gap-3 text-[11px] text-[#8C93A3] font-mono">
                    <span>Rendered: {chapterJob.completed_slots.length}</span>
                    <span>QA Audited: {chapterJob.qa_audited_slots.length}</span>
                    <span>Autofixed: {chapterJob.qa_autofixed_slots.length}</span>
                    {typeof chapterJob.pipelined_qa_count === "number" && (
                      <span data-testid="chapter-pipelined-qa-count">
                        Pipelined QA: {chapterJob.pipelined_qa_count}
                      </span>
                    )}
                    {typeof chapterJob.hot_vram_autofix_count === "number" && (
                      <span data-testid="chapter-hot-vram-autofix-count">
                        Hot-VRAM Autofix: {chapterJob.hot_vram_autofix_count}
                      </span>
                    )}
                    {typeof chapterJob.pipelined_tts_count === "number" && (
                      <span data-testid="chapter-pipelined-tts-count">
                        Pipelined TTS: {chapterJob.pipelined_tts_count}
                      </span>
                    )}
                  </div>

                  {isPausedGreenlight && (
                    <div
                      data-testid="chapter-greenlight-banner"
                      className="p-3 rounded-lg bg-teal-500/15 border border-teal-400/45 flex flex-wrap items-center justify-between gap-3"
                    >
                      <div className="space-y-1 text-xs text-teal-100">
                        <div className="font-semibold flex items-center gap-1.5">
                          <CheckCircle2 className="w-4 h-4 text-teal-300 shrink-0" />
                          <span>Greenlight Checkpoint</span>
                        </div>
                        <p className="text-[11px] text-teal-100/90">
                          {chapterJob.paused_reason ||
                            "Review generated cast sheets, location plates, and Page 1 cover before rendering remaining pages."}
                        </p>
                      </div>
                      <button
                        type="button"
                        data-testid="approve-greenlight-btn"
                        disabled={Boolean(busyAction)}
                        onClick={() => void handleApproveGreenlight()}
                        className="px-3 py-1.5 rounded-md bg-teal-500/25 hover:bg-teal-500/35 border border-teal-400/60 text-xs font-semibold text-teal-100 cursor-pointer disabled:opacity-50"
                      >
                        {busyAction === "greenlight"
                          ? "Approving..."
                          : "Approve Greenlight & Continue"}
                      </button>
                    </div>
                  )}

                  {chapterJob.status === "paused_approval" && (
                    <div
                      data-testid="chapter-approval-banner"
                      className="p-3 rounded-lg bg-amber-500/15 border border-amber-400/40 flex flex-wrap items-center justify-between gap-2"
                    >
                      <div className="flex items-center gap-2 text-xs text-amber-200">
                        <ShieldAlert className="w-4 h-4 shrink-0" />
                        <span>
                          {chapterJob.paused_reason || "Engine approval required to continue."}
                        </span>
                      </div>
                      {onOpenEngineApproval && (
                        <button
                          type="button"
                          onClick={() => onOpenEngineApproval(chapterJob.paused_engine_id)}
                          className="px-2.5 py-1 rounded-md bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/60 text-[11px] font-medium text-amber-100 cursor-pointer"
                        >
                          Open Engine Approval
                        </button>
                      )}
                    </div>
                  )}

                  {chapterJob.error && (
                    <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/40 text-xs text-[#F3999C]">
                      {chapterJob.error}
                    </div>
                  )}

                  {chapterJob.lint_warnings && chapterJob.lint_warnings.length > 0 && (
                    <div
                      data-testid="chapter-lint-warnings"
                      className="p-2.5 rounded-lg bg-amber-500/10 border border-amber-400/35 space-y-1"
                    >
                      <div className="text-[11px] font-medium text-amber-200">
                        Script Lint Warnings ({chapterJob.lint_warnings.length})
                      </div>
                      <ul className="text-[11px] text-amber-100/90 list-disc pl-4 space-y-0.5 max-h-24 overflow-y-auto">
                        {chapterJob.lint_warnings.map((w, idx) => (
                          <li key={idx}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {criticEntries.length > 0 && (
                    <div
                      data-testid="chapter-page-critic-summary"
                      className="p-2.5 rounded-lg bg-white/[0.03] border border-white/[0.08] space-y-1.5"
                    >
                      <div className="text-[11px] font-medium text-[#C5CBD6] flex items-center gap-1.5">
                        <ShieldCheck className="w-3.5 h-3.5 text-[#00CEC9]" />
                        <span>
                          Page Critic Reports ({criticPassedCount}/{criticEntries.length} passed)
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {criticEntries.map(({ pageNumber, report }) => (
                          <span
                            key={pageNumber}
                            title={report.notes || report.issues.map((i) => i.message).join("; ")}
                            className={`px-2 py-0.5 rounded border text-[10px] font-mono ${
                              report.passed
                                ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-200"
                                : "bg-amber-500/15 border-amber-400/40 text-amber-200"
                            }`}
                          >
                            P{pageNumber}: {report.passed ? "PASS" : "FLAG"} ({report.score}/100)
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {chapterJob.qa_warnings.length > 0 && (
                    <div className="p-2.5 rounded-lg bg-white/[0.03] border border-white/[0.08] space-y-1">
                      <div className="text-[11px] font-medium text-[#8C93A3]">
                        Queue Notices ({chapterJob.qa_warnings.length})
                      </div>
                      <ul className="text-[11px] text-[#8C93A3] list-disc pl-4 space-y-0.5 max-h-24 overflow-y-auto">
                        {chapterJob.qa_warnings.map((w, idx) => (
                          <li key={idx}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              <div className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-3">
                <div className="text-xs font-semibold text-white">
                  Queue Configuration
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <label className="space-y-1 text-xs">
                    <span className="text-[#8C93A3]">Model Routing</span>
                    <select
                      value={routingMode}
                      disabled={isRunning}
                      onChange={(e) =>
                        setRoutingMode(e.target.value as "hybrid" | "project_default")
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                    >
                      <option value="hybrid">
                        Hybrid Auto-Routing (Cover=Qwen2.1, Two-Shot=FLUX.3, Dialogue=Turbo)
                      </option>
                      <option value="project_default">Project Default Checkpoint Only</option>
                    </select>
                  </label>
                  <label className="space-y-1 text-xs">
                    <span className="text-[#8C93A3]">Target Engine</span>
                    <select
                      value={selectedEngineId}
                      disabled={isRunning}
                      onChange={(e) => setSelectedEngineId(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                    >
                      <option value="">
                        Project Default ({project.default_image_engine_id || "auto"})
                      </option>
                      {imageEngines.map((eng) => (
                        <option key={eng.id} value={eng.id}>
                          {eng.name} ({eng.id})
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="space-y-1 text-xs">
                    <span className="text-[#8C93A3]">Cast Sheet Model</span>
                    <select
                      data-testid="chapter-cast-sheet-model-select"
                      value={castSheetModel}
                      disabled={isRunning}
                      onChange={(e) => setCastSheetModel(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                    >
                      <option value="">Engine / Routing Default</option>
                      <option value="qwen_image_2.1_q8p.ckpt">
                        Qwen 2.1 Cast Sheet (qwen_image_2.1_q8p.ckpt)
                      </option>
                    </select>
                  </label>
                  <label className="space-y-1 text-xs">
                    <span className="text-[#8C93A3]">Pipeline Execution</span>
                    <select
                      data-testid="chapter-pipeline-mode-select"
                      value={pipelineMode}
                      disabled={isRunning}
                      onChange={(e) =>
                        setPipelineMode(e.target.value as "overlapped" | "sequential")
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                    >
                      <option value="overlapped">
                        Overlapped (Primary GPU Render + Async NPU QA/TTS)
                      </option>
                      <option value="sequential">Sequential (Step-by-Step)</option>
                    </select>
                  </label>
                </div>

                <div className="flex flex-wrap gap-4 text-xs text-[#C5CBD6]">
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={runQa}
                      disabled={isRunning}
                      onChange={(e) => setRunQa(e.target.checked)}
                    />
                    <span>Visual Quality Check + Auto-Repair</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={runAudio}
                      disabled={isRunning}
                      onChange={(e) => setRunAudio(e.target.checked)}
                    />
                    <span>Pre-synthesize Play Comic Audio</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={exportPdf}
                      disabled={isRunning}
                      onChange={(e) => setExportPdf(e.target.checked)}
                    />
                    <span>Export Print-Ready PDF</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={forceRerender}
                      disabled={isRunning}
                      onChange={(e) => setForceRerender(e.target.checked)}
                    />
                    <span>Re-render Existing Panels</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="chapter-greenlight-toggle"
                      checked={greenlightCheckpoint}
                      disabled={isRunning}
                      onChange={(e) => setGreenlightCheckpoint(e.target.checked)}
                    />
                    <span>Greenlight Checkpoint (Pause after Cast/Locations + Page 1)</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="chapter-auto-clean-toggle"
                      checked={autoCleanScript}
                      disabled={isRunning}
                      onChange={(e) => setAutoCleanScript(e.target.checked)}
                    />
                    <span>Auto-Clean Script</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="chapter-strict-lint-toggle"
                      checked={strictLint}
                      disabled={isRunning}
                      onChange={(e) => setStrictLint(e.target.checked)}
                    />
                    <span>Strict Lint Gate</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="chapter-writers-room-toggle"
                      checked={runWritersRoom}
                      disabled={isRunning}
                      onChange={(e) => setRunWritersRoom(e.target.checked)}
                    />
                    <span>4-Pass Writers&apos; Room Polish (Spine + Subtext + Cold-Reader)</span>
                  </label>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-1">
                  {!isRunning && (
                    <button
                      type="button"
                      data-testid="chapter-start-btn"
                      disabled={Boolean(busyAction)}
                      onClick={() => void handleStart()}
                      className="px-3.5 py-2 rounded-lg bg-[#E5484D] hover:bg-[#d13b40] text-xs font-semibold text-white flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Play className="w-3.5 h-3.5 fill-current" />
                      <span>
                        {busyAction === "start" ? "Starting..." : "Start Chapter Production"}
                      </span>
                    </button>
                  )}

                  {isPaused && (
                    <button
                      type="button"
                      data-testid="chapter-resume-btn"
                      disabled={Boolean(busyAction)}
                      onClick={() => void handleResume()}
                      className="px-3.5 py-2 rounded-lg bg-[#00CEC9]/20 hover:bg-[#00CEC9]/30 border border-[#00CEC9]/50 text-xs font-semibold text-[#00CEC9] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Play className="w-3.5 h-3.5" />
                      <span>{busyAction === "resume" ? "Resuming..." : "Resume Checkpoint"}</span>
                    </button>
                  )}

                  {isRunning && (
                    <button
                      type="button"
                      data-testid="chapter-pause-btn"
                      disabled={Boolean(busyAction)}
                      onClick={() => void handlePause()}
                      className="px-3.5 py-2 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/50 text-xs font-semibold text-sky-200 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Pause className="w-3.5 h-3.5" />
                      <span>{busyAction === "pause" ? "Pausing..." : "Pause"}</span>
                    </button>
                  )}

                  {(isRunning || isPaused || isPausedGreenlight) && (
                    <button
                      type="button"
                      data-testid="chapter-cancel-btn"
                      disabled={Boolean(busyAction)}
                      onClick={() => void handleCancel()}
                      className="px-3 py-2 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] border border-white/[0.12] text-xs font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <Square className="w-3.5 h-3.5" />
                      <span>Cancel</span>
                    </button>
                  )}

                  <button
                    type="button"
                    data-testid="chapter-lint-btn"
                    disabled={Boolean(busyAction)}
                    onClick={() => void handleLintScript()}
                    className="px-3 py-2 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] border border-white/[0.12] text-xs font-medium text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <FileWarning className="w-3.5 h-3.5 text-amber-300" />
                    <span>{busyAction === "lint" ? "Linting..." : "Lint Script"}</span>
                  </button>
                </div>

                {lintReport && (
                  <div
                    data-testid="chapter-script-lint-report"
                    className={`p-3 rounded-lg border space-y-2 text-xs ${
                      lintReport.blocking_count > 0
                        ? "bg-[#E5484D]/10 border-[#E5484D]/40 text-[#F3999C]"
                        : lintReport.warning_count > 0
                          ? "bg-amber-500/10 border-amber-400/40 text-amber-100"
                          : "bg-emerald-500/10 border-emerald-500/35 text-emerald-100"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                      <span>
                        Lint: {lintReport.passed ? "PASSED" : "BLOCKED"} · Cleaned:{" "}
                        {lintReport.auto_cleaned_count} · Warnings: {lintReport.warning_count} ·
                        Blocking: {lintReport.blocking_count}
                      </span>
                    </div>
                    {lintReport.issues.length > 0 && (
                      <ul className="space-y-1 text-[11px] list-disc pl-4 max-h-28 overflow-y-auto">
                        {lintReport.issues.map((issue, idx) => (
                          <li key={idx}>
                            <span className="font-mono uppercase">[{issue.severity}]</span>{" "}
                            <span className="font-mono">{issue.location}</span>: {issue.message}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>

              <form
                data-testid="start-next-chapter-form"
                onSubmit={(e) => void handleStartNextChapter(e)}
                className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-white">
                      Series Continuity — Start Next Chapter
                    </div>
                    <p className="text-[11px] text-[#8C93A3]">
                      Copy character sheets, locations, outfits, and story continuity into Chapter {(project.series_chapter_number ?? 1) + 1}.
                    </p>
                  </div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                  <input
                    type="text"
                    data-testid="next-chapter-title-input"
                    placeholder={`Title (default: ${project.title} Ch ${(project.series_chapter_number ?? 1) + 1})`}
                    value={nextTitle}
                    onChange={(e) => setNextTitle(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                  />
                  <input
                    type="text"
                    data-testid="next-chapter-slug-input"
                    placeholder="New slug (optional, auto-incremented)"
                    value={nextSlug}
                    onChange={(e) => setNextSlug(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                  />
                  <input
                    type="number"
                    min={1}
                    max={64}
                    data-testid="next-chapter-pages-input"
                    value={nextPageCount}
                    onChange={(e) => setNextPageCount(Math.max(1, Number(e.target.value) || 1))}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs text-[#E6E8EC]"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap gap-4 text-xs text-[#C5CBD6]">
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        data-testid="next-chapter-carry-states-toggle"
                        checked={nextCarryStates}
                        onChange={(e) => setNextCarryStates(e.target.checked)}
                      />
                      <span>Carry Character States &amp; Wardrobe Updates</span>
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={nextIncludeCovers}
                        onChange={(e) => setNextIncludeCovers(e.target.checked)}
                      />
                      <span>Include Front/Back Covers</span>
                    </label>
                  </div>
                  <button
                    type="submit"
                    data-testid="start-next-chapter-btn"
                    disabled={Boolean(busyAction)}
                    className="px-3.5 py-2 rounded-lg bg-[#00CEC9]/20 hover:bg-[#00CEC9]/30 border border-[#00CEC9]/50 text-xs font-semibold text-[#00CEC9] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                  >
                    <ArrowRight className="w-3.5 h-3.5" />
                    <span>
                      {busyAction === "clone" ? "Cloning..." : "Start Next Chapter"}
                    </span>
                  </button>
                </div>
              </form>
            </div>
          )}

          {tab === "outline" && (
            <div className="space-y-4">
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#8C93A3]">
                  Act & Scene Outline ({outline.length})
                </h3>
                {outline.length === 0 ? (
                  <div className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] text-xs text-[#8C93A3]">
                    No scene outline yet. Ask the AI Assistant to outline your chapters.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {outline.map((sc) => (
                      <div
                        key={sc.scene_id}
                        className="p-3.5 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-1.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="px-2 py-0.5 rounded bg-[#E5484D]/20 text-[#F3999C] text-[10px] font-mono">
                              ACT {sc.act} · P{sc.page_start}-P{sc.page_end}
                            </span>
                            <span className="text-xs font-semibold text-white">{sc.title}</span>
                          </div>
                          <span className="text-[10px] font-mono text-[#00CEC9]">
                            {sc.pacing_mode}
                            {sc.location_id ? ` · @${sc.location_id}` : ""}
                          </span>
                        </div>
                        {sc.dramatic_goal && (
                          <p className="text-xs text-[#C5CBD6]">{sc.dramatic_goal}</p>
                        )}
                        {sc.character_ids.length > 0 && (
                          <div className="text-[11px] font-mono text-[#8C93A3]">
                            Cast: {sc.character_ids.join(", ")}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#8C93A3]">
                  Rolling Continuity Ledger
                </h3>
                <div className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2 text-xs">
                  <div className="flex flex-wrap gap-3 text-[#C5CBD6]">
                    <span>
                      <strong>Time:</strong> {continuity?.current_time_of_day || "-"}
                    </span>
                    <span>
                      <strong>Weather:</strong> {continuity?.weather || "-"}
                    </span>
                    <span>
                      <strong>Location:</strong> {continuity?.active_location_id || "-"}
                    </span>
                    <span>
                      <strong>Updated Page:</strong> {continuity?.last_updated_page ?? 1}
                    </span>
                  </div>
                  {continuity && Object.keys(continuity.character_states).length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[11px] text-[#8C93A3]">Character States:</div>
                      <ul className="space-y-0.5 text-[11px] font-mono text-[#C5CBD6]">
                        {Object.entries(continuity.character_states).map(([cid, st]) => (
                          <li key={cid}>
                            {cid}: {st}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {continuity && continuity.plot_facts.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[11px] text-[#8C93A3]">Plot Facts:</div>
                      <ul className="list-disc pl-4 space-y-0.5 text-[11px] text-[#C5CBD6]">
                        {continuity.plot_facts.map((fact, idx) => (
                          <li key={idx}>{fact}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {tab === "locations" && (
            <div className="space-y-4">
              {locations.length === 0 ? (
                <div className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] text-xs text-[#8C93A3]">
                  No locations yet. Add recurring locations here or ask the AI Assistant to create them.
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {locations.map((loc) => {
                    const thumb = loc.sheet_paths?.[0]
                      ? projectFileUrl(project.slug, loc.sheet_paths[0], cacheBust)
                      : "";
                    return (
                      <div
                        key={loc.id}
                        className="p-3.5 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2.5"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="text-xs font-semibold text-white">{loc.name}</div>
                            <div className="text-[10px] font-mono text-[#8C93A3]">{loc.id}</div>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={busyLocId === loc.id}
                              onClick={() => void handleGeneratePlate(loc)}
                              className="px-2 py-1 rounded bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/40 text-[10px] font-medium text-[#00CEC9] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                            >
                              <Sparkles className="w-3 h-3" />
                              <span>{busyLocId === loc.id ? "Rendering..." : "Generate Image"}</span>
                            </button>
                            <button
                              type="button"
                              aria-label={`Delete ${loc.name}`}
                              disabled={busyLocId === loc.id}
                              onClick={() => void handleDeleteLocation(loc.id)}
                              className="p-1 rounded text-[#8C93A3] hover:text-[#E5484D] hover:bg-white/[0.05] cursor-pointer disabled:opacity-50"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>

                        {thumb && (
                          <img
                            src={thumb}
                            alt={`${loc.name} establishing plate`}
                            className="w-full h-28 object-cover rounded-lg border border-white/[0.08]"
                          />
                        )}

                        {loc.visual_description && (
                          <p className="text-[11px] text-[#C5CBD6]">{loc.visual_description}</p>
                        )}
                        {loc.lighting_mood && (
                          <p className="text-[10px] font-mono text-[#8C93A3]">
                            Mood: {loc.lighting_mood}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              <div className="p-4 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-3">
                <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                  <Plus className="w-3.5 h-3.5 text-[#E5484D]" />
                  <span>Add / Update Location</span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <input
                    type="text"
                    placeholder="Location ID (optional, e.g. koi_pawn_shop)"
                    value={locId}
                    onChange={(e) => setLocId(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs"
                  />
                  <input
                    type="text"
                    placeholder="Name (e.g. Koi Noodle & Pawn)"
                    value={locName}
                    onChange={(e) => setLocName(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs"
                  />
                  <input
                    type="text"
                    placeholder="Lighting mood (e.g. cyan & magenta neon rain)"
                    value={locMood}
                    onChange={(e) => setLocMood(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs"
                  />
                  <input
                    type="text"
                    placeholder="Art style override (optional)"
                    value={locStyle}
                    onChange={(e) => setLocStyle(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs"
                  />
                </div>
                <textarea
                  rows={2}
                  placeholder="Architectural description, landmarks, signage, props..."
                  value={locDesc}
                  onChange={(e) => setLocDesc(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded-lg bg-[#0F1117] border border-white/[0.1] text-xs"
                />
                <button
                  type="button"
                  disabled={busyLocId === "__new__"}
                  onClick={() => void handleAddLocation()}
                  className="px-3 py-1.5 rounded-lg bg-[#E5484D] hover:bg-[#d13b40] text-xs font-semibold text-white cursor-pointer disabled:opacity-50"
                >
                  {busyLocId === "__new__" ? "Saving..." : "Save Location"}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

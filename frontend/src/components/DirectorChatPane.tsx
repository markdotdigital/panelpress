import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Lock,
  Send,
  ShieldAlert,
  Sparkles,
  Wrench,
  XCircle,
} from "lucide-react";
import type {
  ActionPlan,
  ActionPlanApproveRequest,
  AutonomyLevel,
  EngineEntry,
  ProjectState,
  ShowrunnerStreamState,
} from "../types/api";
import {
  formatActionTarget,
  INITIAL_SHOWRUNNER_STREAM,
  mergeActionPlans,
  statusBadgeClasses,
} from "../utils/slice3";

export interface PlanNotice {
  kind: "approval" | "conflict" | "error";
  message: string;
}

export interface DirectorChatPaneProps {
  project: ProjectState;
  engines: EngineEntry[];
  activePageNumber: number;
  activeSlotId: string | null;
  lastPlanPreview: ActionPlan | null;
  showrunnerStream?: ShowrunnerStreamState;
  busyPlanId?: string | null;
  planNotices?: Record<string, PlanNotice>;
  onChangeAutonomy: (level: AutonomyLevel) => Promise<void>;
  onChangeWriterEngine: (engineId: string | null) => Promise<void>;
  onSendChat: (prompt: string) => Promise<void>;
  onApprovePlan?: (
    planId: string,
    opts?: ActionPlanApproveRequest
  ) => Promise<{ status: number; approvalNeeded?: boolean; error?: string }>;
  onRejectPlan?: (planId: string, reason?: string) => Promise<void>;
}

const AUTONOMY_HINTS: Record<AutonomyLevel, string> = {
  1: "L1: Plan-then-apply everything (all mutations require 1-tap Apply).",
  2: "L2: Auto-apply draft text/prompt edits; approve renders & layout.",
  3: "L3: Auto-render empty/draft slots; approve rerolls, batches & locks.",
  4: "L4: Auto-execute draft batches/rerolls; approve locks & Protected Nodes.",
  5: "L5: Full draft autonomy + VLM QA; always approve locks & Protected Nodes.",
};

interface ActionPlanCardProps {
  plan: ActionPlan;
  isPrimaryPreview: boolean;
  isBusy: boolean;
  externalNotice?: PlanNotice | null;
  onApprovePlan?: (
    planId: string,
    opts?: ActionPlanApproveRequest
  ) => Promise<{ status: number; approvalNeeded?: boolean; error?: string }>;
  onRejectPlan?: (planId: string, reason?: string) => Promise<void>;
}

function ActionPlanCard({
  plan,
  isPrimaryPreview,
  isBusy,
  externalNotice,
  onApprovePlan,
  onRejectPlan,
}: ActionPlanCardProps) {
  const [selectedActionIds, setSelectedActionIds] = useState<string[]>(() =>
    plan.actions.map((a) => a.action_id)
  );
  const [overrideLocked, setOverrideLocked] = useState(false);
  const [notice, setNotice] = useState<PlanNotice | null>(() => externalNotice ?? null);
  const [expandedDiffs, setExpandedDiffs] = useState<Record<string, boolean>>({});
  const actionIdsKey = JSON.stringify(plan.actions.map((a) => a.action_id));

  useEffect(() => {
    setSelectedActionIds(JSON.parse(actionIdsKey) as string[]);
  }, [plan.plan_id, actionIdsKey]);

  useEffect(() => {
    if (externalNotice !== undefined) {
      setNotice(externalNotice);
    }
  }, [externalNotice]);

  useEffect(() => {
    if (plan.status === "applied" || plan.status === "rejected" || plan.status === "expired") {
      setNotice(null);
    }
  }, [plan.status]);

  const canAct = plan.status === "proposed" || plan.status === "approved";
  const showCheckboxes = plan.status === "proposed" && plan.actions.length > 1;
  const anyTargetsLocked = plan.actions.some((a) => a.targets_locked_or_approved);
  const showOverrideToggle =
    canAct && (anyTargetsLocked || notice?.kind === "conflict");

  const handleToggleAction = (actionId: string) => {
    setSelectedActionIds((prev) =>
      prev.includes(actionId)
        ? prev.filter((id) => id !== actionId)
        : [...prev, actionId]
    );
  };

  const handleApply = async () => {
    if (!onApprovePlan || isBusy) return;
    setNotice(null);
    const payload: ActionPlanApproveRequest = {
      ...(showCheckboxes ? { action_ids: selectedActionIds } : {}),
      ...(overrideLocked ? { override_locked: true } : {}),
    };
    try {
      const res = await onApprovePlan(plan.plan_id, payload);
      if (res.status === 202 || res.approvalNeeded) {
        setNotice({
          kind: "approval",
          message:
            res.error ||
            "Protected node requires human approval — grant lease in the banner above, or wait for automatic retry.",
        });
      }
    } catch (err) {
      const status =
        err && typeof err === "object" && "status" in err
          ? Number((err as { status: unknown }).status)
          : 0;
      const msg = err instanceof Error ? err.message : "Failed to apply ActionPlan";
      setNotice({
        kind: status === 409 ? "conflict" : "error",
        message: msg,
      });
    }
  };

  const handleReject = async () => {
    if (!onRejectPlan || isBusy) return;
    setNotice(null);
    try {
      await onRejectPlan(plan.plan_id);
    } catch (err) {
      setNotice({
        kind: "error",
        message: err instanceof Error ? err.message : "Failed to reject ActionPlan",
      });
    }
  };

  return (
    <div
      data-testid={isPrimaryPreview ? "plan-preview-card" : `action-plan-card-${plan.plan_id}`}
      data-plan-id={plan.plan_id}
      className="p-3 rounded-xl bg-[#181B22] border border-[#E5484D]/45 space-y-2.5 min-w-0"
    >
      <div
        data-testid={`action-plan-${plan.plan_id}`}
        className="flex items-start justify-between gap-2 min-w-0"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <ShieldAlert className="w-4 h-4 text-[#E5484D] shrink-0" />
          <span className="text-xs font-semibold text-[#E6E8EC] truncate">
            ActionPlan
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0 flex-wrap justify-end">
          <span
            className={`px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase ${statusBadgeClasses(
              plan.status
            )}`}
          >
            {plan.status}
          </span>
          <span className="px-2 py-0.5 rounded-full bg-[#0B0C0F] border border-white/[0.08] text-[10px] font-mono text-[#E6E8EC]">
            L{plan.autonomy_level}
          </span>
        </div>
      </div>

      <p className="text-xs text-[#E6E8EC] leading-relaxed break-words">
        {plan.summary}
      </p>

      <div className="text-[10px] font-mono text-[#8C93A3] truncate">
        Plan ID: {plan.plan_id}
      </div>

      {plan.approval_reasons.length > 0 && (
        <ul className="space-y-0.5 text-[11px] text-[#8C93A3] pl-3 list-disc">
          {plan.approval_reasons.map((reason, idx) => (
            <li key={idx} className="break-words">
              {reason}
            </li>
          ))}
        </ul>
      )}

      {plan.actions.length > 0 && (
        <div className="space-y-1.5">
          {plan.actions.map((action) => {
            const checked = selectedActionIds.includes(action.action_id);
            const hasDiff =
              action.diff_preview && Object.keys(action.diff_preview).length > 0;
            const diffExpanded = Boolean(expandedDiffs[action.action_id]);

            return (
              <div
                key={action.action_id}
                className="p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] space-y-1.5 min-w-0"
              >
                <div className="flex items-start gap-2 min-w-0">
                  {showCheckboxes && (
                    <label className="min-h-[40px] min-w-[40px] -m-1.5 flex items-center justify-center cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => handleToggleAction(action.action_id)}
                        aria-label={`Select action ${action.summary}`}
                        className="w-4 h-4 accent-[#E5484D] cursor-pointer"
                      />
                    </label>
                  )}

                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex items-center gap-1 flex-wrap">
                      <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#E6E8EC]">
                        {action.kind}
                      </span>
                      <span className="px-1.5 py-0.5 rounded bg-[#12141A] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
                        {formatActionTarget(action)}
                      </span>
                      {action.targets_locked_or_approved && (
                        <span className="px-1.5 py-0.5 rounded bg-[#E5484D]/20 border border-[#E5484D]/50 text-[10px] font-mono font-semibold text-[#E5484D] inline-flex items-center gap-0.5">
                          <Lock className="w-2.5 h-2.5" />
                          LOCKED
                        </span>
                      )}
                      {action.requires_protected_node && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-400/50 text-[10px] font-mono font-semibold text-amber-300 inline-flex items-center gap-0.5">
                          <AlertTriangle className="w-2.5 h-2.5" />
                          PROTECTED
                        </span>
                      )}
                    </div>

                    <p className="text-[11px] text-[#E6E8EC] break-words leading-snug">
                      {action.summary}
                    </p>

                    {hasDiff && (
                      <div className="pt-0.5">
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedDiffs((prev) => ({
                              ...prev,
                              [action.action_id]: !prev[action.action_id],
                            }))
                          }
                          className="min-h-[40px] px-1 inline-flex items-center gap-1 text-[10px] font-mono text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
                        >
                          {diffExpanded ? (
                            <ChevronDown className="w-3 h-3" />
                          ) : (
                            <ChevronRight className="w-3 h-3" />
                          )}
                          <span>Diff Preview</span>
                        </button>
                        {diffExpanded && (
                          <pre className="p-2 rounded bg-[#12141A] border border-white/[0.06] text-[10px] font-mono text-[#8C93A3] overflow-x-auto max-w-full whitespace-pre-wrap break-words">
                            {JSON.stringify(action.diff_preview, null, 2)}
                          </pre>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {showOverrideToggle && (
        <label className="min-h-[40px] px-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] flex items-center gap-2 text-[11px] text-[#E6E8EC] cursor-pointer">
          <input
            type="checkbox"
            checked={overrideLocked}
            onChange={(e) => setOverrideLocked(e.target.checked)}
            className="w-4 h-4 accent-[#E5484D] cursor-pointer shrink-0"
          />
          <span>Override locked/approved slots</span>
        </label>
      )}

      {notice && (
        <div
          data-testid={`plan-notice-${plan.plan_id}`}
          className={`p-2 rounded-lg border text-[11px] break-words ${
            notice.kind === "approval"
              ? "bg-amber-500/15 border-amber-400/50 text-amber-200"
              : "bg-[#E5484D]/15 border-[#E5484D]/55 text-[#E6E8EC]"
          }`}
        >
          {notice.message}
        </div>
      )}

      {canAct && onApprovePlan && onRejectPlan && (
        <div className="flex items-center gap-2 pt-0.5">
          <button
            type="button"
            data-testid={`plan-approve-${plan.plan_id}`}
            disabled={isBusy || (showCheckboxes && selectedActionIds.length === 0)}
            onClick={() => void handleApply()}
            className="flex-1 min-h-[40px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-45 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Check className="w-3.5 h-3.5" />
            <span>{isBusy ? "Applying..." : "Apply Plan"}</span>
          </button>
          <button
            type="button"
            data-testid={`plan-reject-${plan.plan_id}`}
            disabled={isBusy}
            onClick={() => void handleReject()}
            className="min-h-[40px] px-3 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.08] disabled:opacity-45 text-xs text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
          >
            Reject
          </button>
        </div>
      )}
    </div>
  );
}

export function DirectorChatPane({
  project,
  engines,
  activePageNumber,
  activeSlotId,
  lastPlanPreview,
  showrunnerStream,
  busyPlanId = null,
  planNotices,
  onChangeAutonomy,
  onChangeWriterEngine,
  onSendChat,
  onApprovePlan,
  onRejectPlan,
}: DirectorChatPaneProps) {
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({});
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);

  const stream = showrunnerStream ?? INITIAL_SHOWRUNNER_STREAM;
  const writerEngines = engines.filter(
    (e) => e.enabled && (e.role === "writer" || e.role === "both")
  );

  const mergedPlans = useMemo(
    () => mergeActionPlans(project.action_plans, stream.latestPlan ?? lastPlanPreview),
    [project.action_plans, stream.latestPlan, lastPlanPreview]
  );

  const plansById = useMemo(() => {
    const map = new Map<string, ActionPlan>();
    for (const plan of mergedPlans) {
      map.set(plan.plan_id, plan);
    }
    return map;
  }, [mergedPlans]);

  const linkedPlanIds = useMemo(() => {
    const set = new Set<string>();
    for (const turn of project.chat_history) {
      if (turn.plan_id && plansById.has(turn.plan_id)) {
        set.add(turn.plan_id);
      }
    }
    return set;
  }, [project.chat_history, plansById]);

  const unlinkedPlans = useMemo(
    () => mergedPlans.filter((p) => !linkedPlanIds.has(p.plan_id)),
    [mergedPlans, linkedPlanIds]
  );

  const primaryPreviewPlanId = useMemo(() => {
    if (unlinkedPlans.length > 0) {
      return unlinkedPlans[unlinkedPlans.length - 1].plan_id;
    }
    if (mergedPlans.length > 0) {
      return mergedPlans[mergedPlans.length - 1].plan_id;
    }
    return null;
  }, [unlinkedPlans, mergedPlans]);

  const showLiveStreamCard =
    stream.active ||
    stream.thoughts.length > 0 ||
    stream.tokens.length > 0 ||
    stream.toolCalls.length > 0;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed || sending) return;
    setSending(true);
    setError(null);
    try {
      await onSendChat(trimmed);
      setPrompt("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to send message");
    } finally {
      setSending(false);
    }
  };

  return (
    <div
      data-testid="director-chat-pane"
      className="h-full w-full min-w-0 flex flex-col bg-[#12141A] text-[#E6E8EC] min-h-0"
    >
      {/* Header + Autonomy Slider + Writer Engine Selector */}
      <div className="p-3 border-b border-white/[0.08] space-y-2.5 shrink-0">
        <div className="flex items-center justify-between gap-2 min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="w-4 h-4 text-[#E5484D] shrink-0" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#E6E8EC] truncate">
              Director Chat
            </h2>
          </div>
          <span className="px-2 py-0.5 rounded-full bg-[#181B22] border border-white/[0.08] text-[10px] font-medium text-[#8C93A3] shrink-0 inline-flex items-center gap-1.5">
            {stream.active ? (
              <>
                <span className="w-2 h-2 rounded-full bg-[#E5484D] animate-pulse" />
                <span className="text-[#E6E8EC]">
                  Showrunner · Step {Math.max(1, stream.currentStep)}
                </span>
              </>
            ) : (
              <span>Showrunner · Plan-Then-Apply</span>
            )}
          </span>
        </div>

        {/* Autonomy 1-5 Slider */}
        <div className="p-2.5 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="autonomy-slider" className="font-medium text-[#E6E8EC]">
              Autonomy
            </label>
            <span
              data-testid="autonomy-level-badge"
              className="px-2 py-0.5 rounded bg-[#E5484D]/15 border border-[#E5484D]/40 text-[11px] font-mono font-semibold text-[#E5484D]"
            >
              L{project.autonomy_level} / 5
            </span>
          </div>
          <input
            id="autonomy-slider"
            data-testid="autonomy-slider"
            type="range"
            min={1}
            max={5}
            step={1}
            value={project.autonomy_level}
            onChange={(e) => {
              const next = Math.max(1, Math.min(5, Number(e.target.value))) as AutonomyLevel;
              void onChangeAutonomy(next);
            }}
            className="w-full min-h-[40px] accent-[#E5484D] cursor-pointer"
          />
          <p className="text-[11px] text-[#8C93A3] leading-snug">
            {AUTONOMY_HINTS[project.autonomy_level]}
          </p>
        </div>

        {/* Writer Engine Selector */}
        <div className="flex items-center gap-2 min-w-0">
          <Cpu className="w-4 h-4 text-[#8C93A3] shrink-0" />
          <select
            aria-label="Writer Engine"
            data-testid="writer-engine-select"
            value={project.default_writer_engine_id ?? ""}
            onChange={(e) => void onChangeWriterEngine(e.target.value || null)}
            className="flex-1 min-w-0 min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
          >
            <option value="">Offline Preview Fallback (no writer engine)</option>
            {writerEngines.map((eng) => (
              <option key={eng.id} value={eng.id}>
                {eng.name} ({eng.adapter})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Chat History, Live Showrunner Stream & Interactive ActionPlan Cards */}
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2.5">
        {project.chat_history.length === 0 && !showLiveStreamCard ? (
          <div className="p-4 rounded-xl bg-[#181B22]/70 border border-white/[0.08] text-xs text-[#8C93A3] space-y-1.5">
            <p className="font-medium text-[#E6E8EC]">Showrunner Plan-Then-Apply</p>
            <p>
              Ask the Showrunner to edit 4-chunk panel prompts, swap templates, trigger renders,
              or run VLM QA on{" "}
              <span className="font-mono text-[#E6E8EC]">
                P{activePageNumber}
                {activeSlotId ? ` · ${activeSlotId.toUpperCase()}` : ""}
              </span>
              .
            </p>
          </div>
        ) : (
          project.chat_history.map((turn) => {
            const isUser = turn.role === "user";
            const showReasoning = Boolean(expandedReasoning[turn.turn_id]);
            const showTools = Boolean(expandedTools[turn.turn_id]);
            const linkedPlan = turn.plan_id ? plansById.get(turn.plan_id) ?? null : null;

            return (
              <div key={turn.turn_id} className="space-y-2 min-w-0">
                <div
                  data-testid={`chat-turn-${turn.role}`}
                  className={`p-2.5 rounded-xl border text-xs space-y-1.5 min-w-0 ${
                    isUser
                      ? "bg-[#181B22] border-white/[0.08] ml-6"
                      : "bg-[#0B0C0F] border-white/[0.08] mr-2"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[10px] text-[#8C93A3] min-w-0">
                    <span className="uppercase font-semibold tracking-wider text-[#E6E8EC] shrink-0">
                      {isUser ? "Director Note" : turn.mode || "Showrunner"}
                    </span>
                    {turn.model && (
                      <span className="font-mono truncate">{turn.model}</span>
                    )}
                  </div>

                  <p className="whitespace-pre-wrap break-words leading-relaxed text-[#E6E8EC]">
                    {turn.content}
                  </p>

                  {turn.tool_trace && turn.tool_trace.length > 0 && (
                    <div className="pt-1 border-t border-white/[0.06]">
                      <button
                        type="button"
                        data-testid={`turn-tool-trace-${turn.turn_id}`}
                        onClick={() =>
                          setExpandedTools((prev) => ({
                            ...prev,
                            [turn.turn_id]: !prev[turn.turn_id],
                          }))
                        }
                        className="min-h-[40px] px-1 flex items-center gap-1.5 text-[11px] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
                      >
                        {showTools ? (
                          <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                        )}
                        <Wrench className="w-3 h-3 shrink-0" />
                        <span>Tool Trace ({turn.tool_trace.length})</span>
                      </button>
                      {showTools && (
                        <div className="space-y-1 pt-1">
                          {turn.tool_trace.map((entry, idx) => (
                            <div
                              key={`${turn.turn_id}-tool-${idx}`}
                              className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] text-[11px] space-y-0.5 min-w-0"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-mono font-semibold text-[#E6E8EC] truncate">
                                  {entry.name}
                                </span>
                                <span
                                  className={`px-1.5 py-0.5 rounded text-[10px] font-mono shrink-0 inline-flex items-center gap-1 ${
                                    entry.ok
                                      ? "bg-emerald-500/15 text-emerald-300"
                                      : "bg-[#E5484D]/15 text-[#E5484D]"
                                  }`}
                                >
                                  {entry.ok ? (
                                    <CheckCircle2 className="w-2.5 h-2.5" />
                                  ) : (
                                    <XCircle className="w-2.5 h-2.5" />
                                  )}
                                  {entry.ok ? "OK" : "ERR"}
                                </span>
                              </div>
                              {entry.summary && (
                                <p className="text-[#8C93A3] break-words">
                                  {entry.summary}
                                </p>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {turn.reasoning && (
                    <div className="pt-1 border-t border-white/[0.06]">
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedReasoning((prev) => ({
                            ...prev,
                            [turn.turn_id]: !prev[turn.turn_id],
                          }))
                        }
                        className="min-h-[40px] px-1 flex items-center gap-1 text-[11px] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
                      >
                        {showReasoning ? (
                          <ChevronDown className="w-3.5 h-3.5" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5" />
                        )}
                        <span>Reasoning Trace</span>
                      </button>
                      {showReasoning && (
                        <pre className="p-2 rounded-lg bg-[#181B22] text-[11px] text-[#8C93A3] whitespace-pre-wrap break-words font-mono overflow-x-auto max-w-full">
                          {turn.reasoning}
                        </pre>
                      )}
                    </div>
                  )}
                </div>

                {linkedPlan && (
                  <ActionPlanCard
                    key={linkedPlan.plan_id}
                    plan={linkedPlan}
                    isPrimaryPreview={linkedPlan.plan_id === primaryPreviewPlanId}
                    isBusy={busyPlanId === linkedPlan.plan_id}
                    externalNotice={
                      planNotices ? (planNotices[linkedPlan.plan_id] ?? null) : undefined
                    }
                    onApprovePlan={onApprovePlan}
                    onRejectPlan={onRejectPlan}
                  />
                )}
              </div>
            );
          })
        )}

        {/* Live Showrunner Streaming Trace */}
        {showLiveStreamCard && (
          <div
            data-testid="showrunner-live-stream"
            className="p-3 rounded-xl bg-[#0B0C0F] border border-[#E5484D]/45 space-y-2 min-w-0"
          >
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    stream.active ? "bg-[#E5484D] animate-pulse" : "bg-[#8C93A3]"
                  }`}
                />
                <span className="font-semibold text-[#E6E8EC] truncate">
                  {stream.active ? "Showrunner Live" : "Showrunner Trace"} · Step{" "}
                  {Math.max(1, stream.currentStep)}
                </span>
              </div>
              <span className="font-mono text-[#8C93A3] shrink-0">
                {stream.toolCalls.length} tools
              </span>
            </div>

            {stream.thoughts.length > 0 && (
              <div className="space-y-1">
                {stream.thoughts.map((t, idx) => (
                  <div
                    key={`thought-${idx}`}
                    className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] text-[11px] text-[#8C93A3] break-words"
                  >
                    <span className="font-mono text-[#E5484D] mr-1.5">
                      S{t.step}
                    </span>
                    <span className="text-[#E6E8EC]">{t.thought}</span>
                  </div>
                ))}
              </div>
            )}

            {stream.toolCalls.length > 0 && (
              <div className="space-y-1">
                {stream.toolCalls.map((tc, idx) => (
                  <div
                    key={`live-tool-${idx}`}
                    className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] text-[11px] space-y-0.5 min-w-0"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-[#E6E8EC] truncate">
                        {tc.tool_name}
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        {tc.kind && (
                          <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] text-[10px] font-mono text-[#8C93A3]">
                            {tc.kind}
                          </span>
                        )}
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-mono ${
                            tc.ok
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-[#E5484D]/15 text-[#E5484D]"
                          }`}
                        >
                          {tc.ok ? "OK" : "ERR"}
                        </span>
                      </div>
                    </div>
                    {tc.summary && (
                      <p className="text-[#8C93A3] break-words">{tc.summary}</p>
                    )}
                  </div>
                ))}
              </div>
            )}

            {stream.tokens && (
              <pre className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] text-[11px] font-mono text-[#E6E8EC] whitespace-pre-wrap break-words overflow-x-auto max-w-full">
                {stream.tokens}
              </pre>
            )}
          </div>
        )}

        {/* Unlinked / Live ActionPlan Fallback Cards */}
        {unlinkedPlans.map((plan) => (
          <ActionPlanCard
            key={plan.plan_id}
            plan={plan}
            isPrimaryPreview={plan.plan_id === primaryPreviewPlanId}
            isBusy={busyPlanId === plan.plan_id}
            externalNotice={planNotices ? (planNotices[plan.plan_id] ?? null) : undefined}
            onApprovePlan={onApprovePlan}
            onRejectPlan={onRejectPlan}
          />
        ))}
      </div>

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="p-2.5 border-t border-white/[0.08] bg-[#12141A] space-y-2 shrink-0 pb-[max(10px,env(safe-area-inset-bottom))]"
      >
        {error && (
          <div className="p-2 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-[11px] text-[#E6E8EC] break-words">
            {error}
          </div>
        )}
        <div className="flex items-center gap-2 min-w-0">
          <input
            type="text"
            data-testid="director-chat-input"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={`Ask Showrunner (P${activePageNumber}${activeSlotId ? ` · ${activeSlotId}` : ""})...`}
            className="flex-1 min-w-0 min-h-[44px] px-3 rounded-xl bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
          />
          <button
            type="submit"
            disabled={sending || !prompt.trim()}
            data-testid="director-chat-send"
            aria-label="Send Director note"
            className="min-h-[44px] min-w-[44px] px-3 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-45 text-white flex items-center justify-center cursor-pointer shrink-0"
          >
            <Send className="w-4 h-4" />
          </button>
        </div>
      </form>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Eraser,
  Eye,
  EyeOff,
  FileText,
  Globe,
  Lock,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Wrench,
  XCircle,
} from "lucide-react";
import type {
  ActionPlan,
  ActionPlanApproveRequest,
  AuthorsNoteConfig,
  AutonomyLevel,
  EngineEntry,
  ProjectState,
  ShowrunnerPlanProgress,
  ShowrunnerStreamState,
  WritingPacingMode,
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
  embeddedInSlot?: boolean;
  activeSlotHasRender?: boolean;
  lastPlanPreview: ActionPlan | null;
  showrunnerStream?: ShowrunnerStreamState;
  busyPlanId?: string | null;
  planNotices?: Record<string, PlanNotice>;
  planProgress?: Record<string, ShowrunnerPlanProgress>;
  onChangeAutonomy: (level: AutonomyLevel) => Promise<void>;
  onChangeWriterEngine: (engineId: string | null) => Promise<void>;
  onChangeWritingPacing?: (pacing: WritingPacingMode) => Promise<void>;
  attachActiveSlotImage?: boolean;
  onToggleAttachActiveSlotImage?: (attach: boolean) => void;
  onSendChat: (prompt: string) => Promise<void>;
  onStopChat?: () => Promise<void> | void;
  onApprovePlan?: (
    planId: string,
    opts?: ActionPlanApproveRequest
  ) => Promise<{ status: number; approvalNeeded?: boolean; error?: string }>;
  onRejectPlan?: (planId: string, reason?: string) => Promise<void>;
  onCancelPlan?: (planId: string) => Promise<void>;
  onCreateThread?: (title?: string) => Promise<void>;
  onSwitchThread?: (threadId: string) => Promise<void>;
  onRenameThread?: (threadId: string, title: string) => Promise<void>;
  onDeleteThread?: (threadId: string) => Promise<void>;
  onClearChat?: (expirePendingPlans: boolean, turnId?: string) => Promise<void>;
  onDistillThread?: (threadId: string) => Promise<void>;
  onSaveDirectorNotes?: (notes: string) => Promise<void>;
  onOpenWorldbook?: () => void;
  onSaveAuthorsNote?: (authorsNote: AuthorsNoteConfig) => Promise<void>;
  onToggleSuggestStoryOptions?: (enabled: boolean) => Promise<void>;
  onSwipeTurn?: (threadId: string, turnId: string) => Promise<void>;
  onSelectTurnSwipe?: (threadId: string, turnId: string, swipeIndex: number) => Promise<void>;
  onPlayComic?: () => void;
}

const AUTONOMY_HINTS: Record<AutonomyLevel, string> = {
  1: "L1: Preview everything — approve every edit and render before it runs.",
  2: "L2: Auto-save text & prompt edits; approve image renders and layouts.",
  3: "L3: Auto-render empty panels; approve redraws, batches, and locked panels.",
  4: "L4: Auto-run draft edits & redraws; always approve locked panels and paid/protected engines.",
  5: "L5: Full draft automation + visual quality checks; always approve locked panels and paid/protected engines.",
};

function formatElapsedMs(startedAt: number | null, nowMs: number): string {
  if (!startedAt || nowMs <= startedAt) return "0:00";
  const sec = Math.max(0, Math.floor((nowMs - startedAt) / 1000));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function renderInlineMarkdown(text: string, keyPrefix: string): React.ReactNode[] {
  const tokens: React.ReactNode[] = [];
  const pattern = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\n]+\*)/g;
  let lastIdx = 0;
  let match: RegExpExecArray | null;
  let partIdx = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIdx) {
      tokens.push(text.slice(lastIdx, match.index));
    }
    const raw = match[0];
    if (raw.startsWith("**") && raw.endsWith("**")) {
      tokens.push(
        <strong key={`${keyPrefix}-b-${partIdx++}`} className="font-semibold text-white">
          {raw.slice(2, -2)}
        </strong>
      );
    } else if (raw.startsWith("`") && raw.endsWith("`")) {
      tokens.push(
        <code
          key={`${keyPrefix}-c-${partIdx++}`}
          className="px-1 py-0.5 rounded bg-white/[0.08] font-mono text-[11px] text-[#E6E8EC]"
        >
          {raw.slice(1, -1)}
        </code>
      );
    } else if (raw.startsWith("*") && raw.endsWith("*")) {
      tokens.push(
        <em key={`${keyPrefix}-i-${partIdx++}`} className="italic text-[#F1F5F9]">
          {raw.slice(1, -1)}
        </em>
      );
    }
    lastIdx = pattern.lastIndex;
  }
  if (lastIdx < text.length) {
    tokens.push(text.slice(lastIdx));
  }
  return tokens;
}

function renderChatMarkdown(text: string): React.ReactNode {
  const blocks = String(text || "").split(/\n{2,}/);
  return (
    <div className="space-y-1.5 break-words leading-relaxed text-[#E6E8EC]">
      {blocks.map((block, bIdx) => {
        const lines = block.split("\n");
        const isBulletList =
          lines.length > 0 && lines.every((ln) => /^\s*[-*•]\s+/.test(ln));
        if (isBulletList) {
          return (
            <ul key={`blk-${bIdx}`} className="list-disc pl-4 space-y-0.5">
              {lines.map((ln, lIdx) => (
                <li key={`li-${bIdx}-${lIdx}`}>
                  {renderInlineMarkdown(ln.replace(/^\s*[-*•]\s+/, ""), `li-${bIdx}-${lIdx}`)}
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={`p-${bIdx}`} className="whitespace-pre-wrap">
            {lines.map((ln, lIdx) => (
              <span key={`ln-${bIdx}-${lIdx}`}>
                {lIdx > 0 ? "\n" : null}
                {renderInlineMarkdown(ln, `ln-${bIdx}-${lIdx}`)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}

interface ActionPlanCardProps {
  plan: ActionPlan;
  projectAutonomyLevel?: AutonomyLevel;
  isPrimaryPreview: boolean;
  isBusy: boolean;
  externalNotice?: PlanNotice | null;
  planProgress?: ShowrunnerPlanProgress | null;
  onApprovePlan?: (
    planId: string,
    opts?: ActionPlanApproveRequest
  ) => Promise<{ status: number; approvalNeeded?: boolean; error?: string }>;
  onRejectPlan?: (planId: string, reason?: string) => Promise<void>;
  onCancelPlan?: (planId: string) => Promise<void>;
  onCreateThread?: (title?: string) => Promise<void>;
  onSwitchThread?: (threadId: string) => Promise<void>;
  onRenameThread?: (threadId: string, title: string) => Promise<void>;
  onDeleteThread?: (threadId: string) => Promise<void>;
  onClearChat?: (expirePendingPlans: boolean, turnId?: string) => Promise<void>;
  onDistillThread?: (threadId: string) => Promise<void>;
  onSaveDirectorNotes?: (notes: string) => Promise<void>;
  onOpenWorldbook?: () => void;
  onSaveAuthorsNote?: (authorsNote: AuthorsNoteConfig) => Promise<void>;
  onToggleSuggestStoryOptions?: (enabled: boolean) => Promise<void>;
  onSwipeTurn?: (threadId: string, turnId: string) => Promise<void>;
  onSelectTurnSwipe?: (threadId: string, turnId: string, swipeIndex: number) => Promise<void>;
  onPlayComic?: () => void;
}

function ThinkingDots({ label }: { label?: string }) {
  return (
    <div
      data-testid="showrunner-thinking-dots"
      aria-label={label || "Assistant is working"}
      className="flex items-center gap-2 pt-0.5 text-[11px] text-[#8C93A3]"
    >
      <span className="inline-flex items-center gap-1" aria-hidden="true">
        <span
          className="w-1.5 h-1.5 rounded-full bg-[#E5484D] thinking-dot"
          style={{ animationDelay: "0ms" }}
        />
        <span
          className="w-1.5 h-1.5 rounded-full bg-[#E5484D] thinking-dot"
          style={{ animationDelay: "160ms" }}
        />
        <span
          className="w-1.5 h-1.5 rounded-full bg-[#E5484D] thinking-dot"
          style={{ animationDelay: "320ms" }}
        />
      </span>
      <span className="truncate">{label || "Thinking"}</span>
    </div>
  );
}

function ActionPlanCard({
  plan,
  projectAutonomyLevel,
  isPrimaryPreview,
  isBusy,
  externalNotice,
  planProgress,
  onApprovePlan,
  onRejectPlan,
  onCancelPlan,
}: ActionPlanCardProps) {
  const isResolved =
    plan.status === "applied" || plan.status === "rejected" || plan.status === "expired";
  const isNoOpPlan = plan.actions.length === 0;
  const canAct = plan.status === "proposed" || plan.status === "approved";
  const isAutoApplied =
    plan.status === "applied" &&
    !isNoOpPlan &&
    (!plan.requires_approval ||
      plan.autonomy_level >= 4 ||
      (projectAutonomyLevel ?? 0) >= 4);

  const [selectedActionIds, setSelectedActionIds] = useState<string[]>(() =>
    plan.actions.map((a) => a.action_id)
  );
  const [overrideLocked, setOverrideLocked] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [notice, setNotice] = useState<PlanNotice | null>(() => externalNotice ?? null);
  const [expanded, setExpanded] = useState<boolean>(() => !isResolved && !isNoOpPlan);
  const [expandedDiffs, setExpandedDiffs] = useState<Record<string, boolean>>({});
  const actionIdsKey = JSON.stringify(plan.actions.map((a) => a.action_id));

  useEffect(() => {
    setSelectedActionIds(JSON.parse(actionIdsKey) as string[]);
  }, [plan.plan_id, actionIdsKey]);

  useEffect(() => {
    if (externalNotice !== undefined) {
      setNotice(externalNotice);
      if (externalNotice && canAct) {
        setExpanded(true);
      }
    }
  }, [externalNotice, canAct]);

  useEffect(() => {
    if (canAct && (isBusy || planProgress?.status === "running")) {
      setExpanded(true);
    }
  }, [canAct, isBusy, planProgress?.status]);

  useEffect(() => {
    if (isResolved) {
      setNotice(null);
      setExpanded(false);
    }
  }, [isResolved]);

  const showCheckboxes = plan.status === "proposed" && plan.actions.length > 1;
  const anyTargetsLocked = plan.actions.some((a) => a.targets_locked_or_approved);
  const showOverrideToggle =
    canAct && (anyTargetsLocked || notice?.kind === "conflict");
  const displaySummary =
    isNoOpPlan && plan.summary.startsWith("No mutations staged")
      ? "Read-only reply — no edits or renders were staged."
      : plan.summary;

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
            "This engine requires your approval — approve it in the banner above, or wait for automatic retry.",
        });
      }
    } catch (err) {
      const status =
        err && typeof err === "object" && "status" in err
          ? Number((err as { status: unknown }).status)
          : 0;
      const msg = err instanceof Error ? err.message : "Failed to apply changes";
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
        message: err instanceof Error ? err.message : "Failed to reject changes",
      });
    }
  };

  return (
    <div
      data-testid={isPrimaryPreview ? "plan-preview-card" : `action-plan-card-${plan.plan_id}`}
      data-plan-id={plan.plan_id}
      className={
        !expanded
          ? "px-2.5 py-1.5 rounded-lg bg-[#14171D] border border-white/[0.08] min-w-0"
          : isNoOpPlan
            ? "p-3 rounded-xl bg-[#14171D] border border-white/[0.08] space-y-2.5 min-w-0"
            : "p-3 rounded-xl bg-[#181B22] border border-[#E5484D]/45 space-y-2.5 min-w-0"
      }
    >
      <div
        data-testid={`action-plan-${plan.plan_id}`}
        className="flex items-center justify-between gap-2 min-w-0"
      >
        <button
          type="button"
          data-testid={`action-plan-toggle-${plan.plan_id}`}
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
        >
          {expanded ? (
            <ChevronDown className="w-3.5 h-3.5 text-[#8C93A3] shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 text-[#8C93A3] shrink-0" />
          )}
          <ShieldAlert
            className={`w-3.5 h-3.5 shrink-0 ${
              isNoOpPlan || isResolved ? "text-[#8C93A3]" : "text-[#E5484D]"
            }`}
          />
          {!expanded ? (
            <span className="text-[11px] text-[#E6E8EC] truncate">{displaySummary}</span>
          ) : (
            <span className="text-xs font-semibold text-[#E6E8EC] truncate">
              Proposed Changes
            </span>
          )}
        </button>
        <div className="flex items-center gap-1 shrink-0 flex-wrap justify-end">
          {!expanded && plan.actions.length > 0 && (
            <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
              {plan.actions.length} {plan.actions.length === 1 ? "change" : "changes"}
            </span>
          )}
          {isNoOpPlan ? (
            <span
              data-testid={`plan-noop-badge-${plan.plan_id}`}
              className="px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase bg-white/[0.05] text-[#8C93A3] border-white/[0.12]"
            >
              NO CHANGES
            </span>
          ) : plan.status === "applied" ? (
            <span
              data-testid="action-plan-auto-applied-badge"
              className={`px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase font-semibold ${
                isAutoApplied
                  ? "bg-emerald-500/20 text-emerald-200 border-emerald-400/55"
                  : statusBadgeClasses(plan.status)
              }`}
            >
              {isAutoApplied ? "AUTO-APPLIED" : "APPLIED"}
            </span>
          ) : (
            <span
              className={`px-2 py-0.5 rounded-full border text-[10px] font-mono uppercase ${statusBadgeClasses(
                plan.status
              )}`}
            >
              {plan.status}
            </span>
          )}
          <span className="px-2 py-0.5 rounded-full bg-[#0B0C0F] border border-white/[0.08] text-[10px] font-mono text-[#E6E8EC]">
            L{plan.autonomy_level}
          </span>
        </div>
      </div>

      {expanded && (
        <>
          <p className="text-xs text-[#E6E8EC] leading-relaxed break-words">
            {displaySummary}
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
          <span>Include locked/approved panels</span>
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

      {canAct && (isBusy || planProgress?.status === "running") && (
        <div
          data-testid={`plan-progress-${plan.plan_id}`}
          className="p-2 rounded-lg bg-[#0B0C0F] border border-[#E5484D]/45 flex items-center justify-between gap-2 text-[11px] text-[#E6E8EC]"
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="w-2 h-2 rounded-full bg-[#E5484D] animate-pulse shrink-0" />
            <span className="truncate">
              {planProgress?.status === "running"
                ? `Action ${planProgress.action_index}/${planProgress.total_actions}${
                    planProgress.summary ? ` · ${planProgress.summary}` : ""
                  }`
                : "Applying changes..."}
            </span>
          </div>
          {onCancelPlan && (
            <button
              type="button"
              data-testid={`plan-cancel-${plan.plan_id}`}
              disabled={cancelling}
              onClick={async () => {
                setCancelling(true);
                try {
                  await onCancelPlan(plan.plan_id);
                } finally {
                  setCancelling(false);
                }
              }}
              className="min-h-[30px] px-2.5 rounded-md bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/50 text-[11px] font-semibold text-[#E5484D] shrink-0 cursor-pointer disabled:opacity-50"
            >
              {cancelling ? "Stopping..." : "Cancel"}
            </button>
          )}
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
            <span>{isBusy ? "Applying..." : "Apply Changes"}</span>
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
        </>
      )}
    </div>
  );
}

export function DirectorChatPane({
  project,
  engines,
  activePageNumber,
  activeSlotId,
  embeddedInSlot = false,
  activeSlotHasRender,
  lastPlanPreview,
  showrunnerStream,
  busyPlanId = null,
  planNotices,
  planProgress,
  onChangeAutonomy,
  onChangeWriterEngine,
  onChangeWritingPacing,
  attachActiveSlotImage,
  onToggleAttachActiveSlotImage,
  onSendChat,
  onStopChat,
  onApprovePlan,
  onRejectPlan,
  onCancelPlan,
  onCreateThread,
  onSwitchThread,
  onRenameThread,
  onDeleteThread,
  onClearChat,
  onDistillThread,
  onSaveDirectorNotes,
  onOpenWorldbook,
  onSaveAuthorsNote,
  onToggleSuggestStoryOptions,
  onSwipeTurn,
  onSelectTurnSwipe,
  onPlayComic,
}: DirectorChatPaneProps) {
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);
  const sendingRef = useRef(false);
  const [turnStartedAt, setTurnStartedAt] = useState<number | null>(null);
  const [elapsedNowMs, setElapsedNowMs] = useState<number>(() => Date.now());
  const [writingPacing, setWritingPacing] = useState<WritingPacingMode>(
    project.writing_pacing ?? "co_write"
  );
  const [pacingBusy, setPacingBusy] = useState(false);
  const [localAttachImage, setLocalAttachImage] = useState(true);
  const [pendingUserMessage, setPendingUserMessage] = useState<string | null>(null);
  const [controlsOpen, setControlsOpen] = useState<boolean>(() => {
    if (embeddedInSlot) return false;
    const hasMessages =
      (project.chat_history?.length ?? 0) > 0 ||
      (project.chat_threads?.some((t) => t.messages.length > 0) ?? false);
    if (
      typeof window !== "undefined" &&
      typeof window.innerWidth === "number" &&
      window.innerWidth < 1024 &&
      hasMessages
    ) {
      return false;
    }
    return true;
  });
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({});
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);
  const [confirmClearPending, setConfirmClearPending] = useState(false);
  const [renamingThread, setRenamingThread] = useState(false);
  const [threadTitleDraft, setThreadTitleDraft] = useState("");
  const [notesOpen, setNotesOpen] = useState(false);
  const [notesDraft, setNotesDraft] = useState(project.director_notes ?? "");
  const [notesBusy, setNotesBusy] = useState(false);
  const [authorsNoteOpen, setAuthorsNoteOpen] = useState(false);
  const [authorsNoteDraft, setAuthorsNoteDraft] = useState<AuthorsNoteConfig>(() => ({
    content: project.authors_note?.content ?? "",
    enabled: project.authors_note?.enabled ?? true,
    depth: project.authors_note?.depth ?? 1,
    plain_text_only: project.authors_note?.plain_text_only ?? false,
  }));
  const [authorsNoteBusy, setAuthorsNoteBusy] = useState(false);
  const [swipeBusyTurnId, setSwipeBusyTurnId] = useState<string | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const shouldAutoScrollRef = useRef(true);

  useEffect(() => {
    setNotesDraft(project.director_notes ?? "");
  }, [project.slug, project.director_notes]);

  useEffect(() => {
    setAuthorsNoteDraft({
      content: project.authors_note?.content ?? "",
      enabled: project.authors_note?.enabled ?? true,
      depth: project.authors_note?.depth ?? 1,
      plain_text_only: project.authors_note?.plain_text_only ?? false,
    });
  }, [
    project.slug,
    project.authors_note?.content,
    project.authors_note?.enabled,
    project.authors_note?.depth,
    project.authors_note?.plain_text_only,
  ]);

  useEffect(() => {
    setWritingPacing(project.writing_pacing ?? "co_write");
  }, [project.slug, project.writing_pacing]);

  const threads = useMemo(() => {
    if (project.chat_threads && project.chat_threads.length > 0) {
      return project.chat_threads;
    }
    return [
      {
        thread_id: project.active_thread_id || "thr_main",
        title: "Main",
        messages: project.chat_history,
        created_at: project.created_at,
        updated_at: project.updated_at,
      },
    ];
  }, [
    project.chat_threads,
    project.active_thread_id,
    project.chat_history,
    project.created_at,
    project.updated_at,
  ]);

  const activeThreadId = project.active_thread_id || threads[0]?.thread_id || "thr_main";
  const activeThread = useMemo(
    () => threads.find((t) => t.thread_id === activeThreadId) ?? threads[0],
    [threads, activeThreadId]
  );
  const activeMessages = activeThread?.messages ?? project.chat_history;
  useEffect(() => {
    if (
      embeddedInSlot ||
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mq = window.matchMedia("(max-width: 1023px)");
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches && activeMessages.length > 0) {
        setControlsOpen(false);
      }
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [embeddedInSlot, activeMessages.length]);
  const worldbookTitleById = useMemo(() => {
    const map = new Map<string, string>();
    for (const e of project.worldbook ?? []) {
      map.set(e.id, e.title);
    }
    return map;
  }, [project.worldbook]);
  const lastAssistantTurnId = useMemo(() => {
    for (let i = activeMessages.length - 1; i >= 0; i--) {
      if (activeMessages[i].role === "assistant") {
        return activeMessages[i].turn_id;
      }
    }
    return null;
  }, [activeMessages]);
  const latestStoryOptions = useMemo(() => {
    if (activeMessages.length === 0) return [];
    const last = activeMessages[activeMessages.length - 1];
    if (last.role !== "assistant") return [];
    return last.story_options ?? [];
  }, [activeMessages]);
  const pendingPlansCount = useMemo(() => {
    const turnPlanIds = new Set(
      activeMessages.map((m) => m.plan_id).filter((id): id is string => Boolean(id))
    );
  return (project.action_plans ?? []).filter(
      (p) =>
        (p.status === "proposed" || p.status === "approved") &&
        (turnPlanIds.has(p.plan_id) || threads.length <= 1)
    ).length;
  }, [activeMessages, project.action_plans, threads.length]);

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

  const allThreadLinkedPlanIds = useMemo(() => {
    const set = new Set<string>();
    for (const t of threads) {
      for (const turn of t.messages) {
        if (turn.plan_id) {
          set.add(turn.plan_id);
        }
        for (const sw of turn.swipes ?? []) {
          if (sw.plan_id) {
            set.add(sw.plan_id);
          }
        }
      }
    }
    return set;
  }, [threads]);

  const unlinkedPlans = useMemo(
    () =>
      mergedPlans.filter(
        (p) => !allThreadLinkedPlanIds.has(p.plan_id) && p.actions.length > 0
      ),
    [mergedPlans, allThreadLinkedPlanIds]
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

  const isLiveWorking = sending || stream.active;

  useEffect(() => {
    if (!isLiveWorking) {
      setTurnStartedAt(null);
      return;
    }
    const now = Date.now();
    setTurnStartedAt((prev) => prev ?? now);
    setElapsedNowMs(now);
    if (typeof globalThis.setInterval !== "function") return;
    const id = globalThis.setInterval(() => {
      setElapsedNowMs(Date.now());
    }, 1000);
    return () => {
      if (typeof globalThis.clearInterval === "function") {
        globalThis.clearInterval(id);
      }
    };
  }, [isLiveWorking]);

  const resolvedActiveSlot = useMemo(() => {
    if (!activeSlotId) return null;
    const page =
      project.pages.find((p) => p.page_number === activePageNumber) ?? project.pages[0];
    return page?.slots?.[activeSlotId] ?? null;
  }, [project.pages, activePageNumber, activeSlotId]);

  const resolvedActiveSlotHasRender =
    activeSlotHasRender !== undefined
      ? activeSlotHasRender
      : Boolean(
          resolvedActiveSlot &&
            (resolvedActiveSlot.active_render_id ||
              (resolvedActiveSlot.renders?.length ?? 0) > 0)
        );

  const isImageAttachEnabled = attachActiveSlotImage ?? localAttachImage;
  const willAttachActiveSlotImage = Boolean(
    activeSlotId && resolvedActiveSlotHasRender && isImageAttachEnabled
  );

  const handleToggleAttachImage = useCallback(() => {
    const next = !isImageAttachEnabled;
    if (onToggleAttachActiveSlotImage) {
      onToggleAttachActiveSlotImage(next);
    } else {
      setLocalAttachImage(next);
    }
  }, [isImageAttachEnabled, onToggleAttachActiveSlotImage]);

  const handleSelectPacing = useCallback(
    async (next: WritingPacingMode) => {
      if (next === writingPacing || pacingBusy) return;
      const prev = writingPacing;
      setWritingPacing(next);
      if (!onChangeWritingPacing) return;
      setPacingBusy(true);
      setError(null);
      try {
        await onChangeWritingPacing(next);
      } catch (err) {
        setWritingPacing(prev);
        setError(err instanceof Error ? err.message : "Failed to update writing pacing");
      } finally {
        setPacingBusy(false);
      }
    },
    [writingPacing, pacingBusy, onChangeWritingPacing]
  );

  const showLiveStreamCard =
    isLiveWorking ||
    stream.thoughts.length > 0 ||
    stream.tokens.length > 0 ||
    stream.toolCalls.length > 0;

  const showPendingUserBubble =
    Boolean(pendingUserMessage) &&
    !(
      activeMessages.length > 0 &&
      activeMessages[activeMessages.length - 1].role === "user" &&
      activeMessages[activeMessages.length - 1].content.trim() ===
        pendingUserMessage?.trim()
    );

  const scrollToBottom = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    if (typeof el.scrollHeight === "number") {
      el.scrollTop = el.scrollHeight;
    }
  }, []);

  useEffect(() => {
    shouldAutoScrollRef.current = true;
    setShowJumpToLatest(false);
    scrollToBottom();
  }, [activeThreadId, scrollToBottom]);

  useEffect(() => {
    if (!shouldAutoScrollRef.current) return;
    scrollToBottom();
    if (typeof requestAnimationFrame === "function") {
      const rafId = requestAnimationFrame(() => {
        if (shouldAutoScrollRef.current) {
          scrollToBottom();
        }
      });
      return () => cancelAnimationFrame(rafId);
    }
  }, [
    activeMessages.length,
    pendingUserMessage,
    sending,
    stream.active,
    stream.currentStep,
    stream.thoughts.length,
    stream.toolCalls.length,
    stream.tokens,
    unlinkedPlans.length,
    mergedPlans.length,
    scrollToBottom,
  ]);

  const handleFeedScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = !Number.isFinite(dist) || dist <= 64;
    shouldAutoScrollRef.current = nearBottom;
    setShowJumpToLatest(!nearBottom);
  };

  const sendPromptText = useCallback(
    async (rawText: string, clearComposer = false) => {
      const trimmed = rawText.trim();
      if (!trimmed || sendingRef.current || sending) return;
      sendingRef.current = true;
      if (clearComposer) {
        setPrompt("");
      }
      setPendingUserMessage(trimmed);
      setSending(true);
      setError(null);
      shouldAutoScrollRef.current = true;
      setShowJumpToLatest(false);
      try {
        await onSendChat(trimmed);
      } catch (err) {
        if (clearComposer) {
          setPrompt((cur) => cur || trimmed);
        }
        setError(err instanceof Error ? err.message : "Failed to send message");
      } finally {
        sendingRef.current = false;
        setSending(false);
        setPendingUserMessage(null);
      }
    },
    [onSendChat, sending]
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await sendPromptText(prompt, true);
  };

  const quickReplies = useMemo(() => {
    const castList = Object.values(project.cast ?? {});
    const hasCast = castList.length > 0;
    const currentPage =
      project.pages.find((p) => p.page_number === activePageNumber) ?? project.pages[0];
    const currentSlots = currentPage ? Object.values(currentPage.slots) : [];
    const hasUnrenderedCurrent = currentSlots.some(
      (s) => !s.renders || s.renders.length === 0
    );
    const hasRenderedCurrent = currentSlots.some((s) => (s.renders?.length ?? 0) > 0);
    const anyMissingVoice = castList.some((c) => !(c.voice_description || "").trim());

    const chips: Array<{ id: string; label: string; prompt: string }> = [];
    if (!hasCast) {
      chips.push({
        id: "draft-cast",
        label: "Draft Cast & Story",
        prompt:
          "Draft a 2-character cast & story premise for this issue: ",
      });
    }
    if (hasCast && hasUnrenderedCurrent) {
      chips.push({
        id: "write-render-page",
        label: `Write & Render P${activePageNumber}`,
        prompt: `Write dialogue, SFX, and panel prompts for Page ${activePageNumber}, then render it.`,
      });
    }
    if (hasCast && anyMissingVoice) {
      chips.push({
        id: "design-voices",
        label: "Assign Character Voices",
        prompt:
          "Assign expressive character voice descriptions for every cast member so Play Comic sounds distinct.",
      });
    }
    if (hasRenderedCurrent) {
      chips.push({
        id: "tighten-qa",
        label: "Check Art & Balloons",
        prompt: `Tighten dialogue and check visual quality on Page ${activePageNumber} (anatomy, likeness, tails, and balloons).`,
      });
    }
    if (chips.length === 0) {
      chips.push({
        id: "polish-next",
        label: `Polish P${activePageNumber}`,
        prompt: `Review Page ${activePageNumber} pacing, expressions, and balloon readability.`,
      });
    }
    return chips;
  }, [project.cast, project.pages, activePageNumber]);

  const hasPlayableContent = useMemo(
    () =>
      project.pages.some((p) =>
        Object.values(p.slots).some(
          (s) =>
            (s.renders?.length ?? 0) > 0 ||
            (s.balloons?.length ?? 0) > 0 ||
            (s.captions?.length ?? 0) > 0
        )
      ),
    [project.pages]
  );

  const handleStop = async () => {
    if (!onStopChat) return;
    sendingRef.current = false;
    setSending(false);
    setPendingUserMessage(null);
    setError(null);
    await onStopChat();
  };

  const pacingToggle = (
    <div
      data-testid="writing-pacing-toggle"
      role="group"
      aria-label="Writing pacing mode"
      className="inline-flex items-center bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08] shrink-0"
    >
      <button
        type="button"
        data-testid="writing-pacing-co-write"
        aria-pressed={writingPacing === "co_write"}
        disabled={pacingBusy}
        onClick={() => void handleSelectPacing("co_write")}
        title="Co-Write (Page-by-Page): collaborate together and write one page at a time"
        className={`min-h-[26px] px-2 rounded-md text-[10px] font-medium transition-colors cursor-pointer whitespace-nowrap ${
          writingPacing === "co_write"
            ? "bg-[#E5484D] text-white"
            : "text-[#8C93A3] hover:text-[#E6E8EC]"
        }`}
      >
        Co-Write
      </button>
      <button
        type="button"
        data-testid="writing-pacing-full-issue"
        aria-pressed={writingPacing === "full_issue"}
        disabled={pacingBusy}
        onClick={() => void handleSelectPacing("full_issue")}
        title="Full Issue: plan and script the whole issue across multi-page batches"
        className={`min-h-[26px] px-2 rounded-md text-[10px] font-medium transition-colors cursor-pointer whitespace-nowrap ${
          writingPacing === "full_issue"
            ? "bg-[#E5484D] text-white"
            : "text-[#8C93A3] hover:text-[#E6E8EC]"
        }`}
      >
        Full Issue
      </button>
    </div>
  );

  return (
    <div
      data-testid="director-chat-pane"
      className="h-full w-full min-w-0 flex flex-col bg-[#12141A] text-[#E6E8EC] min-h-0"
    >
      {/* Compact Header + Collapsible Controls */}
      <div
        className={`${
          embeddedInSlot ? "px-3 py-1.5" : "p-3"
        } border-b border-white/[0.08] space-y-2 shrink-0`}
      >
        {embeddedInSlot ? (
          <div className="space-y-1.5">
            <div
              data-testid="director-slot-focus-bar"
              className="flex items-center justify-between gap-2 min-w-0"
            >
              <div className="flex items-center gap-1.5 min-w-0 flex-wrap">
                {resolvedActiveSlotHasRender ? (
                  <span
                    data-testid="director-vision-badge"
                    className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/45 text-[10px] font-medium text-emerald-300 inline-flex items-center gap-1 shrink-0"
                  >
                    <Eye className="w-3 h-3" />
                    <span>Image Attached</span>
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded-full bg-[#181B22] border border-white/[0.08] text-[10px] text-[#8C93A3] shrink-0">
                    Unrendered panel
                  </span>
                )}
                {stream.active && (
                  <span className="px-2 py-0.5 rounded-full bg-[#181B22] border border-[#E5484D]/40 text-[10px] font-medium text-[#E6E8EC] inline-flex items-center gap-1 shrink-0">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#E5484D] animate-pulse" />
                    <span>Step {Math.max(1, stream.currentStep)}</span>
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                {pacingToggle}
                <button
                  type="button"
                  data-testid="director-controls-toggle"
                  aria-expanded={controlsOpen}
                  onClick={() => setControlsOpen((v) => !v)}
                  className="min-h-[30px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC] inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
                  title="Toggle Automation, AI Writer, Threads & Story Notes"
                >
                  <SlidersHorizontal className="w-3 h-3 text-[#E5484D]" />
                  <span>L{project.autonomy_level}</span>
                  {controlsOpen ? (
                    <ChevronDown className="w-3 h-3 text-[#8C93A3]" />
                  ) : (
                    <ChevronRight className="w-3 h-3 text-[#8C93A3]" />
                  )}
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2 min-w-0">
              <div className="flex items-center gap-2 min-w-0">
                <Sparkles className="w-4 h-4 text-[#E5484D] shrink-0" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#E6E8EC] truncate">
                  Director Chat
                </h2>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                {pacingToggle}
                <button
                  type="button"
                  data-testid="director-controls-toggle"
                  aria-expanded={controlsOpen}
                  onClick={() => setControlsOpen((v) => !v)}
                  className="min-h-[28px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC] inline-flex items-center gap-1 cursor-pointer"
                  title="Toggle Automation, AI Writer, Threads & Story Notes"
                >
                  <SlidersHorizontal className="w-3 h-3 text-[#E5484D]" />
                  <span>L{project.autonomy_level}</span>
                  {controlsOpen ? (
                    <ChevronDown className="w-3 h-3 text-[#8C93A3]" />
                  ) : (
                    <ChevronRight className="w-3 h-3 text-[#8C93A3]" />
                  )}
                </button>
              </div>
            </div>
            <div className="flex items-center justify-between gap-2 text-[10px] text-[#8C93A3]">
              <span className="px-2 py-0.5 rounded-full bg-[#181B22] border border-white/[0.08] font-medium inline-flex items-center gap-1.5 truncate">
                {stream.active ? (
                  <>
                    <span className="w-2 h-2 rounded-full bg-[#E5484D] animate-pulse shrink-0" />
                    <span className="text-[#E6E8EC] truncate">
                      Assistant · Step {Math.max(1, stream.currentStep)}
                    </span>
                  </>
                ) : (
                  <span className="truncate">
                    Comic Assistant ·{" "}
                    {writingPacing === "full_issue" ? "Full Issue" : "Co-Write (Page-by-Page)"}
                  </span>
                )}
              </span>
            </div>
          </div>
        )}

        {controlsOpen && (
          <div
            data-testid="director-controls-panel"
            className="space-y-2 pt-1 max-h-[34vh] overflow-y-auto pr-0.5"
          >
            {/* Autonomy 1-5 Slider */}
            <div className="p-2 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-1">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="autonomy-slider" className="font-medium text-[#E6E8EC]">
                  Automation Level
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
                className="w-full min-h-[32px] accent-[#E5484D] cursor-pointer"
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
                <option value="">Offline Preview (no AI writer selected)</option>
                {writerEngines.map((eng) => (
                  <option key={eng.id} value={eng.id}>
                    {eng.name} ({eng.adapter})
                  </option>
                ))}
              </select>
            </div>

        {/* Per-Project Thread Bar + Clear / Rename / Delete */}
        {(onCreateThread || onSwitchThread || onClearChat) && (
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              {renamingThread ? (
                <form
                  onSubmit={async (e) => {
                    e.preventDefault();
                    const clean = threadTitleDraft.trim();
                    if (!clean || !onRenameThread) return;
                    await onRenameThread(activeThreadId, clean);
                    setRenamingThread(false);
                  }}
                  className="flex-1 flex items-center gap-1 min-w-0"
                >
                  <input
                    type="text"
                    data-testid="chat-thread-rename-input"
                    value={threadTitleDraft}
                    onChange={(e) => setThreadTitleDraft(e.target.value)}
                    className="flex-1 min-w-0 min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-[#E5484D]/50 text-xs text-[#E6E8EC]"
                  />
                  <button
                    type="submit"
                    data-testid="chat-thread-rename-save"
                    className="min-h-[40px] px-2.5 rounded-lg bg-[#E5484D] text-white text-xs font-semibold cursor-pointer"
                  >
                    Save
                  </button>
                </form>
              ) : (
                <select
                  aria-label="Chat Thread"
                  data-testid="chat-thread-select"
                  value={activeThreadId}
                  onChange={(e) => void onSwitchThread?.(e.target.value)}
                  className="flex-1 min-w-0 min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
                >
                  {threads.map((thr) => (
                    <option key={thr.thread_id} value={thr.thread_id}>
                      {thr.title} ({thr.messages.length})
                    </option>
                  ))}
                </select>
              )}

              {onRenameThread && !renamingThread && (
                <button
                  type="button"
                  data-testid="chat-thread-rename-btn"
                  aria-label="Rename thread"
                  onClick={() => {
                    setThreadTitleDraft(activeThread?.title ?? "Main");
                    setRenamingThread(true);
                  }}
                  className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer shrink-0"
                  title="Rename active thread"
                >
                  <Pencil className="w-3.5 h-3.5" />
                </button>
              )}

              {onCreateThread && (
                <button
                  type="button"
                  data-testid="chat-thread-new"
                  onClick={() => void onCreateThread(`Thread ${threads.length + 1}`)}
                  className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer shrink-0"
                  title="Start a fresh thread"
                >
                  <Plus className="w-3.5 h-3.5 text-[#E5484D]" />
                  <span>New</span>
                </button>
              )}

              {onClearChat && (
                <button
                  type="button"
                  data-testid="chat-clear-btn"
                  disabled={activeMessages.length === 0}
                  onClick={() => {
                    if (pendingPlansCount > 0) {
                      setConfirmClearPending(true);
                    } else {
                      void onClearChat(true);
                    }
                  }}
                  className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#8C93A3] hover:text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-40 shrink-0"
                  title="Clear current thread history"
                >
                  <Eraser className="w-3.5 h-3.5" />
                  <span>Clear</span>
                </button>
              )}

              {onDeleteThread && threads.length > 1 && (
                <button
                  type="button"
                  data-testid="chat-thread-delete"
                  aria-label="Delete thread"
                  onClick={() => void onDeleteThread(activeThreadId)}
                  className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer shrink-0"
                  title="Delete active thread"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {confirmClearPending && onClearChat && (
              <div
                data-testid="chat-clear-confirm-banner"
                className="p-2 rounded-lg bg-amber-500/10 border border-amber-400/40 text-[11px] text-amber-200 flex items-center justify-between gap-2 flex-wrap"
              >
                <span>
                  Dismiss {pendingPlansCount} pending change plan(s) and clear thread?
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="chat-clear-confirm-yes"
                    onClick={async () => {
                      setConfirmClearPending(false);
                      await onClearChat(true);
                    }}
                    className="min-h-[40px] px-2.5 rounded-lg bg-[#E5484D] text-white font-semibold cursor-pointer"
                  >
                    Expire & Clear
                  </button>
                  <button
                    type="button"
                    data-testid="chat-clear-confirm-cancel"
                    onClick={() => setConfirmClearPending(false)}
                    className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Collapsible Director Notes (persistent art direction across threads) */}
        {(onSaveDirectorNotes || onDistillThread) && (
          <div className="rounded-xl bg-[#181B22] border border-white/[0.08] overflow-hidden">
            <button
              type="button"
              data-testid="director-notes-toggle"
              onClick={() => setNotesOpen((v) => !v)}
              className="w-full min-h-[40px] px-2.5 flex items-center justify-between text-xs text-[#E6E8EC] cursor-pointer"
            >
              <span className="flex items-center gap-1.5 font-medium">
                <BookOpen className="w-3.5 h-3.5 text-[#E5484D]" />
                <span>Story Notes</span>
                {(project.director_notes ?? "").trim().length > 0 && (
                  <span className="px-1.5 py-0.5 rounded bg-[#E5484D]/15 text-[#E5484D] text-[10px] font-mono">
                    Active
                  </span>
                )}
              </span>
              {notesOpen ? (
                <ChevronDown className="w-3.5 h-3.5 text-[#8C93A3]" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5 text-[#8C93A3]" />
              )}
            </button>
            {notesOpen && (
              <div className="p-2.5 pt-0 space-y-2 border-t border-white/[0.06]">
                <textarea
                  data-testid="director-notes-input"
                  rows={3}
                  value={notesDraft}
                  onChange={(e) => setNotesDraft(e.target.value)}
                  placeholder="Persistent style, lighting, or continuity rules injected into every new thread..."
                  className="w-full p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                />
                <div className="flex items-center gap-1.5 flex-wrap">
                  {onSaveDirectorNotes && (
                    <button
                      type="button"
                      disabled={notesBusy}
                      data-testid="director-notes-save"
                      onClick={async () => {
                        setNotesBusy(true);
                        try {
                          await onSaveDirectorNotes(notesDraft);
                        } finally {
                          setNotesBusy(false);
                        }
                      }}
                      className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold cursor-pointer disabled:opacity-50"
                    >
                      Save Notes
                    </button>
                  )}
                  {onDistillThread && (
                    <button
                      type="button"
                      disabled={notesBusy || activeMessages.length === 0}
                      data-testid="distill-notes-btn"
                      onClick={async () => {
                        setNotesBusy(true);
                        try {
                          await onDistillThread(activeThreadId);
                        } finally {
                          setNotesBusy(false);
                        }
                      }}
                      className="min-h-[40px] px-3 rounded-lg bg-[#0B0C0F] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] cursor-pointer disabled:opacity-40"
                    >
                      Distill Thread → Notes
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Worldbook Launcher + Depth-Injected Author's Note + Co-Write Options Toggle */}
        {(onOpenWorldbook || onSaveAuthorsNote || onToggleSuggestStoryOptions) && (
          <div className="space-y-1.5">
            <div className="flex items-center gap-1.5 flex-wrap">
              {onOpenWorldbook && (
                <button
                  type="button"
                  data-testid="director-open-worldbook-btn"
                  onClick={onOpenWorldbook}
                  className="flex-1 min-w-[120px] min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs font-medium text-[#E6E8EC] flex items-center justify-between gap-2 cursor-pointer"
                >
                  <span className="flex items-center gap-1.5">
                    <Globe className="w-3.5 h-3.5 text-[#00CEC9]" />
                    <span>Worldbook ({(project.worldbook ?? []).length})</span>
                  </span>
                </button>
              )}
              {onToggleSuggestStoryOptions && writingPacing === "co_write" && (
                <label className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC] inline-flex items-center gap-1.5 cursor-pointer shrink-0">
                  <input
                    type="checkbox"
                    data-testid="suggest-story-options-toggle"
                    checked={project.suggest_story_options ?? true}
                    onChange={(e) => void onToggleSuggestStoryOptions(e.target.checked)}
                    className="accent-[#E5484D] cursor-pointer"
                  />
                  <span>2–3 Options</span>
                </label>
              )}
            </div>

            {onSaveAuthorsNote && (
              <div className="rounded-xl bg-[#181B22] border border-white/[0.08] overflow-hidden">
                <button
                  type="button"
                  data-testid="authors-note-toggle"
                  onClick={() => setAuthorsNoteOpen((v) => !v)}
                  className="w-full min-h-[36px] px-2.5 flex items-center justify-between text-xs text-[#E6E8EC] cursor-pointer"
                >
                  <span className="flex items-center gap-1.5 font-medium">
                    <FileText className="w-3.5 h-3.5 text-[#00CEC9]" />
                    <span>Author&apos;s Note</span>
                    {authorsNoteDraft.enabled &&
                      (authorsNoteDraft.content.trim().length > 0 ||
                        authorsNoteDraft.plain_text_only) && (
                        <span className="px-1.5 py-0.5 rounded bg-[#00CEC9]/15 text-[#00CEC9] text-[10px] font-mono">
                          D{authorsNoteDraft.depth}
                        </span>
                      )}
                  </span>
                  {authorsNoteOpen ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#8C93A3]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#8C93A3]" />
                  )}
                </button>
                {authorsNoteOpen && (
                  <div className="p-2.5 pt-2 space-y-2 border-t border-white/[0.06]">
                    <textarea
                      data-testid="authors-note-input"
                      rows={2}
                      maxLength={2000}
                      value={authorsNoteDraft.content}
                      onChange={(e) =>
                        setAuthorsNoteDraft((prev) => ({ ...prev, content: e.target.value }))
                      }
                      placeholder="Short rules injected near the latest message (tone, pacing, style rules)..."
                      className="w-full p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                    />
                    <div className="flex items-center justify-between gap-2 flex-wrap text-[11px] text-[#E6E8EC]">
                      <div className="flex items-center gap-3 flex-wrap">
                        <label className="inline-flex items-center gap-1 cursor-pointer">
                          <input
                            type="checkbox"
                            data-testid="authors-note-enabled"
                            checked={authorsNoteDraft.enabled}
                            onChange={(e) =>
                              setAuthorsNoteDraft((prev) => ({ ...prev, enabled: e.target.checked }))
                            }
                            className="accent-[#00CEC9] cursor-pointer"
                          />
                          <span>On</span>
                        </label>
                        <label className="inline-flex items-center gap-1 text-[#8C93A3]">
                          <span>Depth</span>
                          <select
                            data-testid="authors-note-depth"
                            value={authorsNoteDraft.depth}
                            onChange={(e) =>
                              setAuthorsNoteDraft((prev) => ({
                                ...prev,
                                depth: Number(e.target.value),
                              }))
                            }
                            className="min-h-[28px] px-1.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                          >
                            {[0, 1, 2, 3, 4].map((d) => (
                              <option key={d} value={d}>
                                {d}
                              </option>
                            ))}
                          </select>
                        </label>
                        <label className="inline-flex items-center gap-1 cursor-pointer">
                          <input
                            type="checkbox"
                            data-testid="authors-note-plain-text"
                            checked={authorsNoteDraft.plain_text_only}
                            onChange={(e) =>
                              setAuthorsNoteDraft((prev) => ({
                                ...prev,
                                plain_text_only: e.target.checked,
                              }))
                            }
                            className="accent-[#E5484D] cursor-pointer"
                          />
                          <span>Plain text only</span>
                        </label>
                      </div>
                      <button
                        type="button"
                        disabled={authorsNoteBusy}
                        data-testid="authors-note-save"
                        onClick={async () => {
                          setAuthorsNoteBusy(true);
                          try {
                            await onSaveAuthorsNote(authorsNoteDraft);
                          } finally {
                            setAuthorsNoteBusy(false);
                          }
                        }}
                        className="min-h-[32px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-[11px] font-semibold cursor-pointer disabled:opacity-50"
                      >
                        {authorsNoteBusy ? "Saving..." : "Save Author's Note"}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
          </div>
        )}
      </div>

      {/* Chat History, Live Showrunner Stream & Interactive ActionPlan Cards */}
      <div className="relative flex-1 min-h-[160px] flex flex-col">
        <div
          ref={scrollContainerRef}
          data-testid="director-message-feed"
          onScroll={handleFeedScroll}
          className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2.5"
        >
          {activeMessages.length === 0 && !showPendingUserBubble && !showLiveStreamCard ? (
          <div className="p-4 rounded-xl bg-[#181B22]/70 border border-white/[0.08] text-xs text-[#8C93A3] space-y-1.5">
            <p className="font-medium text-[#E6E8EC]">
              Comic Assistant · {writingPacing === "full_issue" ? "Full Issue" : "Co-Write (Page-by-Page)"}
            </p>
            <p>
              Ask the assistant to brainstorm story beats, update panel prompts, switch layouts,
              render art, or run visual quality checks on{" "}
              <span className="font-mono text-[#E6E8EC]">
                P{activePageNumber}
                {activeSlotId ? ` · ${activeSlotId.toUpperCase()}` : ""}
              </span>
              .
            </p>
          </div>
        ) : (
          activeMessages.map((turn) => {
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
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="uppercase font-semibold tracking-wider text-[#E6E8EC] shrink-0">
                        {isUser ? "You" : turn.mode || "Assistant"}
                      </span>
                      {!isUser &&
                        linkedPlan &&
                        linkedPlan.status === "applied" &&
                        linkedPlan.actions.length > 0 && (
                          <span
                            data-testid={`turn-auto-applied-${turn.turn_id}`}
                            className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-400/45 text-[9px] font-mono uppercase text-emerald-200 shrink-0"
                          >
                            {!linkedPlan.requires_approval ||
                            linkedPlan.autonomy_level >= 4 ||
                            project.autonomy_level >= 4
                              ? "AUTO-APPLIED"
                              : "APPLIED"}
                          </span>
                        )}
                    </div>
                    <div className="flex items-center gap-1.5 min-w-0">
                      {turn.model && (
                        <span className="font-mono truncate">{turn.model}</span>
                      )}
                      {isUser && onClearChat && (
                        <button
                          type="button"
                          data-testid={`rewind-turn-${turn.turn_id}`}
                          aria-label="Rewind from this turn"
                          onClick={() => void onClearChat(true, turn.turn_id)}
                          className="min-h-[40px] min-w-[40px] -my-2 flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E5484D] cursor-pointer shrink-0"
                          title="Rewind chat from this turn"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  {!isUser && turn.unverified_mutation_warning && (
                    <div
                      data-testid={`turn-unverified-warning-${turn.turn_id}`}
                      className="px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-400/40 text-[11px] font-medium text-amber-200"
                    >
                      ⚠ {turn.unverified_mutation_warning}
                    </div>
                  )}

                  {isUser ? (
                    <p className="whitespace-pre-wrap break-words leading-relaxed text-[#E6E8EC]">
                      {turn.content}
                    </p>
                  ) : (
                    renderChatMarkdown(turn.content)
                  )}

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
                        <span>Activity ({turn.tool_trace.length})</span>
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
                        <span>Thinking Notes</span>
                      </button>
                      {showReasoning && (
                        <pre className="p-2 rounded-lg bg-[#181B22] text-[11px] text-[#8C93A3] whitespace-pre-wrap break-words font-mono overflow-x-auto max-w-full">
                          {turn.reasoning}
                        </pre>
                      )}
                    </div>
                  )}

                  {!isUser &&
                    ((turn.triggered_worldbook_ids?.length ?? 0) > 0 ||
                      (turn.turn_id === lastAssistantTurnId &&
                        (onSwipeTurn || (turn.swipes?.length ?? 0) > 1))) && (() => {
                      const loreIds = turn.triggered_worldbook_ids ?? [];
                      const loreTitleList = loreIds
                        .map((id) => worldbookTitleById.get(id) ?? id)
                        .join(", ");
                      const swipes = turn.swipes ?? [];
                      const swipeCount = swipes.length;
                      const activeSwipeIdx = Math.max(
                        0,
                        Math.min(Math.max(0, swipeCount - 1), turn.active_swipe_index ?? 0)
                      );
                      const isAppliedPlan =
                        linkedPlan !== null &&
                        linkedPlan.status === "applied" &&
                        linkedPlan.actions.length > 0;
                      const swipeDisabled =
                        isAppliedPlan || sending || swipeBusyTurnId === turn.turn_id;

                      return (
                        <div className="pt-1.5 border-t border-white/[0.06] flex items-center justify-between gap-2 flex-wrap text-[10px]">
                          <div className="flex items-center gap-1.5 min-w-0">
                            {loreIds.length > 0 && (
                              <span
                                data-testid={`turn-lore-pill-${turn.turn_id}`}
                                title={`Triggered Worldbook entries: ${loreTitleList}`}
                                className="px-2 py-0.5 rounded-full bg-[#00CEC9]/12 border border-[#00CEC9]/35 text-[#00CEC9] font-mono inline-flex items-center gap-1 shrink-0"
                              >
                                <Globe className="w-2.5 h-2.5" />
                                <span>Lore: {loreIds.length}</span>
                              </span>
                            )}
                          </div>
                          {turn.turn_id === lastAssistantTurnId && (
                            <div className="flex items-center gap-1 shrink-0">
                              {swipeCount > 1 && onSelectTurnSwipe && (
                                <div className="inline-flex items-center rounded-md bg-[#181B22] border border-white/[0.08]">
                                  <button
                                    type="button"
                                    data-testid="turn-swipe-prev"
                                    aria-label="Previous take"
                                    disabled={activeSwipeIdx <= 0 || sending || Boolean(swipeBusyTurnId)}
                                    onClick={async () => {
                                      setSwipeBusyTurnId(turn.turn_id);
                                      try {
                                        await onSelectTurnSwipe(
                                          activeThreadId,
                                          turn.turn_id,
                                          activeSwipeIdx - 1
                                        );
                                      } finally {
                                        setSwipeBusyTurnId(null);
                                      }
                                    }}
                                    className="min-h-[32px] min-w-[32px] inline-flex items-center justify-center text-[#E6E8EC] hover:text-[#00CEC9] disabled:opacity-35 cursor-pointer"
                                  >
                                    <ChevronLeft className="w-3 h-3" />
                                  </button>
                                  <span
                                    data-testid="turn-swipe-counter"
                                    className="px-1 font-mono text-[#8C93A3]"
                                  >
                                    {activeSwipeIdx + 1}/{swipeCount}
                                  </span>
                                  <button
                                    type="button"
                                    data-testid="turn-swipe-next"
                                    aria-label="Next take"
                                    disabled={
                                      activeSwipeIdx >= swipeCount - 1 ||
                                      sending ||
                                      Boolean(swipeBusyTurnId)
                                    }
                                    onClick={async () => {
                                      setSwipeBusyTurnId(turn.turn_id);
                                      try {
                                        await onSelectTurnSwipe(
                                          activeThreadId,
                                          turn.turn_id,
                                          activeSwipeIdx + 1
                                        );
                                      } finally {
                                        setSwipeBusyTurnId(null);
                                      }
                                    }}
                                    className="min-h-[32px] min-w-[32px] inline-flex items-center justify-center text-[#E6E8EC] hover:text-[#00CEC9] disabled:opacity-35 cursor-pointer"
                                  >
                                    <ChevronRight className="w-3 h-3" />
                                  </button>
                                </div>
                              )}
                              {onSwipeTurn && (
                                <button
                                  type="button"
                                  data-testid="turn-swipe-reroll"
                                  disabled={swipeDisabled}
                                  title={
                                    isAppliedPlan
                                      ? "Already applied edits to the comic — use Rewind instead"
                                      : "Generate an alternative take of this reply"
                                  }
                                  onClick={async () => {
                                    setSwipeBusyTurnId(turn.turn_id);
                                    setError(null);
                                    try {
                                      await onSwipeTurn(activeThreadId, turn.turn_id);
                                    } catch (err) {
                                      setError(
                                        err instanceof Error
                                          ? err.message
                                          : "Failed to generate another take"
                                      );
                                    } finally {
                                      setSwipeBusyTurnId(null);
                                    }
                                  }}
                                  className="min-h-[32px] px-2.5 rounded-md bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] inline-flex items-center gap-1 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                                >
                                  <RefreshCw
                                    className={`w-2.5 h-2.5 ${
                                      swipeBusyTurnId === turn.turn_id ? "animate-spin" : ""
                                    }`}
                                  />
                                  <span>
                                    {swipeBusyTurnId === turn.turn_id
                                      ? "Trying..."
                                      : "Try another take"}
                                  </span>
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })()}
                </div>

                {linkedPlan && (
                  <ActionPlanCard
                    key={linkedPlan.plan_id}
                    plan={linkedPlan}
                    projectAutonomyLevel={project.autonomy_level}
                    isPrimaryPreview={linkedPlan.plan_id === primaryPreviewPlanId}
                    isBusy={busyPlanId === linkedPlan.plan_id}
                    externalNotice={
                      planNotices ? (planNotices[linkedPlan.plan_id] ?? null) : undefined
                    }
                    planProgress={planProgress ? (planProgress[linkedPlan.plan_id] ?? null) : null}
                    onApprovePlan={onApprovePlan}
                    onRejectPlan={onRejectPlan}
                    onCancelPlan={onCancelPlan}
                  />
                )}
              </div>
            );
          })
        )}

        {/* Unlinked / Live ActionPlan Cards (kept above newest turn & live thinking indicator) */}
        {unlinkedPlans.map((plan) => (
          <ActionPlanCard
            key={plan.plan_id}
            plan={plan}
            projectAutonomyLevel={project.autonomy_level}
            isPrimaryPreview={plan.plan_id === primaryPreviewPlanId}
            isBusy={busyPlanId === plan.plan_id}
            externalNotice={planNotices ? (planNotices[plan.plan_id] ?? null) : undefined}
            planProgress={planProgress ? (planProgress[plan.plan_id] ?? null) : null}
            onApprovePlan={onApprovePlan}
            onRejectPlan={onRejectPlan}
            onCancelPlan={onCancelPlan}
          />
        ))}

        {/* Optimistic User Turn while Showrunner runs */}
        {showPendingUserBubble && pendingUserMessage && (
          <div
            data-testid="chat-turn-user-pending"
            className="p-2.5 rounded-xl border text-xs space-y-1.5 min-w-0 bg-[#181B22] border-white/[0.08] ml-6"
          >
            <div className="flex items-center justify-between gap-2 text-[10px] text-[#8C93A3] min-w-0">
              <span className="uppercase font-semibold tracking-wider text-[#E6E8EC] shrink-0">
                You
              </span>
              <span className="font-mono text-[#8C93A3] shrink-0">Sending...</span>
            </div>
            <p className="whitespace-pre-wrap break-words leading-relaxed text-[#E6E8EC]">
              {pendingUserMessage}
            </p>
          </div>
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
                    isLiveWorking ? "bg-[#E5484D] animate-pulse" : "bg-[#8C93A3]"
                  }`}
                />
                <span className="font-semibold text-[#E6E8EC] truncate">
                  {isLiveWorking ? "Working Live" : "Assistant Activity"} · Step{" "}
                  {Math.max(1, stream.currentStep)}
                </span>
                {isLiveWorking && (
                  <span
                    data-testid="director-elapsed-timer"
                    className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] font-mono text-[10px] text-[#E6E8EC] shrink-0"
                  >
                    {formatElapsedMs(turnStartedAt, elapsedNowMs)}
                  </span>
                )}
                {isLiveWorking && stream.stepLabel && (
                  <span
                    data-testid="showrunner-live-step-label"
                    className="px-1.5 py-0.5 rounded bg-[#E5484D]/15 border border-[#E5484D]/40 text-[10px] font-mono text-[#ff9ea2] truncate"
                  >
                    {stream.stepLabel}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <span className="font-mono text-[#8C93A3]">
                  {stream.toolCalls.length} {stream.toolCalls.length === 1 ? "step" : "steps"}
                </span>
                {isLiveWorking && onStopChat && (
                  <button
                    type="button"
                    data-testid="showrunner-live-stop"
                    onClick={() => void handleStop()}
                    className="min-h-[28px] px-2.5 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-[11px] font-semibold inline-flex items-center gap-1 cursor-pointer shrink-0"
                  >
                    <Square className="w-3 h-3 fill-current" />
                    <span>Stop</span>
                  </button>
                )}
              </div>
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

            {isLiveWorking && <ThinkingDots label={stream.stepLabel || "Thinking"} />}
          </div>
        )}
        </div>

        {showJumpToLatest && (
          <button
            type="button"
            data-testid="director-jump-latest"
            onClick={() => {
              shouldAutoScrollRef.current = true;
              setShowJumpToLatest(false);
              scrollToBottom();
            }}
            className="absolute bottom-3 right-3 px-2.5 py-1.5 rounded-full bg-[#181B22]/95 hover:bg-[#1F232C] border border-[#E5484D]/50 text-[11px] font-medium text-[#E6E8EC] shadow-lg inline-flex items-center gap-1 cursor-pointer z-10"
          >
            <ArrowDown className="w-3 h-3 text-[#E5484D]" />
            <span>Latest</span>
          </button>
        )}
      </div>

      {/* Co-Write Story Continuation Options (1-click send + pencil to edit) */}
      {latestStoryOptions.length > 0 && (
        <div
          data-testid="director-story-options"
          className="px-2.5 pt-2 pb-1 border-t border-white/[0.08] bg-[#12141A] space-y-1 shrink-0 max-h-[24vh] overflow-y-auto"
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#00CEC9]">
            Continue the Story
          </div>
          <div className="flex flex-col gap-1">
            {latestStoryOptions.map((opt, idx) => (
              <div
                key={`story-opt-${idx}`}
                className="flex items-stretch gap-1 min-w-0"
              >
                <button
                  type="button"
                  data-testid={`director-story-option-${idx}`}
                  disabled={sending}
                  onClick={() => void sendPromptText(opt, false)}
                  className="flex-1 min-w-0 text-left px-2.5 py-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/30 hover:border-[#00CEC9]/65 text-[11px] text-[#E6E8EC] leading-snug cursor-pointer disabled:opacity-45 transition-colors"
                >
                  <span className="font-mono text-[#00CEC9] mr-1.5">{idx + 1}.</span>
                  <span>{opt}</span>
                </button>
                <button
                  type="button"
                  data-testid={`director-story-option-edit-${idx}`}
                  aria-label="Edit option before sending"
                  title="Edit in composer before sending"
                  disabled={sending}
                  onClick={() => {
                    setPrompt(opt);
                    setError(null);
                    inputRef.current?.focus();
                  }}
                  className="min-w-[30px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] flex items-center justify-center cursor-pointer disabled:opacity-45 shrink-0"
                >
                  <Pencil className="w-3 h-3" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Quick-Reply Chips + Composer */}
      {(latestStoryOptions.length === 0 || (onPlayComic && hasPlayableContent)) && (
        <div
          data-testid="director-quick-replies"
          className="px-2.5 pt-2 pb-1 border-t border-white/[0.08] bg-[#12141A] flex flex-wrap items-center gap-1.5 shrink-0"
        >
          {latestStoryOptions.length === 0 &&
            quickReplies.map((chip) => (
              <button
                key={chip.id}
                type="button"
                disabled={sending}
                data-testid={`director-chip-${chip.id}`}
                onClick={() => {
                  setPrompt(chip.prompt);
                  setError(null);
                  inputRef.current?.focus();
                }}
                className="min-h-[30px] px-2.5 rounded-full bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] hover:border-[#E5484D]/60 text-[11px] font-medium text-[#E6E8EC] whitespace-nowrap disabled:opacity-45 cursor-pointer shrink-0 transition-colors"
              >
                {chip.label}
              </button>
            ))}
          {onPlayComic && hasPlayableContent && (
            <button
              type="button"
              data-testid="director-chip-play-comic"
              onClick={onPlayComic}
              className="min-h-[30px] px-2.5 rounded-full bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/50 text-[11px] font-semibold text-[#ff9ea2] whitespace-nowrap inline-flex items-center gap-1 cursor-pointer shrink-0 transition-colors"
            >
              <Play className="w-3 h-3 fill-current" />
              <span>Play Comic</span>
            </button>
          )}
        </div>
      )}

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="px-2.5 pb-2.5 pt-1 bg-[#12141A] space-y-2 shrink-0 pb-[max(10px,env(safe-area-inset-bottom))]"
      >
        {/* Visible Vision Context Pill */}
        <div className="flex items-center justify-between gap-2 min-w-0">
          <button
            type="button"
            data-testid="director-vision-context-pill"
            aria-pressed={willAttachActiveSlotImage}
            disabled={!activeSlotId || !resolvedActiveSlotHasRender}
            onClick={handleToggleAttachImage}
            title={
              !activeSlotId
                ? "Select a panel on the canvas first"
                : !resolvedActiveSlotHasRender
                  ? "Render this panel first so the assistant can inspect its image"
                  : isImageAttachEnabled
                    ? "Click to stop sending this panel image with your message"
                    : "Click to attach this panel image with your message"
            }
            className={`max-w-full px-2.5 py-1 rounded-full border text-[11px] font-medium inline-flex items-center gap-1.5 transition-colors truncate ${
              willAttachActiveSlotImage
                ? "bg-emerald-500/12 border-emerald-400/45 text-emerald-200 hover:bg-emerald-500/20 cursor-pointer"
                : activeSlotId && resolvedActiveSlotHasRender
                  ? "bg-[#181B22] border-amber-400/40 text-amber-200 hover:bg-[#1F232C] cursor-pointer"
                  : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] cursor-default"
            }`}
          >
            {willAttachActiveSlotImage ? (
              <>
                <Eye className="w-3 h-3 text-emerald-300 shrink-0" />
                <span className="truncate">
                  Seeing P{activePageNumber} · {activeSlotId!.toUpperCase()} image
                </span>
              </>
            ) : (
              <>
                <EyeOff className="w-3 h-3 shrink-0" />
                <span className="truncate">
                  Text only (no panel image attached
                  {!activeSlotId
                    ? " — no panel selected"
                    : !resolvedActiveSlotHasRender
                      ? ` — P${activePageNumber} · ${activeSlotId.toUpperCase()} not rendered`
                      : " — click to attach"}
                  )
                </span>
              </>
            )}
          </button>
        </div>

        {error && (
          <div className="p-2 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-[11px] text-[#E6E8EC] break-words">
            {error}
          </div>
        )}
        <div className="flex items-center gap-2 min-w-0">
          <input
            ref={inputRef}
            type="text"
            data-testid="director-chat-input"
            disabled={sending}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={
              sending
                ? "Assistant is working..."
                : `Ask Assistant (P${activePageNumber}${activeSlotId ? ` · ${activeSlotId.toUpperCase()}` : ""})...`
            }
            className="flex-1 min-w-0 min-h-[44px] px-3 rounded-xl bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D] disabled:opacity-55 disabled:cursor-not-allowed"
          />
          {sending && onStopChat ? (
            <button
              type="button"
              onClick={() => void handleStop()}
              data-testid="director-chat-stop"
              aria-label="Stop Assistant"
              className="min-h-[44px] px-3 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer shrink-0"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={sending || !prompt.trim()}
              data-testid="director-chat-send"
              aria-label="Send message"
              className="min-h-[44px] min-w-[44px] px-3 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-45 text-white flex items-center justify-center cursor-pointer shrink-0"
            >
              <Send className="w-4 h-4" />
            </button>
          )}
        </div>
      </form>
    </div>
  );
}

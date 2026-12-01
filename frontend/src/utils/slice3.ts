import {
  INITIAL_SHOWRUNNER_STREAM,
  reduceShowrunnerEvent,
} from "../hooks/useProjectStream";
import { isQaPassed } from "../types/api";
import type {
  ActionPlan,
  ActionPlanStatus,
  ApprovalAlert,
  ApprovalRequiredPayload,
  ApprovalScope,
  PlannedAction,
} from "../types/api";

export { INITIAL_SHOWRUNNER_STREAM, isQaPassed, reduceShowrunnerEvent };

const PLAN_STATUS_RANK: Record<ActionPlanStatus, number> = {
  proposed: 1,
  approved: 2,
  applied: 3,
  rejected: 3,
  expired: 3,
};

export function formatActionTarget(action: PlannedAction): string {
  if (action.target_page !== null && action.target_page !== undefined && action.target_slot_id) {
    return `P${action.target_page} · ${action.target_slot_id.toUpperCase()}`;
  }
  if (action.target_page !== null && action.target_page !== undefined) {
    return `P${action.target_page}`;
  }
  if (action.target_slot_id) {
    return action.target_slot_id.toUpperCase();
  }
  return "Project";
}

export function mergeActionPlans(
  persisted: ActionPlan[] | undefined,
  livePlan: ActionPlan | null
): ActionPlan[] {
  const ordered: ActionPlan[] = [];
  const indexById = new Map<string, number>();

  for (const plan of persisted ?? []) {
    if (!plan || !plan.plan_id) continue;
    const existingIdx = indexById.get(plan.plan_id);
    if (existingIdx === undefined) {
      indexById.set(plan.plan_id, ordered.length);
      ordered.push(plan);
    } else {
      ordered[existingIdx] = plan;
    }
  }

  if (livePlan && livePlan.plan_id) {
    const existingIdx = indexById.get(livePlan.plan_id);
    if (existingIdx === undefined) {
      ordered.push(livePlan);
    } else {
      const existing = ordered[existingIdx];
      const existingRank = PLAN_STATUS_RANK[existing.status] ?? 0;
      const liveRank = PLAN_STATUS_RANK[livePlan.status] ?? 0;
      if (liveRank > existingRank) {
        ordered[existingIdx] = livePlan;
      }
    }
  }

  return ordered;
}

export function statusBadgeClasses(status: ActionPlanStatus): string {
  switch (status) {
    case "applied":
      return "bg-emerald-500/15 border-emerald-500/45 text-emerald-300";
    case "approved":
      return "bg-sky-500/15 border-sky-400/45 text-sky-300";
    case "rejected":
    case "expired":
      return "bg-white/[0.04] border-white/[0.12] text-[#8C93A3]";
    case "proposed":
    default:
      return "bg-[#E5484D]/15 border-[#E5484D]/45 text-[#E5484D]";
  }
}

export function qaBadgeClasses(passed: boolean): string {
  return passed
    ? "bg-emerald-500/15 border-emerald-500/45 text-emerald-300"
    : "bg-[#E5484D]/15 border-[#E5484D]/50 text-[#E5484D]";
}

export function buildApprovalAlertFrom202(
  data: ApprovalRequiredPayload | Record<string, unknown>,
  fallbackEngineId: string
): ApprovalAlert {
  const rec = data as Record<string, unknown>;
  const detailObj =
    rec.detail && typeof rec.detail === "object" && !Array.isArray(rec.detail)
      ? (rec.detail as Record<string, unknown>)
      : null;

  const engineId = String(
    rec.engine_id ?? detailObj?.engine_id ?? fallbackEngineId ?? "protected-node"
  );
  const rawScope = rec.scope ?? detailObj?.scope;
  const scope: ApprovalScope =
    rawScope === "panel" || rawScope === "batch" || rawScope === "window"
      ? rawScope
      : "panel";

  const panelIdRaw = rec.panel_id ?? detailObj?.panel_id;
  const jobIdRaw = rec.job_id ?? detailObj?.job_id;
  const reasonRaw =
    rec.error ??
    rec.reason ??
    (typeof rec.detail === "string" ? rec.detail : undefined) ??
    detailObj?.error ??
    detailObj?.reason ??
    detailObj?.message ??
    "Protected node requires human approval";

  return {
    engine_id: engineId,
    scope,
    panel_id: typeof panelIdRaw === "string" ? panelIdRaw : null,
    job_id: typeof jobIdRaw === "string" ? jobIdRaw : null,
    reason: String(reasonRaw),
  };
}

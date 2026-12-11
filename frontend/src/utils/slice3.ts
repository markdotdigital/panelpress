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
  EngineModelEntry,
  PlannedAction,
} from "../types/api";

export function isNonImageModelName(modelName: string | null | undefined): boolean {
  const low = (modelName ?? "").trim().toLowerCase();
  if (!low) return false;
  if (low.includes("image") || low.includes("characterdesignsheet")) {
    return false;
  }
  return /(?:gpt-oss|gemma-|huihui|qwen\/qwen3|llama|mistral|deepseek|vllm-sr|d3-lite|rerank|embed|pp-ocr|whisper|hunyuan3d|kokoro|\btts\b|\basr\b)/.test(
    low
  );
}

export function filterImageCheckpoints(models: EngineModelEntry[]): EngineModelEntry[] {
  return (models ?? [])
    .filter((m) => {
      if (!m.installed) return false;
      if (m.asset_kind && m.asset_kind !== "checkpoint") return false;
      if (m.media_type === "video" || m.media_type === "text") return false;
      if (m.family === "vlm" || m.family === "llm") return false;
      const low = `${m.file} ${m.name}`.toLowerCase();
      if (isNonImageModelName(low)) {
        return false;
      }
      return true;
    })
    .sort((a, b) => {
      const aCs = a.file.toLowerCase().includes("characterdesignsheet") ? 0 : 1;
      const bCs = b.file.toLowerCase().includes("characterdesignsheet") ? 0 : 1;
      return aCs - bCs;
    });
}

export function inferModelFamilyHint(modelName: string | null | undefined): string {
  const low = (modelName ?? "").toLowerCase();
  if (!low) return "";
  if (low.includes("qwen")) return "qwen";
  if (low.includes("flux")) return "flux";
  if (low.includes("z_image") || low.includes("z-image")) return "z_image";
  if (
    low.includes("xl") ||
    low.includes("noob") ||
    low.includes("illustrious") ||
    low.includes("pony")
  ) {
    return "sdxl";
  }
  return "";
}

export function filterCompatibleLoras(
  loras: EngineModelEntry[],
  modelName: string | null | undefined
): EngineModelEntry[] {
  const installed = (loras ?? []).filter((l) => l.installed);
  const hint = inferModelFamilyHint(modelName);
  if (!hint) return installed;
  return [...installed].sort((a, b) => {
    const aFam = (a.family ?? "").toLowerCase();
    const bFam = (b.family ?? "").toLowerCase();
    const aMatch = aFam === hint || `${a.file} ${a.name}`.toLowerCase().includes(hint) ? 0 : 1;
    const bMatch = bFam === hint || `${b.file} ${b.name}`.toLowerCase().includes(hint) ? 0 : 1;
    return aMatch - bMatch;
  });
}

export function shortModelLabel(modelName: string | null | undefined): string {
  const raw = (modelName ?? "").trim();
  if (!raw) return "auto";
  const parts = raw.split("/");
  return parts[parts.length - 1] || raw;
}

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

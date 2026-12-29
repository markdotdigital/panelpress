import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ActionPlan,
  ApprovalAlert,
  ChapterProductionJob,
  EngineModelDownloadEvent,
  LiveStreamEvent,
  PageCriticReport,
  RenderProgressState,
  ShowrunnerPlanProgress,
  ShowrunnerStreamState,
  ShowrunnerToolCallEvent,
} from "../types/api";

function parseEventPageNumber(data: Record<string, unknown>): number | null {
  const raw = data.page_number;
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
    return Math.trunc(raw);
  }
  if (typeof raw === "string" && raw.trim()) {
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed > 0) {
      return Math.trunc(parsed);
    }
  }
  const panelId = typeof data.panel_id === "string" ? data.panel_id.trim() : "";
  const match = /^p(\d+)_/i.exec(panelId);
  if (match) {
    const fromPanel = Number(match[1]);
    if (Number.isFinite(fromPanel) && fromPanel > 0) {
      return Math.trunc(fromPanel);
    }
  }
  return null;
}

export function renderProgressKey(slotId: string, pageNumber?: number | null): string {
  if (typeof pageNumber === "number" && Number.isFinite(pageNumber) && pageNumber > 0) {
    return `p${Math.trunc(pageNumber)}:${slotId}`;
  }
  return slotId;
}

export function getSlotRenderProgress(
  map: Record<string, RenderProgressState>,
  pageNumber: number,
  slotId: string
): RenderProgressState | undefined {
  const scoped = map[renderProgressKey(slotId, pageNumber)];
  if (scoped) return scoped;
  const legacy = map[slotId];
  if (legacy && (legacy.page_number == null || legacy.page_number === pageNumber)) {
    return legacy;
  }
  return undefined;
}

export function reduceModelDownloadEvent(
  prev: Record<string, EngineModelDownloadEvent>,
  data: Record<string, unknown>
): Record<string, EngineModelDownloadEvent> {
  const engine_id = String(data.engine_id ?? "").trim();
  const model = String(data.model ?? "").trim();
  if (!engine_id || !model) return prev;
  const key = `${engine_id}:${model}`;
  const ev: EngineModelDownloadEvent = {
    job_id: String(data.job_id ?? ""),
    engine_id,
    model,
    status: String(data.status ?? "downloading"),
    bytes_done: Number(data.bytes_done ?? 0),
    bytes_total: Number(data.bytes_total ?? 0),
    pct: Math.max(0, Math.min(100, Number(data.pct ?? 0))),
    message: String(data.message ?? ""),
    updated_at: typeof data.updated_at === "string" ? data.updated_at : undefined,
  };
  return { ...prev, [key]: ev };
}

export const INITIAL_SHOWRUNNER_STREAM: ShowrunnerStreamState = {
  active: false,
  currentStep: 0,
  stepLabel: null,
  stepPhase: null,
  thoughts: [],
  tokens: "",
  toolCalls: [],
  latestPlan: null,
  autoApplied: false,
};

export function reduceShowrunnerEvent(
  prev: ShowrunnerStreamState,
  eventType: string,
  data: Record<string, unknown>
): ShowrunnerStreamState {
  if (
    eventType === "showrunner.step" ||
    eventType === "showrunner.thought" ||
    eventType === "showrunner.token" ||
    eventType === "showrunner.tool_call"
  ) {
    const base: ShowrunnerStreamState = prev.active
      ? prev
      : { ...INITIAL_SHOWRUNNER_STREAM, active: true };
    const rawStep = Number(data.step ?? base.currentStep);
    const step = Number.isFinite(rawStep)
      ? Math.max(0, Math.trunc(rawStep))
      : base.currentStep;
    const currentStep = Math.max(base.currentStep, step);

    if (eventType === "showrunner.step") {
      const label = typeof data.label === "string" && data.label.trim() ? data.label.trim() : null;
      const phase = typeof data.phase === "string" && data.phase.trim() ? data.phase.trim() : null;
      return {
        ...base,
        active: true,
        currentStep,
        ...(label ? { stepLabel: label } : {}),
        ...(phase ? { stepPhase: phase } : {}),
      };
    }

    if (eventType === "showrunner.thought") {
      const thought = typeof data.thought === "string" ? data.thought : "";
      const reasoning = typeof data.reasoning === "string" ? data.reasoning : null;
      if (!thought && !reasoning) {
        return { ...base, active: true, currentStep };
      }
      return {
        ...base,
        active: true,
        currentStep,
        thoughts: [...base.thoughts, { step, thought, reasoning }],
      };
    }

    if (eventType === "showrunner.token") {
      const token = typeof data.token === "string" ? data.token : "";
      if (token.length === 0) {
        return { ...base, active: true, currentStep };
      }
      return {
        ...base,
        active: true,
        currentStep,
        tokens: base.tokens + token,
      };
    }

    const tool_name =
      typeof data.tool_name === "string" && data.tool_name ? data.tool_name : "tool";
    const argumentsObj =
      data.arguments && typeof data.arguments === "object" && !Array.isArray(data.arguments)
        ? (data.arguments as Record<string, unknown>)
        : {};
    const ok = data.ok === undefined ? true : Boolean(data.ok);
    const summary = typeof data.summary === "string" ? data.summary : "";
    const kind = typeof data.kind === "string" ? data.kind : undefined;
    const entry: ShowrunnerToolCallEvent = {
      ...(typeof data.project_slug === "string"
        ? { project_slug: data.project_slug }
        : {}),
      step,
      tool_name,
      arguments: argumentsObj,
      ok,
      summary,
      ...(kind !== undefined ? { kind } : {}),
    };
    return {
      ...base,
      active: true,
      currentStep,
      toolCalls: [...base.toolCalls, entry],
    };
  }

  if (eventType === "showrunner.plan_proposed") {
    const plan =
      data.plan && typeof data.plan === "object" ? (data.plan as ActionPlan) : null;
    const autoApplied = Boolean(data.auto_applied);
    return {
      ...prev,
      active: false,
      stepLabel: null,
      stepPhase: null,
      latestPlan: plan,
      autoApplied,
    };
  }

  return prev;
}

export interface StreamHandlers {
  onProjectRefresh: () => void;
  onEnginesRefresh: () => void;
  onCompositeBust: () => void;
  onToast: (kind: "info" | "success" | "warning" | "error", message: string) => void;
  onShowrunnerPlan?: (plan: ActionPlan, autoApplied: boolean) => void;
  onPageCriticCompleted?: (pageNumber: number, report: PageCriticReport | null) => void;
}

export function useProjectStream(
  slug: string | null,
  handlers: StreamHandlers
) {
  const [connected, setConnected] = useState(false);
  const [renderProgress, setRenderProgress] = useState<Record<string, RenderProgressState>>({});
  const [approvalAlert, setApprovalAlert] = useState<ApprovalAlert | null>(null);
  const [modelDownloads, setModelDownloads] = useState<Record<string, EngineModelDownloadEvent>>({});
  const [planProgress, setPlanProgress] = useState<Record<string, ShowrunnerPlanProgress>>({});
  const [chapterJob, setChapterJob] = useState<ChapterProductionJob | null>(null);
  const [showrunnerStream, setShowrunnerStream] = useState<ShowrunnerStreamState>(
    INITIAL_SHOWRUNNER_STREAM
  );
  const [liveEvents, setLiveEvents] = useState<LiveStreamEvent[]>([]);
  const clearLiveEvents = useCallback(() => setLiveEvents([]), []);

  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;
  const seenEventIdsRef = useRef<Set<string>>(new Set());
  const lastEventIdRef = useRef<number | null>(null);
  const turnActiveRef = useRef<boolean>(false);
  const turnSettledRef = useRef<boolean>(false);
  const activeTurnIdRef = useRef<string | null>(null);
  const completedTurnIdsRef = useRef<Set<string>>(new Set());

  const beginShowrunnerTurn = useCallback((turnId?: string) => {
    turnActiveRef.current = true;
    turnSettledRef.current = false;
    activeTurnIdRef.current = turnId ?? null;
    setShowrunnerStream({ ...INITIAL_SHOWRUNNER_STREAM, active: true });
  }, []);

  const completeShowrunnerTurn = useCallback((clearTrace = true, turnId?: string) => {
    const resolvedTurnId = turnId ?? activeTurnIdRef.current;
    if (resolvedTurnId) {
      completedTurnIdsRef.current.add(resolvedTurnId);
    }
    if (
      turnId &&
      activeTurnIdRef.current &&
      turnId !== activeTurnIdRef.current
    ) {
      return;
    }
    turnActiveRef.current = false;
    turnSettledRef.current = true;
    activeTurnIdRef.current = null;
    if (clearTrace) {
      setShowrunnerStream(INITIAL_SHOWRUNNER_STREAM);
    } else {
      setShowrunnerStream((prev) => ({
        ...prev,
        active: false,
        stepLabel: null,
        stepPhase: null,
      }));
    }
  }, []);

  const resetShowrunnerStream = useCallback(() => {
    turnActiveRef.current = false;
    turnSettledRef.current = false;
    activeTurnIdRef.current = null;
    completedTurnIdsRef.current.clear();
    setShowrunnerStream(INITIAL_SHOWRUNNER_STREAM);
  }, []);

  const setOptimisticRenderProgress = useCallback(
    (pageNumber: number, slotId: string, patch: Partial<RenderProgressState>) => {
      const key = renderProgressKey(slotId, pageNumber);
      setRenderProgress((prev) => {
        const cur = prev[key];
        const status = patch.status ?? cur?.status ?? "starting";
        return {
          ...prev,
          [key]: {
            job_id: patch.job_id ?? cur?.job_id ?? "",
            slot_id: slotId,
            panel_id: patch.panel_id ?? cur?.panel_id ?? `p${Math.trunc(pageNumber)}_${slotId}`,
            page_number: pageNumber,
            step: patch.step ?? cur?.step ?? 0,
            total_steps: patch.total_steps ?? cur?.total_steps ?? 0,
            stage:
              patch.stage ??
              cur?.stage ??
              (status === "queued" ? "Queued" : "Starting…"),
            preview_b64_jpeg: patch.preview_b64_jpeg ?? cur?.preview_b64_jpeg,
            status,
            started_at: patch.started_at ?? cur?.started_at ?? Date.now(),
            engine_id: patch.engine_id !== undefined ? patch.engine_id : cur?.engine_id,
            engine_name:
              patch.engine_name !== undefined ? patch.engine_name : cur?.engine_name,
            model: patch.model !== undefined ? patch.model : cur?.model,
          },
        };
      });
    },
    []
  );

  const clearSlotRenderProgress = useCallback((pageNumber: number, slotId: string) => {
    const key = renderProgressKey(slotId, pageNumber);
    setRenderProgress((prev) => {
      if (!(key in prev) && !(slotId in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      delete next[slotId];
      return next;
    });
  }, []);

  useEffect(() => {
    seenEventIdsRef.current.clear();
    lastEventIdRef.current = null;
    turnActiveRef.current = false;
    turnSettledRef.current = false;
    activeTurnIdRef.current = null;
    completedTurnIdsRef.current.clear();
    setRenderProgress({});
    setApprovalAlert(null);
    setModelDownloads({});
    setShowrunnerStream(INITIAL_SHOWRUNNER_STREAM);
    setLiveEvents([]);

    if (!slug) {
      setConnected(false);
      return;
    }

    let es: EventSource | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      if (es) {
        es.close();
      }
      const query =
        lastEventIdRef.current !== null
          ? `?last_event_id=${encodeURIComponent(String(lastEventIdRef.current))}`
          : "";
      const url = `/api/projects/${encodeURIComponent(slug)}/stream${query}`;
      es = new EventSource(url);

      es.onopen = () => {
        setConnected(true);
      };

      es.onerror = () => {
        setConnected(false);
      };

      const parseAndAccept = (ev: MessageEvent): Record<string, unknown> | null => {
        if (ev.lastEventId) {
          if (seenEventIdsRef.current.has(ev.lastEventId)) {
            return null;
          }
          if (seenEventIdsRef.current.size >= 1000) {
            let trimmed = 0;
            for (const key of seenEventIdsRef.current) {
              seenEventIdsRef.current.delete(key);
              trimmed += 1;
              if (trimmed >= 500) break;
            }
          }
          seenEventIdsRef.current.add(ev.lastEventId);
          const numericId = Number(ev.lastEventId);
          if (Number.isFinite(numericId)) {
            lastEventIdRef.current =
              lastEventIdRef.current === null
                ? numericId
                : Math.max(lastEventIdRef.current, numericId);
          }
        }

        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(ev.data) as Record<string, unknown>;
        } catch {
          return null;
        }
        if (
          typeof parsed.project_slug === "string" &&
          parsed.project_slug.length > 0 &&
          parsed.project_slug !== slug
        ) {
          return null;
        }
        const evType = ev.type || "message";
        if (evType !== "showrunner.token" && evType !== "render.preview") {
          const compact: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(parsed)) {
            if (k === "preview_b64_jpeg") continue;
            compact[k] = v;
          }
          const entry: LiveStreamEvent = {
            id: ev.lastEventId || `${evType}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            event: evType,
            ts: new Date().toISOString(),
            data: compact,
          };
          setLiveEvents((prev) => [entry, ...prev].slice(0, 60));
        }
        return parsed;
      };

      es.addEventListener("render.signpost", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        if (!slotId) return;
        const pageNum = parseEventPageNumber(data);
        const key = renderProgressKey(slotId, pageNum);
        const panelId =
          typeof data.panel_id === "string" && data.panel_id.trim()
            ? data.panel_id.trim()
            : null;
        const eventEngineId =
          typeof data.engine_id === "string" && data.engine_id.trim()
            ? data.engine_id.trim()
            : null;
        const eventEngineName =
          typeof data.engine_name === "string" && data.engine_name.trim()
            ? data.engine_name.trim()
            : null;
        const eventModel =
          typeof data.model === "string" && data.model.trim()
            ? data.model.trim()
            : null;
        setRenderProgress((prev) => ({
          ...prev,
          [key]: {
            job_id: String(data.job_id ?? ""),
            slot_id: slotId,
            panel_id: panelId ?? prev[key]?.panel_id ?? null,
            page_number: pageNum ?? prev[key]?.page_number ?? null,
            step: Number(data.step ?? 0),
            total_steps: Number(data.total_steps ?? 1),
            stage: String(data.stage ?? "rendering"),
            preview_b64_jpeg: prev[key]?.preview_b64_jpeg,
            status: "rendering",
            started_at: prev[key]?.started_at ?? Date.now(),
            engine_id: eventEngineId ?? prev[key]?.engine_id ?? null,
            engine_name: eventEngineName ?? prev[key]?.engine_name ?? null,
            model: eventModel ?? prev[key]?.model ?? null,
          },
        }));
      });

      es.addEventListener("render.preview", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        const b64 = typeof data.preview_b64_jpeg === "string" ? data.preview_b64_jpeg : undefined;
        if (!slotId || !b64) return;
        const pageNum = parseEventPageNumber(data);
        const key = renderProgressKey(slotId, pageNum);
        const panelId =
          typeof data.panel_id === "string" && data.panel_id.trim()
            ? data.panel_id.trim()
            : null;
        setRenderProgress((prev) => ({
          ...prev,
          [key]: {
            job_id: String(data.job_id ?? prev[key]?.job_id ?? ""),
            slot_id: slotId,
            panel_id: panelId ?? prev[key]?.panel_id ?? null,
            page_number: pageNum ?? prev[key]?.page_number ?? null,
            step: prev[key]?.step ?? 0,
            total_steps: prev[key]?.total_steps ?? 1,
            stage: prev[key]?.stage ?? "preview",
            preview_b64_jpeg: b64,
            status: "rendering",
            started_at: prev[key]?.started_at ?? Date.now(),
            engine_id: prev[key]?.engine_id ?? null,
            engine_name: prev[key]?.engine_name ?? null,
            model: prev[key]?.model ?? null,
          },
        }));
      });

      es.addEventListener("render.completed", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        const pageNum = parseEventPageNumber(data);
        if (slotId) {
          setRenderProgress((prev) => {
            const next = { ...prev };
            delete next[renderProgressKey(slotId, pageNum)];
            delete next[slotId];
            return next;
          });
        }
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
        if (slotId) {
          handlersRef.current.onToast("success", `Render completed (${slotId})`);
        }
      });

      es.addEventListener("render.failed", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        const pageNum = parseEventPageNumber(data);
        if (slotId) {
          setRenderProgress((prev) => {
            const next = { ...prev };
            delete next[renderProgressKey(slotId, pageNum)];
            delete next[slotId];
            return next;
          });
        }
        const errMsg = String(data.error ?? "Render failed");
        handlersRef.current.onToast("error", slotId ? `${slotId}: ${errMsg}` : errMsg);
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("page.composited", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("page.critic_completed", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const pageNum = parseEventPageNumber(data);
        const rawReport =
          data.report && typeof data.report === "object"
            ? (data.report as PageCriticReport)
            : data.critic_report && typeof data.critic_report === "object"
            ? (data.critic_report as PageCriticReport)
            : null;
        if (pageNum !== null) {
          if (rawReport) {
            setChapterJob((prev) =>
              prev
                ? {
                    ...prev,
                    page_critic_reports: {
                      ...(prev.page_critic_reports ?? {}),
                      [pageNum]: rawReport,
                    },
                  }
                : prev
            );
          }
          handlersRef.current.onPageCriticCompleted?.(pageNum, rawReport);
        }
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("cast_sheet.auto_generating", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        const profileName = String(data.profile_name ?? data.profile_id ?? "character");
        if (!slotId) return;
        const pageNum = parseEventPageNumber(data);
        const key = renderProgressKey(slotId, pageNum);
        const panelId =
          typeof data.panel_id === "string" && data.panel_id.trim()
            ? data.panel_id.trim()
            : null;
        setRenderProgress((prev) => ({
          ...prev,
          [key]: {
            job_id: String(data.job_id ?? prev[key]?.job_id ?? ""),
            slot_id: slotId,
            panel_id: panelId ?? prev[key]?.panel_id ?? null,
            page_number: pageNum ?? prev[key]?.page_number ?? null,
            step: prev[key]?.step ?? 0,
            total_steps: prev[key]?.total_steps ?? 0,
            stage: `Generating character sheet: ${profileName}…`,
            preview_b64_jpeg: prev[key]?.preview_b64_jpeg,
            status: "rendering",
            started_at: prev[key]?.started_at ?? Date.now(),
            engine_id: prev[key]?.engine_id ?? null,
            engine_name: prev[key]?.engine_name ?? null,
            model: prev[key]?.model ?? null,
          },
        }));
      });

      es.addEventListener("cast_sheet.generated", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("location_sheet.generated", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("chapter.progress", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        if (data.job && typeof data.job === "object") {
          setChapterJob(data.job as ChapterProductionJob);
        }
      });

      es.addEventListener("chapter.paused", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        if (data.job && typeof data.job === "object") {
          const job = data.job as ChapterProductionJob;
          setChapterJob(job);
          if (job.status === "paused_approval") {
            handlersRef.current.onEnginesRefresh();
            handlersRef.current.onToast(
              "warning",
              job.paused_reason || "Chapter queue paused waiting for engine approval"
            );
          }
        }
      });

      es.addEventListener("chapter.completed", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        if (data.job && typeof data.job === "object") {
          setChapterJob(data.job as ChapterProductionJob);
        }
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
        handlersRef.current.onToast("success", "Chapter production complete");
      });

      es.addEventListener("engine.approval_required", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const engineId = String(data.engine_id ?? "");
        const reason = String(data.reason ?? "Protected node requires human approval");
        const scope = (data.scope as ApprovalAlert["scope"]) || "panel";
        setApprovalAlert((prev) => ({
          engine_id: engineId,
          scope,
          job_id: data.job_id ? String(data.job_id) : null,
          panel_id: data.panel_id ? String(data.panel_id) : null,
          reason,
          retrySlot: prev?.engine_id === engineId ? prev.retrySlot : undefined,
          retryPlan: prev?.engine_id === engineId ? prev.retryPlan : undefined,
          retryQa: prev?.engine_id === engineId ? prev.retryQa : undefined,
        }));
        handlersRef.current.onEnginesRefresh();
        handlersRef.current.onToast("warning", `Approval needed: ${engineId || "engine"}`);
      });

      es.addEventListener("engine.status", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        handlersRef.current.onEnginesRefresh();
      });

      es.addEventListener("engine.model_download", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        setModelDownloads((prev) => reduceModelDownloadEvent(prev, data));
        const st = String(data.status ?? "");
        const modelName = String(data.model ?? "");
        if (st === "completed") {
          handlersRef.current.onEnginesRefresh();
          handlersRef.current.onToast("success", `Installed model ${modelName}`);
        } else if (st === "failed") {
          handlersRef.current.onToast(
            "error",
            `Model download failed (${modelName}): ${String(data.message ?? "error")}`
          );
        }
      });

      for (const srEvent of [
        "showrunner.step",
        "showrunner.thought",
        "showrunner.token",
        "showrunner.tool_call",
      ] as const) {
        es.addEventListener(srEvent, (ev) => {
          const data = parseAndAccept(ev as MessageEvent);
          if (!data) return;
          if (!turnActiveRef.current) {
            return;
          }
          const evTurnId =
            typeof data.turn_id === "string" && data.turn_id.length > 0
              ? data.turn_id
              : null;
          if (evTurnId && completedTurnIdsRef.current.has(evTurnId)) {
            return;
          }
          if (
            activeTurnIdRef.current &&
            evTurnId &&
            evTurnId !== activeTurnIdRef.current
          ) {
            return;
          }
          setShowrunnerStream((prev) => reduceShowrunnerEvent(prev, srEvent, data));
        });
      }

      es.addEventListener("showrunner.plan_proposed", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const evTurnId =
          typeof data.turn_id === "string" && data.turn_id.length > 0
            ? data.turn_id
            : null;
        if (evTurnId) {
          completedTurnIdsRef.current.add(evTurnId);
        }
        const isMismatchedForActiveTurn = Boolean(
          turnActiveRef.current &&
            activeTurnIdRef.current &&
            evTurnId !== activeTurnIdRef.current
        );
        if (!isMismatchedForActiveTurn) {
          turnActiveRef.current = false;
          turnSettledRef.current = true;
          activeTurnIdRef.current = null;
          setShowrunnerStream((prev) =>
            reduceShowrunnerEvent(prev, "showrunner.plan_proposed", data)
          );
        }
        if (data.plan && typeof data.plan === "object") {
          handlersRef.current.onShowrunnerPlan?.(
            data.plan as ActionPlan,
            Boolean(data.auto_applied)
          );
        }
        if (data.auto_applied) {
          handlersRef.current.onCompositeBust();
        }
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("showrunner.plan_progress", (ev) => {
        const data = parseAndAccept(ev as MessageEvent);
        if (!data) return;
        const pid = String(data.plan_id ?? "").trim();
        if (!pid) return;
        const st = String(data.status ?? "running") as ShowrunnerPlanProgress["status"];
        if (st === "running") {
          setPlanProgress((prev) => ({
            ...prev,
            [pid]: {
              project_slug: typeof data.project_slug === "string" ? data.project_slug : undefined,
              plan_id: pid,
              action_index: Number(data.action_index ?? 1),
              total_actions: Number(data.total_actions ?? 1),
              action_id: typeof data.action_id === "string" ? data.action_id : undefined,
              summary: typeof data.summary === "string" ? data.summary : undefined,
              status: "running",
            },
          }));
        } else {
          setPlanProgress((prev) => {
            if (!(pid in prev)) return prev;
            const next = { ...prev };
            delete next[pid];
            return next;
          });
        }
      });
      for (const extraEv of [
        "video.export.progress",
        "video.export.completed",
        "slot.shootout.progress",
        "slot.shootout.completed",
        "showrunner.cancelled",
        "engine.memory_handoff",
      ] as const) {
        es.addEventListener(extraEv, (ev) => {
          parseAndAccept(ev as MessageEvent);
        });
      }
    };

    connect();

    const handleResume = () => {
      if (document.visibilityState === "visible") {
        handlersRef.current.onProjectRefresh();
        handlersRef.current.onEnginesRefresh();
        if (es && es.readyState === EventSource.CLOSED) {
          connect();
        }
      }
    };

    document.addEventListener("visibilitychange", handleResume);
    window.addEventListener("pageshow", handleResume);

    return () => {
      closed = true;
      document.removeEventListener("visibilitychange", handleResume);
      window.removeEventListener("pageshow", handleResume);
      if (es) {
        es.close();
      }
      setConnected(false);
      seenEventIdsRef.current.clear();
      lastEventIdRef.current = null;
      turnActiveRef.current = false;
      turnSettledRef.current = false;
      activeTurnIdRef.current = null;
      completedTurnIdsRef.current.clear();
      setRenderProgress({});
      setApprovalAlert(null);
      setModelDownloads({});
      setPlanProgress({});
      setChapterJob(null);
      setShowrunnerStream(INITIAL_SHOWRUNNER_STREAM);
      setLiveEvents([]);
    };
  }, [slug]);

  return {
    connected,
    renderProgress,
    setRenderProgress,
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
  };
}

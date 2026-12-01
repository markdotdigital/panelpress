import { useEffect, useRef, useState } from "react";
import type { ApprovalAlert, RenderProgressState } from "../types/api";

export interface StreamHandlers {
  onProjectRefresh: () => void;
  onEnginesRefresh: () => void;
  onCompositeBust: () => void;
  onToast: (kind: "info" | "success" | "warning" | "error", message: string) => void;
}

export function useProjectStream(
  slug: string | null,
  handlers: StreamHandlers
) {
  const [connected, setConnected] = useState(false);
  const [renderProgress, setRenderProgress] = useState<Record<string, RenderProgressState>>({});
  const [approvalAlert, setApprovalAlert] = useState<ApprovalAlert | null>(null);

  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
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
      const url = `/api/projects/${encodeURIComponent(slug)}/stream`;
      es = new EventSource(url);

      es.onopen = () => {
        setConnected(true);
      };

      es.onerror = () => {
        setConnected(false);
      };

      const parseJson = (ev: MessageEvent): Record<string, unknown> | null => {
        try {
          return JSON.parse(ev.data) as Record<string, unknown>;
        } catch {
          return null;
        }
      };

      es.addEventListener("render.signpost", (ev) => {
        const data = parseJson(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        if (!slotId) return;
        setRenderProgress((prev) => ({
          ...prev,
          [slotId]: {
            job_id: String(data.job_id ?? ""),
            slot_id: slotId,
            step: Number(data.step ?? 0),
            total_steps: Number(data.total_steps ?? 1),
            stage: String(data.stage ?? "rendering"),
            preview_b64_jpeg: prev[slotId]?.preview_b64_jpeg,
          },
        }));
      });

      es.addEventListener("render.preview", (ev) => {
        const data = parseJson(ev as MessageEvent);
        if (!data) return;
        const slotId = String(data.slot_id ?? "");
        const b64 = typeof data.preview_b64_jpeg === "string" ? data.preview_b64_jpeg : undefined;
        if (!slotId || !b64) return;
        setRenderProgress((prev) => ({
          ...prev,
          [slotId]: {
            job_id: String(data.job_id ?? prev[slotId]?.job_id ?? ""),
            slot_id: slotId,
            step: prev[slotId]?.step ?? 0,
            total_steps: prev[slotId]?.total_steps ?? 1,
            stage: prev[slotId]?.stage ?? "preview",
            preview_b64_jpeg: b64,
          },
        }));
      });

      es.addEventListener("render.completed", (ev) => {
        const data = parseJson(ev as MessageEvent);
        const slotId = String(data?.slot_id ?? "");
        if (slotId) {
          setRenderProgress((prev) => {
            const next = { ...prev };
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
        const data = parseJson(ev as MessageEvent);
        const slotId = String(data?.slot_id ?? "");
        if (slotId) {
          setRenderProgress((prev) => {
            const next = { ...prev };
            delete next[slotId];
            return next;
          });
        }
        const errMsg = String(data?.error ?? "Render failed");
        handlersRef.current.onToast("error", slotId ? `${slotId}: ${errMsg}` : errMsg);
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("page.composited", () => {
        handlersRef.current.onCompositeBust();
        handlersRef.current.onProjectRefresh();
      });

      es.addEventListener("engine.approval_required", (ev) => {
        const data = parseJson(ev as MessageEvent);
        if (!data) return;
        const engineId = String(data.engine_id ?? "");
        const reason = String(data.reason ?? "Protected node requires human approval");
        const scope = (data.scope as ApprovalAlert["scope"]) || "panel";
        setApprovalAlert({
          engine_id: engineId,
          scope,
          job_id: data.job_id ? String(data.job_id) : null,
          panel_id: data.panel_id ? String(data.panel_id) : null,
          reason,
        });
        handlersRef.current.onEnginesRefresh();
        handlersRef.current.onToast("warning", `Approval needed: ${engineId || "engine"}`);
      });

      es.addEventListener("engine.status", () => {
        handlersRef.current.onEnginesRefresh();
      });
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
    };
  }, [slug]);

  return {
    connected,
    renderProgress,
    setRenderProgress,
    approvalAlert,
    setApprovalAlert,
  };
}

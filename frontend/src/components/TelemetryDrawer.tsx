import { useCallback, useEffect, useState } from "react";
import { Activity, RefreshCw, Trash2, X } from "lucide-react";
import { clearRecentTelemetry, fetchRecentTelemetry } from "../api/client";
import type { ProjectState, TelemetryEvent } from "../types/api";

interface TelemetryDrawerProps {
  open: boolean;
  onClose: () => void;
  activeProject: ProjectState | null;
  onToggleProjectTelemetry?: (slug: string, enabled: boolean) => Promise<void>;
}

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

function summarizeChips(ev: TelemetryEvent): Array<{ label: string; warn?: boolean }> {
  const chips: Array<{ label: string; warn?: boolean }> = [];
  if (typeof ev.page_number === "number") chips.push({ label: `p${ev.page_number}` });
  if (typeof ev.slot_id === "string" && ev.slot_id) chips.push({ label: ev.slot_id.toUpperCase() });
  if (typeof ev.model === "string" && ev.model) {
    chips.push({ label: ev.model.split("/").pop() || ev.model });
  }
  if (typeof ev.seed === "number") chips.push({ label: `seed ${ev.seed}` });
  if (typeof ev.qa_score === "number") {
    chips.push({
      label: `QA ${ev.qa_score}${ev.qa_passed === false ? " FAIL" : ""}`,
      warn: ev.qa_passed === false,
    });
  }
  if (typeof ev.steps === "number") chips.push({ label: `${ev.steps} steps` });
  if (typeof ev.tool_calls === "number") chips.push({ label: `${ev.tool_calls} tools` });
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
}: TelemetryDrawerProps) {
  const [scope, setScope] = useState<"project" | "all">(activeProject ? "project" : "all");
  const [events, setEvents] = useState<TelemetryEvent[]>([]);
  const [loading, setLoading] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [toggling, setToggling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const effectiveSlug = scope === "project" && activeProject ? activeProject.slug : null;

  const loadEvents = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchRecentTelemetry({
        slug: effectiveSlug,
        limit: 100,
      });
      setEvents(res.events ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load activity log");
    } finally {
      setLoading(false);
    }
  }, [effectiveSlug]);

  useEffect(() => {
    if (!open) return;
    if (!activeProject && scope === "project") {
      setScope("all");
      return;
    }
    void loadEvents();
  }, [open, activeProject, scope, loadEvents]);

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

  return (
    <div
      data-testid="telemetry-drawer"
      role="dialog"
      aria-modal="true"
      aria-label="Activity Log"
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex justify-end"
    >
      <div className="w-full max-w-lg h-full bg-[#12141A] border-l border-white/[0.08] shadow-2xl flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Activity className="w-4 h-4 text-[#00CEC9] shrink-0" />
            <h2 className="text-sm font-semibold text-[#E6E8EC] truncate">
              Activity &amp; Telemetry
            </h2>
            <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
              {events.length}
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close activity drawer"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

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
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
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
                <Trash2 className="w-3.5 h-3.5" />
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
    </div>
  );
}

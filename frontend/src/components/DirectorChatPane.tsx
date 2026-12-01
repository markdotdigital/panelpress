import { useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Cpu,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import type {
  ActionPlan,
  AutonomyLevel,
  EngineEntry,
  ProjectState,
} from "../types/api";

interface DirectorChatPaneProps {
  project: ProjectState;
  engines: EngineEntry[];
  activePageNumber: number;
  activeSlotId: string | null;
  lastPlanPreview: ActionPlan | null;
  onChangeAutonomy: (level: AutonomyLevel) => Promise<void>;
  onChangeWriterEngine: (engineId: string | null) => Promise<void>;
  onSendChat: (prompt: string) => Promise<void>;
}

const AUTONOMY_HINTS: Record<AutonomyLevel, string> = {
  1: "L1: Plan-then-apply everything (all mutations require 1-tap Apply).",
  2: "L2: Auto-apply draft text/prompt edits; approve renders & layout.",
  3: "L3: Auto-render empty/draft slots; approve rerolls, batches & locks.",
  4: "L4: Auto-execute draft batches/rerolls; approve locks & Protected Nodes.",
  5: "L5: Full draft autonomy + VLM QA; always approve locks & Protected Nodes.",
};

export function DirectorChatPane({
  project,
  engines,
  activePageNumber,
  activeSlotId,
  lastPlanPreview,
  onChangeAutonomy,
  onChangeWriterEngine,
  onSendChat,
}: DirectorChatPaneProps) {
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);

  const writerEngines = engines.filter(
    (e) => e.enabled && (e.role === "writer" || e.role === "both")
  );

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
      className="h-full w-full flex flex-col bg-[#12141A] text-[#E6E8EC] min-h-0"
    >
      {/* Header + Autonomy Slider + Writer Engine Selector */}
      <div className="p-3 border-b border-white/[0.08] space-y-2.5 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="w-4 h-4 text-[#E5484D] shrink-0" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#E6E8EC] truncate">
              Director Chat
            </h2>
          </div>
          <span className="px-2 py-0.5 rounded-full bg-[#181B22] border border-white/[0.08] text-[10px] font-medium text-[#8C93A3] shrink-0">
            Slice 3 Preview — Manual Apply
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
        <div className="flex items-center gap-2">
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

      {/* Chat History & Inspectable ActionPlan Card */}
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2.5">
        {project.chat_history.length === 0 ? (
          <div className="p-4 rounded-xl bg-[#181B22]/70 border border-white/[0.08] text-xs text-[#8C93A3] space-y-1.5">
            <p className="font-medium text-[#E6E8EC]">Non-Mutating Writer Workbench</p>
            <p>
              Ask the Director to outline pacing, draft 4-chunk panel prompts, or inspect{" "}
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
            return (
              <div
                key={turn.turn_id}
                data-testid={`chat-turn-${turn.role}`}
                className={`p-2.5 rounded-xl border text-xs space-y-1.5 ${
                  isUser
                    ? "bg-[#181B22] border-white/[0.08] ml-6"
                    : "bg-[#0B0C0F] border-white/[0.08] mr-2"
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[10px] text-[#8C93A3]">
                  <span className="uppercase font-semibold tracking-wider text-[#E6E8EC]">
                    {isUser ? "Director Note" : turn.mode || "Assistant"}
                  </span>
                  {turn.model && <span className="font-mono truncate">{turn.model}</span>}
                </div>
                <p className="whitespace-pre-wrap leading-relaxed text-[#E6E8EC]">
                  {turn.content}
                </p>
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
                      <pre className="p-2 rounded-lg bg-[#181B22] text-[11px] text-[#8C93A3] whitespace-pre-wrap font-mono overflow-x-auto">
                        {turn.reasoning}
                      </pre>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}

        {/* Inspectable Slice 3 Plan-Then-Apply Preview Card */}
        {lastPlanPreview && (
          <div
            data-testid="plan-preview-card"
            className="p-3 rounded-xl bg-[#181B22] border border-[#E5484D]/45 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <ShieldAlert className="w-4 h-4 text-[#E5484D]" />
                <span className="text-xs font-semibold text-[#E6E8EC]">
                  ActionPlan Preview
                </span>
              </div>
              <span className="px-2 py-0.5 rounded-full bg-[#0B0C0F] border border-white/[0.08] text-[10px] font-mono text-[#E5484D]">
                {lastPlanPreview.status} · L{lastPlanPreview.autonomy_level}
              </span>
            </div>
            <p className="text-xs text-[#E6E8EC]">{lastPlanPreview.summary}</p>
            <div className="text-[11px] text-[#8C93A3] space-y-1">
              <div>Plan ID: {lastPlanPreview.plan_id}</div>
              {lastPlanPreview.approval_reasons.map((reason, idx) => (
                <div key={idx} className="text-[#8C93A3]">
                  • {reason}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="p-2.5 border-t border-white/[0.08] bg-[#12141A] space-y-2 shrink-0 pb-[max(10px,env(safe-area-inset-bottom))]"
      >
        {error && (
          <div className="p-2 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-[11px] text-[#E6E8EC]">
            {error}
          </div>
        )}
        <div className="flex items-center gap-2">
          <input
            type="text"
            data-testid="director-chat-input"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={`Ask Director (P${activePageNumber}${activeSlotId ? ` · ${activeSlotId}` : ""})...`}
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

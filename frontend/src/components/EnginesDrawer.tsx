import { useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Download,
  Layers,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  ShieldOff,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type {
  AdapterType,
  ApprovalScope,
  EngineEntry,
  EngineModelDownloadEvent,
  EngineModelEntry,
  EngineModelsResponse,
  EngineRole,
} from "../types/api";
import * as api from "../api/client";
import type { CreateEngineInput } from "../api/client";

interface EnginesDrawerProps {
  open: boolean;
  onClose: () => void;
  engines: EngineEntry[];
  modelDownloads?: Record<string, EngineModelDownloadEvent>;
  onProbeEngine: (engineId: string) => Promise<void>;
  onToggleEnabled: (engineId: string, enabled: boolean) => Promise<void>;
  onDeleteEngine: (engineId: string) => Promise<void>;
  onCreateEngine: (input: CreateEngineInput) => Promise<void>;
  onApproveEngine: (
    engineId: string,
    scope: Exclude<ApprovalScope, "none">,
    durationMinutes: number
  ) => Promise<void>;
  onRevokeApproval: (engineId: string) => Promise<void>;
  onFetchModels?: (engineId: string, refreshCatalog?: boolean) => Promise<EngineModelsResponse>;
  onLoadModel?: (engineId: string, model: string) => Promise<void>;
  onUnloadModel?: (engineId: string) => Promise<void>;
  onDownloadModel?: (engineId: string, model: EngineModelEntry) => Promise<void>;
}

const ADAPTER_META: Record<
  AdapterType,
  { label: string; defaultRole: EngineRole; roles: EngineRole[]; placeholder: string }
> = {
  draw_things_grpc: {
    label: "Draw Things (gRPC)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "workstation.local:7859",
  },
  tiiny_ai: {
    label: "Tiiny AI (NPU)",
    defaultRole: "both",
    roles: ["image", "writer", "both"],
    placeholder: "http://npu-box.local:8080",
  },
  lm_studio: {
    label: "LM Studio",
    defaultRole: "writer",
    roles: ["writer"],
    placeholder: "http://127.0.0.1:1234",
  },
  ollama: {
    label: "Ollama",
    defaultRole: "writer",
    roles: ["writer"],
    placeholder: "http://127.0.0.1:11434",
  },
  openai_compat: {
    label: "OpenAI-Compatible",
    defaultRole: "writer",
    roles: ["writer"],
    placeholder: "http://localhost:8000/v1",
  },
  blueprint: {
    label: "Blueprint (Zero-GPU)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "(built-in zero-GPU test card)",
  },
};

function statusBadgeClasses(status: string): string {
  switch (status) {
    case "online":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    case "degraded":
      return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    case "approval_needed":
      return "bg-[#E5484D]/20 text-[#E5484D] border-[#E5484D]/50";
    case "wedged":
      return "bg-[#E5484D]/25 text-[#E5484D] border-[#E5484D]";
    default:
      return "bg-white/[0.06] text-[#8C93A3] border-white/[0.08]";
  }
}

export function EnginesDrawer({
  open,
  onClose,
  engines,
  modelDownloads = {},
  onProbeEngine,
  onToggleEnabled,
  onDeleteEngine,
  onCreateEngine,
  onApproveEngine,
  onRevokeApproval,
  onFetchModels,
  onLoadModel,
  onUnloadModel,
  onDownloadModel,
}: EnginesDrawerProps) {
  const [showAdd, setShowAdd] = useState(false);
  const [probingId, setProbingId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedModelsId, setExpandedModelsId] = useState<string | null>(null);
  const [modelsByEngine, setModelsByEngine] = useState<Record<string, EngineModelsResponse>>({});
  const [modelsLoadingId, setModelsLoadingId] = useState<string | null>(null);
  const [modelTab, setModelTab] = useState<"installed" | "catalog">("installed");
  const [modelFilter, setModelFilter] = useState("");
  const [modelBusyKey, setModelBusyKey] = useState<string | null>(null);

  // Add Engine Form state
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [adapter, setAdapter] = useState<AdapterType>("draw_things_grpc");
  const [role, setRole] = useState<EngineRole>("image");
  const [endpoint, setEndpoint] = useState("");
  const [defaultModel, setDefaultModel] = useState("");
  const [nodeAgentUrl, setNodeAgentUrl] = useState("");
  const [secretEnv, setSecretEnv] = useState("");
  const [apiKeyEnv, setApiKeyEnv] = useState("");
  const [npuCapPct, setNpuCapPct] = useState(88);

  const [showDeviceLimits, setShowDeviceLimits] = useState(false);
  const [downscaleQwen, setDownscaleQwen] = useState(false);
  const [useCooldown, setUseCooldown] = useState(false);
  const [maxKontextPixels, setMaxKontextPixels] = useState(360000);
  const [allowArpFallback, setAllowArpFallback] = useState(false);

  const [showGuard, setShowGuard] = useState(false);
  const [requireApproval, setRequireApproval] = useState(false);
  const [headroomUrl, setHeadroomUrl] = useState("");
  const [minFreeGb, setMinFreeGb] = useState(6.0);
  const [safetyMarginGb, setSafetyMarginGb] = useState(6.0);
  const [requireAc, setRequireAc] = useState(true);
  const [requireLidOpen, setRequireLidOpen] = useState(true);
  const [rejectLargeLlmGb, setRejectLargeLlmGb] = useState(4.0);
  const [maxLeaseMinutes, setMaxLeaseMinutes] = useState(1440);
  const [submitting, setSubmitting] = useState(false);

  if (!open) return null;

  const handleAdapterChange = (next: AdapterType) => {
    setAdapter(next);
    const meta = ADAPTER_META[next];
    if (!meta.roles.includes(role)) {
      setRole(meta.defaultRole);
    } else {
      setRole(meta.defaultRole);
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError("Engine name is required.");
      return;
    }
    if (adapter !== "blueprint" && !endpoint.trim()) {
      setError(`Endpoint is required for ${ADAPTER_META[adapter].label}.`);
      return;
    }

    setSubmitting(true);
    setError(null);
    try {
      await onCreateEngine({
        id: id.trim() || undefined,
        name: name.trim(),
        adapter,
        role,
        enabled: true,
        endpoint: adapter === "blueprint" ? null : endpoint.trim(),
        default_model: defaultModel.trim() || null,
        secret_env: secretEnv.trim() || null,
        api_key_env: apiKeyEnv.trim() || null,
        npu_cap_pct: npuCapPct,
        extra: nodeAgentUrl.trim() ? { node_agent_url: nodeAgentUrl.trim() } : undefined,
        device_limits: showDeviceLimits
          ? {
              downscale_qwen: downscaleQwen,
              use_cooldown: useCooldown,
              max_kontext_pixels: maxKontextPixels,
              allow_arp_fallback: allowArpFallback,
            }
          : null,
        guard_policy: showGuard
          ? {
              headroom_url: headroomUrl.trim() || null,
              min_free_gb: minFreeGb,
              safety_margin_gb: safetyMarginGb,
              require_ac: requireAc,
              require_lid_open: requireLidOpen,
              reject_large_llm_gb: rejectLargeLlmGb,
              require_human_approval: requireApproval,
              max_lease_minutes: maxLeaseMinutes,
            }
          : null,
      });
      setName("");
      setId("");
      setEndpoint("");
      setDefaultModel("");
      setNodeAgentUrl("");
      setShowAdd(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add engine");
    } finally {
      setSubmitting(false);
    }
  };

  const loadModelsList = async (engineId: string, refreshCatalog = false) => {
    setModelsLoadingId(engineId);
    setError(null);
    try {
      const resp = onFetchModels
        ? await onFetchModels(engineId, refreshCatalog)
        : await api.fetchEngineModels(engineId, { refreshCatalog });
      setModelsByEngine((prev) => ({ ...prev, [engineId]: resp }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load models");
    } finally {
      setModelsLoadingId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label="Engines and Hardware Registry"
    >
      <div
        data-testid="engines-drawer"
        className="w-full max-w-md h-full bg-[#12141A] border-l border-white/[0.08] flex flex-col shadow-2xl"
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#E5484D]" />
            <h2 className="text-sm font-semibold text-[#E6E8EC]">Engines & Nodes</h2>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              data-testid="toggle-add-engine-btn"
              onClick={() => {
                setError(null);
                setShowAdd((v) => !v);
              }}
              className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1 cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>{showAdd ? "List" : "Add Engine"}</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close engines drawer"
              className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3">
          {error && (
            <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}

          {showAdd ? (
            <form
              onSubmit={handleCreate}
              data-testid="add-engine-form"
              className="space-y-3"
            >
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Adapter Type</label>
                <select
                  data-testid="add-engine-adapter"
                  value={adapter}
                  onChange={(e) => handleAdapterChange(e.target.value as AdapterType)}
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                >
                  {Object.entries(ADAPTER_META).map(([key, meta]) => (
                    <option key={key} value={key}>
                      {meta.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Display Name</label>
                  <input
                    type="text"
                    data-testid="add-engine-name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Local Studio Node"
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Role</label>
                  <select
                    value={role}
                    onChange={(e) => setRole(e.target.value as EngineRole)}
                    disabled={ADAPTER_META[adapter].roles.length <= 1}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] disabled:opacity-70"
                  >
                    {ADAPTER_META[adapter].roles.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {adapter !== "blueprint" && (
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Endpoint</label>
                  <input
                    type="text"
                    data-testid="add-engine-endpoint"
                    value={endpoint}
                    onChange={(e) => setEndpoint(e.target.value)}
                    placeholder={ADAPTER_META[adapter].placeholder}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              )}

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    Engine ID (optional)
                  </label>
                  <input
                    type="text"
                    value={id}
                    onChange={(e) => setId(e.target.value)}
                    placeholder="auto-slug"
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Default Model</label>
                  <input
                    type="text"
                    value={defaultModel}
                    onChange={(e) => setDefaultModel(e.target.value)}
                    placeholder="optional"
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    Secret Env Var
                  </label>
                  <input
                    type="text"
                    value={secretEnv}
                    onChange={(e) => setSecretEnv(e.target.value)}
                    placeholder="DRAWTHINGS_SECRET"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    API Key Env Var
                  </label>
                  <input
                    type="text"
                    value={apiKeyEnv}
                    onChange={(e) => setApiKeyEnv(e.target.value)}
                    placeholder="OPENAI_API_KEY"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              </div>

              {adapter === "draw_things_grpc" && (
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    Node Agent URL (optional, direct Mac/workstation downloads & unload)
                  </label>
                  <input
                    type="text"
                    data-testid="add-engine-node-agent-url"
                    value={nodeAgentUrl}
                    onChange={(e) => setNodeAgentUrl(e.target.value)}
                    placeholder="http://gpu-node.local:7865"
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              )}

              {adapter === "tiiny_ai" && (
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    NPU Cap ({npuCapPct}%)
                  </label>
                  <input
                    type="range"
                    min={40}
                    max={95}
                    value={npuCapPct}
                    onChange={(e) => setNpuCapPct(Number(e.target.value))}
                    className="w-full min-h-[40px] accent-[#E5484D]"
                  />
                </div>
              )}

              {/* Optional DeviceLimits */}
              <div className="rounded-xl border border-white/[0.08] bg-[#181B22]/60 overflow-hidden">
                <button
                  type="button"
                  onClick={() => setShowDeviceLimits((v) => !v)}
                  className="w-full min-h-[40px] px-3 flex items-center justify-between text-xs font-medium text-[#E6E8EC] cursor-pointer"
                >
                  <span>Device Limits (optional)</span>
                  {showDeviceLimits ? (
                    <ChevronDown className="w-4 h-4 text-[#8C93A3]" />
                  ) : (
                    <ChevronRight className="w-4 h-4 text-[#8C93A3]" />
                  )}
                </button>
                {showDeviceLimits && (
                  <div className="p-3 pt-0 space-y-2 border-t border-white/[0.06]">
                    <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={downscaleQwen}
                        onChange={(e) => setDownscaleQwen(e.target.checked)}
                        className="accent-[#E5484D]"
                      />
                      <span>Downscale Qwen</span>
                    </label>
                    <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useCooldown}
                        onChange={(e) => setUseCooldown(e.target.checked)}
                        className="accent-[#E5484D]"
                      />
                      <span>Metal GC Cooldowns</span>
                    </label>
                    <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={allowArpFallback}
                        onChange={(e) => setAllowArpFallback(e.target.checked)}
                        className="accent-[#E5484D]"
                      />
                      <span>Allow ARP LAN Fallback</span>
                    </label>
                    <div>
                      <label className="block text-[11px] text-[#8C93A3] mb-1">
                        Max Kontext Pixels
                      </label>
                      <input
                        type="number"
                        min={65536}
                        value={maxKontextPixels}
                        onChange={(e) => setMaxKontextPixels(Number(e.target.value) || 360000)}
                        className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                      />
                    </div>
                  </div>
                )}
              </div>

              {/* Optional GuardPolicy */}
              <div className="rounded-xl border border-white/[0.08] bg-[#181B22]/60 overflow-hidden">
                <button
                  type="button"
                  data-testid="toggle-guard-policy-btn"
                  onClick={() => setShowGuard((v) => !v)}
                  className="w-full min-h-[40px] px-3 flex items-center justify-between text-xs font-medium text-[#E6E8EC] cursor-pointer"
                >
                  <span>Protected Node GuardPolicy (optional)</span>
                  {showGuard ? (
                    <ChevronDown className="w-4 h-4 text-[#8C93A3]" />
                  ) : (
                    <ChevronRight className="w-4 h-4 text-[#8C93A3]" />
                  )}
                </button>
                {showGuard && (
                  <div className="p-3 pt-0 space-y-2 border-t border-white/[0.06]">
                    <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                      <input
                        type="checkbox"
                        checked={requireApproval}
                        onChange={(e) => setRequireApproval(e.target.checked)}
                        className="accent-[#E5484D]"
                      />
                      <span>Require Human Approval Lease</span>
                    </label>
                    <div>
                      <label className="block text-[11px] text-[#8C93A3] mb-1">
                        Headroom URL
                      </label>
                      <input
                        type="text"
                        value={headroomUrl}
                        onChange={(e) => setHeadroomUrl(e.target.value)}
                        placeholder="http://workstation.local:7865/status"
                        className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="block text-[11px] text-[#8C93A3] mb-1">
                          Min Free GB
                        </label>
                        <input
                          type="number"
                          step="0.5"
                          value={minFreeGb}
                          onChange={(e) => setMinFreeGb(Number(e.target.value) || 0)}
                          className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] text-[#8C93A3] mb-1">
                          Safety Margin GB
                        </label>
                        <input
                          type="number"
                          step="0.5"
                          value={safetyMarginGb}
                          onChange={(e) => setSafetyMarginGb(Number(e.target.value) || 0)}
                          className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] text-[#8C93A3] mb-1">
                          Reject LLM GB
                        </label>
                        <input
                          type="number"
                          step="0.5"
                          value={rejectLargeLlmGb}
                          onChange={(e) => setRejectLargeLlmGb(Number(e.target.value) || 0)}
                          className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                        />
                      </div>
                      <div>
                        <label className="block text-[11px] text-[#8C93A3] mb-1">
                          Max Lease (min)
                        </label>
                        <input
                          type="number"
                          min={1}
                          max={1440}
                          value={maxLeaseMinutes}
                          onChange={(e) =>
                            setMaxLeaseMinutes(Math.max(1, Math.min(1440, Number(e.target.value) || 60)))
                          }
                          className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                        />
                      </div>
                    </div>
                    <div className="flex items-center gap-4">
                      <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={requireAc}
                          onChange={(e) => setRequireAc(e.target.checked)}
                          className="accent-[#E5484D]"
                        />
                        <span>Require AC</span>
                      </label>
                      <label className="min-h-[40px] flex items-center gap-2 text-xs text-[#E6E8EC] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={requireLidOpen}
                          onChange={(e) => setRequireLidOpen(e.target.checked)}
                          className="accent-[#E5484D]"
                        />
                        <span>Require Lid Open</span>
                      </label>
                    </div>
                  </div>
                )}
              </div>

              <button
                type="submit"
                disabled={submitting}
                data-testid="add-engine-submit"
                className="w-full min-h-[44px] rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-sm font-semibold cursor-pointer disabled:opacity-50"
              >
                {submitting ? "Saving Engine..." : "Save to studio.local.yaml"}
              </button>
            </form>
          ) : (
            <div className="space-y-3">
              {engines.map((eng) => {
                const probe = eng.last_probe;
                const approval = eng.approval;
                const isProtected =
                  Boolean(eng.guard_policy?.require_human_approval) ||
                  probe.status === "approval_needed" ||
                  Boolean(approval?.approved);
                const headroom = probe.headroom;

                return (
                  <div
                    key={eng.id}
                    data-testid={`engine-card-${eng.id}`}
                    className="p-3 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-sm font-semibold text-[#E6E8EC] truncate">
                            {eng.name}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full border text-[10px] font-semibold uppercase ${statusBadgeClasses(
                              probe.status
                            )}`}
                          >
                            {probe.status}
                          </span>
                        </div>
                        <div className="text-[11px] text-[#8C93A3] font-mono truncate mt-0.5">
                          {eng.id} · {eng.adapter} ({eng.role})
                        </div>
                        {eng.endpoint && (
                          <div className="text-[11px] text-[#8C93A3] font-mono truncate">
                            {eng.endpoint}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={probingId === eng.id}
                          data-testid={`probe-engine-${eng.id}`}
                          onClick={async () => {
                            setProbingId(eng.id);
                            setError(null);
                            try {
                              await onProbeEngine(eng.id);
                            } catch (err) {
                              setError(err instanceof Error ? err.message : "Probe failed");
                            } finally {
                              setProbingId(null);
                            }
                          }}
                          className="min-h-[40px] min-w-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          title="Probe engine"
                        >
                          <RefreshCw
                            className={`w-3.5 h-3.5 ${probingId === eng.id ? "animate-spin" : ""}`}
                          />
                          <span>Probe</span>
                        </button>

                        {eng.id !== "blueprint-local" && (
                          <button
                            type="button"
                            disabled={busyId === eng.id}
                            data-testid={`delete-engine-${eng.id}`}
                            aria-label={`Delete engine ${eng.name}`}
                            onClick={async () => {
                              setBusyId(eng.id);
                              setError(null);
                              try {
                                await onDeleteEngine(eng.id);
                              } catch (err) {
                                setError(err instanceof Error ? err.message : "Delete failed");
                              } finally {
                                setBusyId(null);
                              }
                            }}
                            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#12141A] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="text-[#8C93A3] truncate">
                        Model: <span className="text-[#E6E8EC] font-mono">{probe.active_model || eng.default_model || "auto"}</span>
                      </span>
                      <label className="min-h-[40px] flex items-center gap-1.5 text-xs text-[#E6E8EC] cursor-pointer shrink-0">
                        <input
                          type="checkbox"
                          checked={eng.enabled}
                          onChange={(e) => void onToggleEnabled(eng.id, e.target.checked)}
                          className="accent-[#E5484D] w-4 h-4"
                        />
                        <span>Enabled</span>
                      </label>
                    </div>

                    {/* Collapsible Models Browser / Load / Unload / Download */}
                    <div className="rounded-lg border border-white/[0.08] bg-[#12141A] overflow-hidden">
                      <div className="flex items-center justify-between gap-2 px-2.5 py-1">
                        <button
                          type="button"
                          data-testid={`toggle-models-${eng.id}`}
                          onClick={() => {
                            if (expandedModelsId === eng.id) {
                              setExpandedModelsId(null);
                            } else {
                              setExpandedModelsId(eng.id);
                              void loadModelsList(eng.id);
                            }
                          }}
                          className="flex-1 min-h-[40px] flex items-center gap-1.5 text-xs font-medium text-[#E6E8EC] cursor-pointer text-left"
                        >
                          {expandedModelsId === eng.id ? (
                            <ChevronDown className="w-3.5 h-3.5 text-[#8C93A3]" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5 text-[#8C93A3]" />
                          )}
                          <Layers className="w-3.5 h-3.5 text-[#E5484D]" />
                          <span>Models</span>
                          {modelsByEngine[eng.id] && (
                            <span className="text-[10px] font-mono text-[#8C93A3]">
                              ({modelsByEngine[eng.id].installed_count} installed)
                            </span>
                          )}
                        </button>
                        <button
                          type="button"
                          data-testid={`unload-models-${eng.id}`}
                          disabled={modelBusyKey === `${eng.id}:__unload__`}
                          onClick={async () => {
                            setModelBusyKey(`${eng.id}:__unload__`);
                            setError(null);
                            try {
                              if (onUnloadModel) {
                                await onUnloadModel(eng.id);
                              } else {
                                await api.unloadEngineModel(eng.id);
                              }
                              await loadModelsList(eng.id);
                            } catch (err) {
                              setError(err instanceof Error ? err.message : "Unload failed");
                            } finally {
                              setModelBusyKey(null);
                            }
                          }}
                          className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                          title="Unload active model from memory"
                        >
                          <Square className="w-3 h-3 text-[#8C93A3]" />
                          <span>Unload</span>
                        </button>
                      </div>

                      {expandedModelsId === eng.id && (() => {
                        const resp = modelsByEngine[eng.id];
                        const allModels = resp?.models ?? [];
                        const q = modelFilter.trim().toLowerCase();
                        const filtered = allModels.filter((m) => {
                          if (eng.adapter === "draw_things_grpc") {
                            if (modelTab === "installed" && !m.installed) return false;
                            if (modelTab === "catalog" && m.installed) return false;
                          }
                          if (!q) return true;
                          return (
                            m.file.toLowerCase().includes(q) ||
                            m.name.toLowerCase().includes(q) ||
                            m.family.toLowerCase().includes(q)
                          );
                        });
                        return (
                          <div className="p-2.5 border-t border-white/[0.06] space-y-2">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              {eng.adapter === "draw_things_grpc" && (
                                <>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-installed-${eng.id}`}
                                    onClick={() => setModelTab("installed")}
                                    className={`min-h-[40px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "installed"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    Installed ({resp?.installed_count ?? 0})
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-catalog-${eng.id}`}
                                    onClick={() => setModelTab("catalog")}
                                    className={`min-h-[40px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "catalog"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    Catalog ({Math.max(0, (resp?.models.length ?? 0) - (resp?.installed_count ?? 0))})
                                  </button>
                                </>
                              )}
                              <input
                                type="text"
                                value={modelFilter}
                                onChange={(e) => setModelFilter(e.target.value)}
                                placeholder="Filter models..."
                                className="flex-1 min-w-[110px] min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>

                            {modelsLoadingId === eng.id ? (
                              <div className="text-[11px] text-[#8C93A3] py-2">Loading models...</div>
                            ) : filtered.length === 0 ? (
                              <div className="text-[11px] text-[#8C93A3] py-2">
                                No matching models.
                              </div>
                            ) : (
                              <div className="space-y-1.5 max-h-60 overflow-y-auto pr-0.5">
                                {filtered.map((m) => {
                                  const dlKey = `${eng.id}:${m.file}`;
                                  const dl = modelDownloads[dlKey];
                                  const isBusy = modelBusyKey === dlKey;
                                  return (
                                    <div
                                      key={m.file}
                                      className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] space-y-1.5 min-w-0"
                                    >
                                      <div className="flex items-center justify-between gap-2 min-w-0">
                                        <div className="min-w-0">
                                          <div className="text-xs font-medium text-[#E6E8EC] truncate">
                                            {m.name}
                                          </div>
                                          <div className="text-[10px] font-mono text-[#8C93A3] truncate">
                                            {m.file} · {m.family}
                                            {m.size_gb != null ? ` · ${m.size_gb} GB` : ""}
                                          </div>
                                        </div>
                                        <div className="flex items-center gap-1 shrink-0">
                                          {m.loaded && (
                                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] font-mono text-emerald-300">
                                              Loaded
                                            </span>
                                          )}
                                          {m.installed ? (
                                            <button
                                              type="button"
                                              disabled={isBusy}
                                              data-testid={`load-model-${eng.id}-${m.file}`}
                                              onClick={async () => {
                                                setModelBusyKey(dlKey);
                                                setError(null);
                                                try {
                                                  if (onLoadModel) {
                                                    await onLoadModel(eng.id, m.file);
                                                  } else {
                                                    await api.loadEngineModel(eng.id, { model: m.file });
                                                  }
                                                  await loadModelsList(eng.id);
                                                } catch (err) {
                                                  setError(err instanceof Error ? err.message : "Load failed");
                                                } finally {
                                                  setModelBusyKey(null);
                                                }
                                              }}
                                              className="min-h-[40px] px-2.5 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                            >
                                              <Play className="w-3 h-3" />
                                              <span>{m.loaded ? "Reload" : "Load"}</span>
                                            </button>
                                          ) : (
                                            <button
                                              type="button"
                                              disabled={isBusy}
                                              data-testid={`download-model-${eng.id}-${m.file}`}
                                              onClick={async () => {
                                                setModelBusyKey(dlKey);
                                                setError(null);
                                                try {
                                                  if (onDownloadModel) {
                                                    await onDownloadModel(eng.id, m);
                                                  } else {
                                                    await api.downloadEngineModel(eng.id, {
                                                      model: m.file,
                                                      download_url: m.download_url ?? undefined,
                                                      async_download: true,
                                                    });
                                                  }
                                                  await loadModelsList(eng.id);
                                                } catch (err) {
                                                  setError(err instanceof Error ? err.message : "Download failed");
                                                } finally {
                                                  setModelBusyKey(null);
                                                }
                                              }}
                                              className="min-h-[40px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.12] text-[#E6E8EC] text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                            >
                                              <Download className="w-3 h-3" />
                                              <span>Download</span>
                                            </button>
                                          )}
                                        </div>
                                      </div>

                                      {dl && dl.status !== "completed" && (
                                        <div
                                          data-testid={`download-progress-${eng.id}-${m.file}`}
                                          className="space-y-1"
                                        >
                                          <div className="flex items-center justify-between text-[10px] font-mono text-[#8C93A3]">
                                            <span className="truncate">{dl.message || dl.status}</span>
                                            <span>{dl.pct}%</span>
                                          </div>
                                          <div className="w-full h-1.5 rounded-full bg-[#0B0C0F] overflow-hidden">
                                            <div
                                              className={`h-full transition-all ${
                                                dl.status === "failed" ? "bg-[#E5484D]" : "bg-emerald-400"
                                              }`}
                                              style={{ width: `${dl.pct}%` }}
                                            />
                                          </div>
                                        </div>
                                      )}
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        );
                      })()}
                    </div>

                    {probe.error && (
                      <div className="text-[11px] text-[#E5484D] bg-[#E5484D]/10 border border-[#E5484D]/30 rounded-lg px-2.5 py-1.5">
                        {probe.error}
                      </div>
                    )}

                    {/* Headroom Telemetry */}
                    {headroom && (
                      <div className="p-2 rounded-lg bg-[#12141A] border border-white/[0.06] text-[11px] text-[#8C93A3] space-y-1">
                        <div className="flex items-center justify-between">
                          <span>Headroom</span>
                          <span className="font-mono text-[#E6E8EC]">
                            {headroom.memory_available_gb != null
                              ? `${headroom.memory_available_gb.toFixed(1)} GB free`
                              : "n/a"}{" "}
                            · {headroom.power_source}
                            {headroom.lid_closed ? " · lid closed" : ""}
                          </span>
                        </div>
                        {headroom.lmstudio_loaded_models.length > 0 && (
                          <div>
                            Loaded LLMs: {headroom.lmstudio_loaded_models.length}
                          </div>
                        )}
                        {headroom.reasons.length > 0 && (
                          <div className="text-[#E5484D]">{headroom.reasons.join(" · ")}</div>
                        )}
                      </div>
                    )}

                    {/* Protected Node 1-Tap Approval Controls */}
                    {isProtected && (
                      <div className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.08] space-y-2">
                        <div className="flex items-center justify-between text-[11px]">
                          <div className="flex items-center gap-1.5 font-semibold text-[#E6E8EC]">
                            <ShieldCheck className="w-3.5 h-3.5 text-[#E5484D]" />
                            <span>Protected Node Lease</span>
                          </div>
                          {approval?.approved ? (
                            <span className="text-emerald-300 font-mono">
                              {approval.scope} (
                              {approval.seconds_remaining != null
                                ? `${Math.ceil(approval.seconds_remaining / 60)}m`
                                : "active"}
                              )
                            </span>
                          ) : (
                            <span className="text-[#E5484D]">Approval Required</span>
                          )}
                        </div>
                        <div className="grid grid-cols-4 gap-1.5">
                          <button
                            type="button"
                            data-testid={`approve-panel-${eng.id}`}
                            onClick={() => void onApproveEngine(eng.id, "panel", 30)}
                            className="min-h-[40px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                          >
                            Panel 30m
                          </button>
                          <button
                            type="button"
                            data-testid={`approve-batch-${eng.id}`}
                            onClick={() => void onApproveEngine(eng.id, "batch", 240)}
                            className="min-h-[40px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                          >
                            Batch 240m
                          </button>
                          <button
                            type="button"
                            data-testid={`approve-window-${eng.id}`}
                            onClick={() => void onApproveEngine(eng.id, "window", 60)}
                            className="min-h-[40px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                          >
                            Window 60m
                          </button>
                          <button
                            type="button"
                            data-testid={`revoke-approval-${eng.id}`}
                            onClick={() => void onRevokeApproval(eng.id)}
                            className="min-h-[40px] px-1.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/50 text-[11px] font-semibold text-[#E5484D] flex items-center justify-center gap-1 cursor-pointer"
                          >
                            <ShieldOff className="w-3 h-3" />
                            <span>Revoke</span>
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

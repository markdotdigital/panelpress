import { useEffect, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Download,
  Layers,
  Play,
  Plug,
  Plus,
  RefreshCw,
  ShieldCheck,
  ShieldOff,
  Sparkles,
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
  onResetWedged?: (engineId: string) => Promise<void>;
  onToggleEnabled: (engineId: string, enabled: boolean) => Promise<void>;
  onDeleteEngine: (engineId: string) => Promise<void>;
  onCreateEngine: (input: CreateEngineInput) => Promise<void>;
  onApproveEngine: (
    engineId: string,
    scope: Exclude<ApprovalScope, "none">,
    durationMinutes: number,
    opts?: { extend?: boolean }
  ) => Promise<void>;
  onRevokeApproval: (engineId: string) => Promise<void>;
  onFetchModels?: (engineId: string, refreshCatalog?: boolean) => Promise<EngineModelsResponse>;
  onLoadModel?: (engineId: string, model: string) => Promise<void>;
  onUnloadModel?: (engineId: string, model?: string) => Promise<void>;
  onDownloadModel?: (engineId: string, model: EngineModelEntry) => Promise<void>;
  onOpenOnboardingWizard?: () => void;
  onOpenMcpConnect?: () => void;
  defaultExpandedModelsId?: string | null;
  defaultModelTab?: "installed" | "loras" | "catalog" | "support";
  initialModelsByEngine?: Record<string, EngineModelsResponse>;
}

function formatLoadedLlmLabel(item: unknown): string {
  if (typeof item === "string") return item;
  if (!item || typeof item !== "object") return "unknown";
  const rec = item as Record<string, unknown>;
  const name = String(rec.id || rec.model || rec.key || "unknown");
  const rawGb =
    typeof rec.size_gb === "number"
      ? rec.size_gb
      : typeof rec.size_bytes === "number"
      ? rec.size_bytes / 1024 ** 3
      : null;
  return rawGb != null && Number.isFinite(rawGb) ? `${name} (${rawGb.toFixed(1)} GB)` : name;
}

function supportKindLabel(kind?: string): string {
  switch (kind) {
    case "controlnet":
      return "ControlNet";
    case "upscaler":
      return "Upscaler";
    default:
      return "VAE / Encoder";
  }
}

function extractRecommendedGenres(
  raw?: Record<string, number> | string[]
): string[] {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.filter((g) => typeof g === "string" && g.trim().length > 0).slice(0, 3);
  }
  if (typeof raw === "object") {
    return Object.entries(raw)
      .filter(([, score]) => typeof score === "number" && Number.isFinite(score))
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([genre]) => genre);
  }
  return [];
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
  comfyui: {
    label: "ComfyUI (Local / LAN)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "http://127.0.0.1:8188",
  },
  tiiny_ai: {
    label: "Tiiny AI (NPU)",
    defaultRole: "both",
    roles: ["image", "writer", "both"],
    placeholder: "http://npu-box.local:8080",
  },
  openai_image: {
    label: "Cloud / OpenAI-Compat Image (OpenAI, RunPod Pod, vLLM)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "https://api.openai.com/v1",
  },
  fal_ai: {
    label: "fal.ai Queue (Cloud Multi-Ref)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "https://queue.fal.run",
  },
  gemini_image: {
    label: "Google Gemini Image (Cloud Multi-Ref)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "https://generativelanguage.googleapis.com/v1beta",
  },
  runpod_serverless: {
    label: "RunPod Serverless (Pay-per-Image, $0 Idle)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "https://api.runpod.ai/v2",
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
  openrouter: {
    label: "OpenRouter (Cloud LLM & VLM)",
    defaultRole: "writer",
    roles: ["writer"],
    placeholder: "https://openrouter.ai/api/v1",
  },
  mlx_local: {
    label: "Apple MLX (Local Mac Writer & Vision)",
    defaultRole: "writer",
    roles: ["writer"],
    placeholder: "local://mlx",
  },
  kokoro_tts: {
    label: "Kokoro-82M (Local / Sidecar TTS)",
    defaultRole: "tts",
    roles: ["tts"],
    placeholder: "local://kokoro-82m",
  },
  qwen3_tts: {
    label: "Qwen3-TTS (Standalone Local VoiceDesign & Clone)",
    defaultRole: "tts",
    roles: ["tts"],
    placeholder: "local://qwen3-tts",
  },
  openai_tts: {
    label: "OpenAI / Local OpenAI-Compat TTS (gpt-4o-mini-tts, Kokoro-FastAPI, Chatterbox)",
    defaultRole: "tts",
    roles: ["tts"],
    placeholder: "https://api.openai.com/v1",
  },
  elevenlabs_tts: {
    label: "ElevenLabs TTS (Cloud Voice Acting)",
    defaultRole: "tts",
    roles: ["tts"],
    placeholder: "https://api.elevenlabs.io/v1",
  },
  gemini_tts: {
    label: "Google Gemini TTS (Cloud Expressive Voices)",
    defaultRole: "tts",
    roles: ["tts"],
    placeholder: "https://generativelanguage.googleapis.com/v1beta",
  },
  blueprint: {
    label: "Blueprint (Zero-GPU)",
    defaultRole: "image",
    roles: ["image"],
    placeholder: "(built-in zero-GPU test card)",
  },
};

export function resolveAdapterSelectionDefaults(
  next: AdapterType,
  current: { endpoint: string; apiKeyEnv: string; defaultModel: string }
): { role: EngineRole; endpoint: string; apiKeyEnv: string; defaultModel: string } {
  const meta = ADAPTER_META[next];
  let endpoint = current.endpoint;
  let apiKeyEnv = current.apiKeyEnv;
  let defaultModel = current.defaultModel;

  if (next !== "fal_ai") {
    if (endpoint.trim() === "https://queue.fal.run") endpoint = "";
    if (apiKeyEnv.trim() === "FAL_KEY") apiKeyEnv = "";
    if (defaultModel.trim() === "fal-ai/flux-pro/kontext") defaultModel = "";
  }
  if (next !== "gemini_image" && next !== "gemini_tts") {
    if (endpoint.trim() === "https://generativelanguage.googleapis.com/v1beta") endpoint = "";
    if (apiKeyEnv.trim() === "GEMINI_API_KEY") apiKeyEnv = "";
  }
  if (next !== "gemini_image") {
    if (defaultModel.trim() === "gemini-2.5-flash-image") defaultModel = "";
  }
  if (next !== "gemini_tts") {
    if (
      defaultModel.trim() === "gemini-2.5-flash-preview-tts" ||
      defaultModel.trim() === "gemini-2.5-pro-preview-tts"
    ) {
      defaultModel = "";
    }
  }
  if (next !== "openai_image") {
    if (
      endpoint.trim() === "https://api.openai.com/v1" ||
      endpoint.trim() === "http://127.0.0.1:8000/v1"
    ) {
      endpoint = "";
    }
    if (apiKeyEnv.trim() === "OPENAI_API_KEY") apiKeyEnv = "";
    if (
      defaultModel.trim() === "gpt-image-1" ||
      OPEN_DIFFUSERS_WORKER_MODELS.some((m) => m.id === defaultModel.trim())
    ) {
      defaultModel = "";
    }
  }
  if (next !== "runpod_serverless") {
    if (endpoint.trim() === "https://api.runpod.ai/v2") endpoint = "";
    if (apiKeyEnv.trim() === "RUNPOD_API_KEY") apiKeyEnv = "";
    if (defaultModel.trim() === "qwen-image-t2i") defaultModel = "";
  }
  if (next !== "openrouter") {
    if (endpoint.trim() === "https://openrouter.ai/api/v1") endpoint = "";
    if (apiKeyEnv.trim() === "OPENROUTER_API_KEY") apiKeyEnv = "";
  }
  if (next !== "mlx_local") {
    if (endpoint.trim() === "local://mlx") endpoint = "";
    if (defaultModel.trim() === "mlx-community/Qwen2.5-VL-7B-Instruct-4bit") defaultModel = "";
  }
  if (next !== "kokoro_tts") {
    if (endpoint.trim() === "local://kokoro-82m") endpoint = "";
    if (defaultModel.trim() === "kokoro-82m") defaultModel = "";
  }
  if (next !== "qwen3_tts") {
    if (endpoint.trim() === "local://qwen3-tts") endpoint = "";
    if (defaultModel.trim() === "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign") defaultModel = "";
  }
  if (next !== "openai_tts") {
    if (endpoint.trim() === "https://api.openai.com/v1" && next !== "openai_image") endpoint = "";
    if (apiKeyEnv.trim() === "OPENAI_API_KEY" && next !== "openai_image") apiKeyEnv = "";
    if (defaultModel.trim() === "gpt-4o-mini-tts") defaultModel = "";
  }
  if (next !== "elevenlabs_tts") {
    if (endpoint.trim() === "https://api.elevenlabs.io/v1") endpoint = "";
    if (apiKeyEnv.trim() === "ELEVENLABS_API_KEY") apiKeyEnv = "";
    if (defaultModel.trim() === "eleven_multilingual_v2") defaultModel = "";
  }

  if (next === "fal_ai") {
    if (!endpoint.trim()) endpoint = "https://queue.fal.run";
    if (!apiKeyEnv.trim()) apiKeyEnv = "FAL_KEY";
    if (!defaultModel.trim()) defaultModel = "fal-ai/flux-pro/kontext";
  } else if (next === "gemini_image") {
    if (!endpoint.trim()) endpoint = "https://generativelanguage.googleapis.com/v1beta";
    if (!apiKeyEnv.trim()) apiKeyEnv = "GEMINI_API_KEY";
    if (!defaultModel.trim()) defaultModel = "gemini-2.5-flash-image";
  } else if (next === "openai_image") {
    if (!endpoint.trim()) endpoint = "https://api.openai.com/v1";
    if (!apiKeyEnv.trim()) apiKeyEnv = "OPENAI_API_KEY";
    if (!defaultModel.trim()) defaultModel = "gpt-image-1";
  } else if (next === "runpod_serverless") {
    if (!endpoint.trim()) endpoint = "https://api.runpod.ai/v2";
    if (!apiKeyEnv.trim()) apiKeyEnv = "RUNPOD_API_KEY";
    if (!defaultModel.trim()) defaultModel = "qwen-image-t2i";
  } else if (next === "openrouter") {
    if (!endpoint.trim()) endpoint = "https://openrouter.ai/api/v1";
    if (!apiKeyEnv.trim()) apiKeyEnv = "OPENROUTER_API_KEY";
  } else if (next === "mlx_local") {
    if (!endpoint.trim()) endpoint = "local://mlx";
    if (!defaultModel.trim()) defaultModel = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit";
  } else if (next === "kokoro_tts") {
    if (!endpoint.trim()) endpoint = "local://kokoro-82m";
    if (!defaultModel.trim()) defaultModel = "kokoro-82m";
  } else if (next === "qwen3_tts") {
    if (!endpoint.trim()) endpoint = "local://qwen3-tts";
    if (!defaultModel.trim()) defaultModel = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign";
  } else if (next === "openai_tts") {
    if (!endpoint.trim()) endpoint = "https://api.openai.com/v1";
    if (!apiKeyEnv.trim()) apiKeyEnv = "OPENAI_API_KEY";
    if (!defaultModel.trim()) defaultModel = "gpt-4o-mini-tts";
  } else if (next === "elevenlabs_tts") {
    if (!endpoint.trim()) endpoint = "https://api.elevenlabs.io/v1";
    if (!apiKeyEnv.trim()) apiKeyEnv = "ELEVENLABS_API_KEY";
    if (!defaultModel.trim()) defaultModel = "eleven_multilingual_v2";
  } else if (next === "gemini_tts") {
    if (!endpoint.trim()) endpoint = "https://generativelanguage.googleapis.com/v1beta";
    if (!apiKeyEnv.trim()) apiKeyEnv = "GEMINI_API_KEY";
    if (!defaultModel.trim()) defaultModel = "gemini-2.5-flash-preview-tts";
  }

  return {
    role: meta.defaultRole,
    endpoint,
    apiKeyEnv,
    defaultModel,
  };
}

export const OPEN_DIFFUSERS_WORKER_MODELS: ReadonlyArray<{
  id: string;
  label: string;
  note: string;
}> = [
  {
    id: "Alpha-VLLM/Lumina-Image-2.0",
    label: "Lumina-Image 2.0",
    note: "Gemma-2 DiT · 12 GB VRAM",
  },
  {
    id: "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
    label: "SANA 1.5 1.6B",
    note: "Linear-Attn DiT · Ultra-fast",
  },
  {
    id: "cagliostrolab/animagine-xl-4.0",
    label: "Animagine XL 4.0",
    note: "Anime / Comic + Inpaint",
  },
  {
    id: "playgroundai/playground-v2.5-1024px-aesthetic",
    label: "Playground v2.5",
    note: "Aesthetic SDXL + Inpaint",
  },
  {
    id: "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
    label: "PixArt-Sigma 1024",
    note: "Fast T5-XXL DiT",
  },
  {
    id: "lodestones/Chroma1-HD",
    label: "Chroma1-HD",
    note: "Uncensored FLUX DiT",
  },
];

export function resolveOpenDiffusersPreset(
  modelId?: string,
  existingEngineIds?: ReadonlyArray<string>
): {
  adapter: AdapterType;
  role: EngineRole;
  name: string;
  id: string;
  endpoint: string;
  apiKeyEnv: string;
  defaultModel: string;
  showGuard: boolean;
  requireApproval: boolean;
  requireAc: boolean;
  requireLidOpen: boolean;
  minFreeGb: number;
  safetyMarginGb: number;
  rejectLargeLlmGb: number;
  maxLeaseMinutes: number;
} {
  const existingSet = new Set(existingEngineIds ?? []);
  let candidateId = "open-diffusers-worker";
  let suffix = 2;
  while (existingSet.has(candidateId)) {
    candidateId = `open-diffusers-worker-${suffix}`;
    suffix += 1;
  }
  return {
    adapter: "openai_image",
    role: "image",
    name: candidateId === "open-diffusers-worker" ? "Open Diffusers Worker" : `Open Diffusers Worker ${suffix - 1}`,
    id: candidateId,
    endpoint: "http://127.0.0.1:8000/v1",
    apiKeyEnv: "",
    defaultModel: (modelId && modelId.trim()) || OPEN_DIFFUSERS_WORKER_MODELS[0].id,
    showGuard: true,
    requireApproval: true,
    requireAc: false,
    requireLidOpen: false,
    minFreeGb: 0,
    safetyMarginGb: 0,
    rejectLargeLlmGb: 0,
    maxLeaseMinutes: 240,
  };
}

export function resolveAdapterGuardDefaults(next: AdapterType): {
  showGuard: boolean;
  requireApproval: boolean;
  requireAc: boolean;
  requireLidOpen: boolean;
  minFreeGb: number;
  safetyMarginGb: number;
  maxLeaseMinutes: number;
} | null {
  if (
    next === "runpod_serverless" ||
    next === "fal_ai" ||
    next === "gemini_image" ||
    next === "openai_image"
  ) {
    return {
      showGuard: true,
      requireApproval: true,
      requireAc: false,
      requireLidOpen: false,
      minFreeGb: 0,
      safetyMarginGb: 0,
      maxLeaseMinutes: 240,
    };
  }
  if (next === "draw_things_grpc") {
    return {
      showGuard: false,
      requireApproval: false,
      requireAc: true,
      requireLidOpen: true,
      minFreeGb: 6.0,
      safetyMarginGb: 6.0,
      maxLeaseMinutes: 1440,
    };
  }
  return null;
}

function isCloudMultiRefAdapter(adapter: AdapterType): boolean {
  return adapter === "fal_ai" || adapter === "gemini_image" || adapter === "openai_image";
}

function resolveCloudMaxRefs(eng: EngineEntry): number | null {
  if (typeof eng.max_refs === "number" && eng.max_refs > 0) {
    return eng.max_refs;
  }
  const modelLow = (eng.default_model || eng.last_probe?.active_model || "").toLowerCase();
  if (eng.adapter === "gemini_image") return 14;
  if (eng.adapter === "fal_ai") {
    return modelLow.includes("flux-2") || modelLow.includes("flux.2") ? 10 : 4;
  }
  if (eng.adapter === "openai_image") {
    return modelLow.includes("gpt-image") ? 16 : 4;
  }
  return null;
}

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

export interface FilterCatalogOptions {
  isDrawThings: boolean;
  modelTab: "installed" | "loras" | "catalog" | "support";
  catalogKind: "models" | "loras";
  catalogStyleFilter: "recommended" | "cast_adherence" | "bw_manga" | "anime" | "photoreal" | "all";
  showLegacyCatalog: boolean;
  compatibleLorasOnly: boolean;
  query: string;
  allCheckpoints: EngineModelEntry[];
  allLoras: EngineModelEntry[];
}

export function filterEngineModelPool(
  sourcePool: EngineModelEntry[],
  opts: FilterCatalogOptions
): EngineModelEntry[] {
  const q = opts.query.trim().toLowerCase();
  const hasCompatibleCatalogLoras = opts.allLoras.some(
    (m) => !m.installed && m.compatible_with_installed !== false
  );
  const hasRecommended = opts.allCheckpoints.some(
    (item) => !item.installed && item.tier === "recommended"
  );

  return sourcePool.filter((m) => {
    if (q) {
      return (
        m.file.toLowerCase().includes(q) ||
        m.name.toLowerCase().includes(q) ||
        m.family.toLowerCase().includes(q) ||
        String(m.recommended_for || "").toLowerCase().includes(q) ||
        (m.style_tags ?? []).some((t) => t.toLowerCase().includes(q)) ||
        String(m.description || "").toLowerCase().includes(q)
      );
    }
    if (opts.isDrawThings && opts.modelTab === "catalog") {
      if (opts.catalogKind === "loras") {
        if (
          opts.compatibleLorasOnly &&
          hasCompatibleCatalogLoras &&
          m.compatible_with_installed === false
        ) {
          return false;
        }
        return true;
      }
      if (opts.catalogStyleFilter === "recommended") {
        return hasRecommended ? m.tier === "recommended" : m.tier !== "legacy";
      }
      if (opts.catalogStyleFilter === "cast_adherence") {
        if (m.tier === "legacy") return false;
        return Boolean(
          m.supports_reference || (m.style_tags ?? []).includes("cast_adherence")
        );
      }
      if (
        opts.catalogStyleFilter === "bw_manga" ||
        opts.catalogStyleFilter === "anime" ||
        opts.catalogStyleFilter === "photoreal"
      ) {
        if (m.tier === "legacy") return false;
        return (m.style_tags ?? []).includes(opts.catalogStyleFilter);
      }
      if (!opts.showLegacyCatalog && m.tier === "legacy") {
        return false;
      }
    }
    return true;
  });
}

export function EnginesDrawer({
  open,
  onClose,
  engines,
  modelDownloads = {},
  onProbeEngine,
  onResetWedged,
  onToggleEnabled,
  onDeleteEngine,
  onCreateEngine,
  onApproveEngine,
  onRevokeApproval,
  onFetchModels,
  onLoadModel,
  onUnloadModel,
  onDownloadModel,
  onOpenOnboardingWizard,
  onOpenMcpConnect,
  defaultExpandedModelsId = null,
  defaultModelTab = "installed",
  initialModelsByEngine,
}: EnginesDrawerProps) {
  const [showAdd, setShowAdd] = useState(false);
  const [probingId, setProbingId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedModelsId, setExpandedModelsId] = useState<string | null>(defaultExpandedModelsId);
  const [modelsByEngine, setModelsByEngine] = useState<Record<string, EngineModelsResponse>>(
    () => initialModelsByEngine ?? {}
  );
  const [modelsLoadingId, setModelsLoadingId] = useState<string | null>(null);
  const [modelTab, setModelTab] = useState<"installed" | "loras" | "catalog" | "support">(
    defaultModelTab
  );
  const [catalogKind, setCatalogKind] = useState<"models" | "loras">("models");
  const [catalogStyleFilter, setCatalogStyleFilter] = useState<
    "recommended" | "cast_adherence" | "bw_manga" | "anime" | "photoreal" | "all"
  >("recommended");
  const [showLegacyCatalog, setShowLegacyCatalog] = useState(false);
  const [compatibleLorasOnly, setCompatibleLorasOnly] = useState(true);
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

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
      onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleAdapterChange = (next: AdapterType) => {
    setAdapter(next);
    const resolved = resolveAdapterSelectionDefaults(next, {
      endpoint,
      apiKeyEnv,
      defaultModel,
    });
    setRole(resolved.role);
    setEndpoint(resolved.endpoint);
    setApiKeyEnv(resolved.apiKeyEnv);
    setDefaultModel(resolved.defaultModel);
    const guardDefaults = resolveAdapterGuardDefaults(next);
    if (guardDefaults) {
      if (
        next === "runpod_serverless" ||
        next === "fal_ai" ||
        next === "gemini_image" ||
        next === "openai_image"
      ) {
        setShowGuard(guardDefaults.showGuard);
        setRequireApproval(guardDefaults.requireApproval);
      }
      setRequireAc(guardDefaults.requireAc);
      setRequireLidOpen(guardDefaults.requireLidOpen);
      setMinFreeGb(guardDefaults.minFreeGb);
      setSafetyMarginGb(guardDefaults.safetyMarginGb);
      setMaxLeaseMinutes(guardDefaults.maxLeaseMinutes);
    }
  };

  const applyOpenDiffusersPreset = (modelId?: string) => {
    const preset = resolveOpenDiffusersPreset(
      modelId,
      engines.map((e) => e.id)
    );
    setAdapter(preset.adapter);
    setRole(preset.role);
    setName(preset.name);
    setId(preset.id);
    setEndpoint(preset.endpoint);
    setSecretEnv("");
    setApiKeyEnv(preset.apiKeyEnv);
    setDefaultModel(preset.defaultModel);
    setNodeAgentUrl("");
    setHeadroomUrl("");
    setShowDeviceLimits(false);
    setShowGuard(preset.showGuard);
    setRequireApproval(preset.requireApproval);
    setRequireAc(preset.requireAc);
    setRequireLidOpen(preset.requireLidOpen);
    setMinFreeGb(preset.minFreeGb);
    setSafetyMarginGb(preset.safetyMarginGb);
    setRejectLargeLlmGb(preset.rejectLargeLlmGb);
    setMaxLeaseMinutes(preset.maxLeaseMinutes);
    setError(null);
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
            <h2 className="text-sm font-semibold text-[#E6E8EC]">AI Engines &amp; Devices</h2>
          </div>
          <div className="flex items-center gap-1.5">
            {onOpenOnboardingWizard && (
              <button
                type="button"
                data-testid="engines-open-wizard-btn"
                onClick={onOpenOnboardingWizard}
                className="min-h-[40px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-[#00CEC9] text-xs font-semibold flex items-center gap-1 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Setup Wizard</span>
              </button>
            )}
            {onOpenMcpConnect && (
              <button
                type="button"
                data-testid="engines-mcp-connect-btn"
                aria-label="Connect AI Agent via MCP"
                title="Connect AI Agent (MCP)"
                onClick={onOpenMcpConnect}
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] text-xs font-semibold flex items-center gap-1 cursor-pointer"
              >
                <Plug className="w-3.5 h-3.5 text-[#00CEC9]" />
                <span>MCP</span>
              </button>
            )}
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
              {/* 1-Click Open Diffusers Worker Preset */}
              <div className="p-2.5 rounded-xl bg-[#0B0C0F]/80 border border-[#00CEC9]/30 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-[11px] font-semibold text-[#E6E8EC]">
                      Quick Preset: Open-Model Diffusers Worker
                    </div>
                    <p className="text-[10px] text-[#8C93A3] leading-snug">
                      Connect a local GPU or SSH-tunneled cloud pod running{" "}
                      <code className="text-[#00CEC9]">panelpress diffusers-worker</code> (keeps human approval guard ON).
                    </p>
                  </div>
                  <button
                    type="button"
                    data-testid="preset-open-diffusers-worker"
                    onClick={() => applyOpenDiffusersPreset()}
                    className="min-h-[36px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-[11px] font-semibold text-[#00CEC9] shrink-0 cursor-pointer"
                  >
                    Apply Preset
                  </button>
                </div>
                {adapter === "openai_image" && (
                  <div className="space-y-1.5 pt-1 border-t border-white/[0.06]">
                    <div className="text-[10px] text-[#8C93A3]">
                      Pick an open HuggingFace checkpoint:
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {OPEN_DIFFUSERS_WORKER_MODELS.map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          data-testid={`open-diffusers-model-${m.id.split("/").pop()?.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
                          onClick={() => setDefaultModel(m.id)}
                          title={`${m.id} — ${m.note}`}
                          className={`px-2 py-1 rounded-md border text-[10px] font-medium cursor-pointer ${
                            defaultModel === m.id
                              ? "bg-[#00CEC9]/20 border-[#00CEC9]/60 text-[#E6E8EC]"
                              : "bg-[#181B22] border-white/[0.08] text-[#A6ADBC] hover:text-[#E6E8EC]"
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                    <div className="p-1.5 rounded bg-[#12141A] border border-white/[0.06] font-mono text-[9.5px] text-[#8C93A3] break-all select-all">
                      panelpress diffusers-worker --host 127.0.0.1 --port 8000 --cache-dir /dev/shm/hf_cache --evict-cache-on-swap
                    </div>
                  </div>
                )}
              </div>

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

              {adapter === "runpod_serverless" && (
                <p
                  data-testid="runpod-serverless-hint"
                  className="text-[11px] leading-snug text-[#8C93A3] px-1"
                >
                  Use <code className="text-[#E6E8EC]">https://api.runpod.ai/v2</code> for public
                  models (<code className="text-[#E6E8EC]">qwen-image-t2i</code>,{" "}
                  <code className="text-[#E6E8EC]">qwen-image-edit-2511</code>,{" "}
                  <code className="text-[#E6E8EC]">black-forest-labs-flux-1-kontext-dev</code>) or{" "}
                  <code className="text-[#E6E8EC]">https://api.runpod.ai/v2/&lt;endpoint-id&gt;</code>{" "}
                  with <code className="text-[#E6E8EC]">RUNPOD_API_KEY</code>.
                </p>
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
                <div className="space-y-1.5">
                  <p className="text-[11px] text-[#8C93A3]">
                    Tip: In Draw Things, enable Settings → Advanced → API Server → Server Online (port 7859).
                  </p>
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
                  <span>Manual Approval Guard (optional)</span>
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
                      <span>Require Manual Approval Before Running</span>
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
                  Boolean(eng.requires_human_approval) ||
                  Boolean(eng.guard_policy?.require_human_approval) ||
                  probe.status === "approval_needed" ||
                  Boolean(approval?.approved);
                const headroom = probe.headroom;
                const lmStudioEngine =
                  engines.find((candidate) => candidate.adapter === "lm_studio") ?? null;
                const isCloudMultiRef = isCloudMultiRefAdapter(eng.adapter);
                const cloudMaxRefs = isCloudMultiRef ? resolveCloudMaxRefs(eng) : null;
                const effectiveSecretEnv =
                  eng.secret_env ??
                  probe.secret_env ??
                  eng.api_key_env ??
                  (eng.adapter === "fal_ai"
                    ? "FAL_KEY"
                    : eng.adapter === "gemini_image"
                    ? "GEMINI_API_KEY"
                    : eng.adapter === "openai_image"
                    ? "OPENAI_API_KEY"
                    : null);
                const effectiveSecretConfigured =
                  typeof eng.secret_configured === "boolean"
                    ? eng.secret_configured
                    : typeof probe.secret_configured === "boolean"
                    ? probe.secret_configured
                    : probe.shared_secret_missing
                    ? false
                    : null;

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
                        {isCloudMultiRef && (
                          <div
                            data-testid={`cloud-multiref-badges-${eng.id}`}
                            className="flex items-center gap-1.5 flex-wrap pt-1"
                          >
                            <span className="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-500/35 text-[10px] font-medium text-sky-300">
                              Cloud Multi-Ref (0 GB local VRAM)
                            </span>
                            {cloudMaxRefs != null && cloudMaxRefs > 0 && (
                              <span className="px-1.5 py-0.5 rounded bg-white/[0.06] border border-white/[0.12] text-[10px] font-mono text-[#E6E8EC]">
                                Up to {cloudMaxRefs} refs
                              </span>
                            )}
                            {effectiveSecretEnv && typeof effectiveSecretConfigured === "boolean" && (
                              <span
                                data-testid={`engine-secret-badge-${eng.id}`}
                                className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${
                                  effectiveSecretConfigured
                                    ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-300"
                                    : "bg-amber-500/15 border-amber-500/40 text-amber-200"
                                }`}
                              >
                                {effectiveSecretConfigured
                                  ? `${effectiveSecretEnv} configured`
                                  : `Missing ${effectiveSecretEnv}`}
                              </span>
                            )}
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
                              if (expandedModelsId === eng.id) {
                                await loadModelsList(eng.id);
                              }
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
                              ({modelsByEngine[eng.id].installed_count} ckpts
                              {(modelsByEngine[eng.id].lora_installed_count ?? 0) > 0
                                ? ` · ${modelsByEngine[eng.id].lora_installed_count} LoRAs`
                                : ""}
                              )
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
                        const isDrawThings = eng.adapter === "draw_things_grpc";
                        const allCheckpoints = resp?.models ?? [];
                        const allLoras = resp?.loras ?? [];
                        const allSupport = resp?.support_assets ?? [];
                        const catalogModelsCount = allCheckpoints.filter((m) => !m.installed).length;
                        const catalogLorasCount = allLoras.filter((m) => !m.installed).length;
                        const catalogTotal = catalogModelsCount + catalogLorasCount;

                        const activeDownloads = (() => {
                          const merged = new Map<string, EngineModelDownloadEvent>();
                          for (const d of resp?.active_downloads ?? []) {
                            if (d.status !== "completed") merged.set(`${d.engine_id}:${d.model}`, d);
                          }
                          for (const d of Object.values(modelDownloads)) {
                            if (d.engine_id !== eng.id) continue;
                            if (d.status === "completed") {
                              merged.delete(`${d.engine_id}:${d.model}`);
                            } else {
                              merged.set(`${d.engine_id}:${d.model}`, d);
                            }
                          }
                          return Array.from(merged.values());
                        })();

                        let sourcePool: EngineModelEntry[] = allCheckpoints;
                        if (isDrawThings) {
                          if (modelTab === "installed") {
                            sourcePool = allCheckpoints.filter((m) => m.installed);
                          } else if (modelTab === "loras") {
                            sourcePool = allLoras.filter((m) => m.installed);
                          } else if (modelTab === "support") {
                            sourcePool = allSupport;
                          } else {
                            sourcePool =
                              catalogKind === "loras"
                                ? allLoras.filter((m) => !m.installed)
                                : allCheckpoints.filter((m) => !m.installed);
                          }
                        }

                        const legacyCatalogCount = allCheckpoints.filter(
                          (m) => !m.installed && m.tier === "legacy"
                        ).length;
                        const filtered = filterEngineModelPool(sourcePool, {
                          isDrawThings,
                          modelTab,
                          catalogKind,
                          catalogStyleFilter,
                          showLegacyCatalog,
                          compatibleLorasOnly,
                          query: modelFilter,
                          allCheckpoints,
                          allLoras,
                        });

                        const triggerDownload = async (modelEntry: EngineModelEntry) => {
                          const key = `${eng.id}:${modelEntry.file}`;
                          setModelBusyKey(key);
                          setError(null);
                          try {
                            if (onDownloadModel) {
                              await onDownloadModel(eng.id, modelEntry);
                            } else {
                              await api.downloadEngineModel(eng.id, {
                                model: modelEntry.file,
                                download_url: modelEntry.download_url ?? undefined,
                                async_download: true,
                              });
                            }
                            await loadModelsList(eng.id);
                          } catch (err) {
                            setError(err instanceof Error ? err.message : "Download failed");
                          } finally {
                            setModelBusyKey(null);
                          }
                        };

                        return (
                          <div className="p-2.5 border-t border-white/[0.06] space-y-2">
                            {activeDownloads.length > 0 && (
                              <div
                                data-testid={`downloads-banner-${eng.id}`}
                                className="space-y-1.5"
                              >
                                {activeDownloads.map((dl) => (
                                  <div
                                    key={dl.job_id || dl.model}
                                    data-testid={`download-progress-${eng.id}-${dl.model}`}
                                    className={`p-2 rounded-lg border text-[10px] space-y-1 ${
                                      dl.status === "failed"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/50 text-[#E6E8EC]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    <div className="flex items-center justify-between gap-2 font-mono">
                                      <span className="truncate font-semibold text-[#E6E8EC]">
                                        {dl.model}
                                      </span>
                                      <span>{dl.status === "failed" ? "FAILED" : `${dl.pct}%`}</span>
                                    </div>
                                    <div className="break-words text-[10px] text-[#E6E8EC]/90">
                                      {dl.message || dl.status}
                                    </div>
                                    <div className="w-full h-1.5 rounded-full bg-[#0B0C0F] overflow-hidden">
                                      <div
                                        className={`h-full transition-all ${
                                          dl.status === "failed" ? "bg-[#E5484D]" : "bg-emerald-400"
                                        }`}
                                        style={{ width: `${dl.status === "failed" ? 100 : dl.pct}%` }}
                                      />
                                    </div>
                                  </div>
                                ))}
                              </div>
                            )}

                            <div className="flex items-center gap-1.5 flex-wrap">
                              {isDrawThings && (
                                <>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-installed-${eng.id}`}
                                    onClick={() => setModelTab("installed")}
                                    className={`min-h-[36px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "installed"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    Checkpoints ({resp?.installed_count ?? 0})
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-loras-${eng.id}`}
                                    onClick={() => setModelTab("loras")}
                                    className={`min-h-[36px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "loras"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    LoRAs ({resp?.lora_installed_count ?? 0})
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-catalog-${eng.id}`}
                                    onClick={() => setModelTab("catalog")}
                                    className={`min-h-[36px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "catalog"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    Catalog ({catalogTotal})
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`models-tab-support-${eng.id}`}
                                    onClick={() => setModelTab("support")}
                                    className={`min-h-[36px] px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                                      modelTab === "support"
                                        ? "bg-[#E5484D]/15 border-[#E5484D]/60 text-[#E5484D]"
                                        : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                    }`}
                                  >
                                    Support ({resp?.support_count ?? 0})
                                  </button>
                                </>
                              )}
                              <input
                                type="text"
                                value={modelFilter}
                                onChange={(e) => setModelFilter(e.target.value)}
                                placeholder="Filter models..."
                                className="flex-1 min-w-[110px] min-h-[36px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>

                            {isDrawThings && modelTab === "catalog" && (
                              <div className="space-y-1.5 text-[10px]">
                                <div className="flex items-center justify-between gap-2">
                                  <div className="flex items-center gap-1">
                                    <button
                                      type="button"
                                      data-testid={`catalog-kind-models-${eng.id}`}
                                      onClick={() => setCatalogKind("models")}
                                      className={`px-2 py-1 rounded border cursor-pointer ${
                                        catalogKind === "models"
                                          ? "bg-[#E5484D]/15 border-[#E5484D]/50 text-[#E6E8EC]"
                                          : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                      }`}
                                    >
                                      Models ({catalogModelsCount})
                                    </button>
                                    <button
                                      type="button"
                                      data-testid={`catalog-kind-loras-${eng.id}`}
                                      onClick={() => setCatalogKind("loras")}
                                      className={`px-2 py-1 rounded border cursor-pointer ${
                                        catalogKind === "loras"
                                          ? "bg-[#E5484D]/15 border-[#E5484D]/50 text-[#E6E8EC]"
                                          : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                      }`}
                                    >
                                      LoRAs ({catalogLorasCount})
                                    </button>
                                  </div>
                                  <div className="flex items-center gap-1.5 text-[#8C93A3]">
                                    {resp?.catalog_source === "fallback" && (
                                      <span className="text-amber-300">Offline fallback</span>
                                    )}
                                    <button
                                      type="button"
                                      data-testid={`refresh-catalog-${eng.id}`}
                                      disabled={modelsLoadingId === eng.id}
                                      onClick={() => void loadModelsList(eng.id, true)}
                                      className="px-2 py-1 rounded bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                    >
                                      <RefreshCw
                                        className={`w-2.5 h-2.5 ${
                                          modelsLoadingId === eng.id ? "animate-spin" : ""
                                        }`}
                                      />
                                      <span>Refresh</span>
                                    </button>
                                  </div>
                                </div>

                                {catalogKind === "models" ? (
                                  <div className="flex items-center gap-1 flex-wrap">
                                    {(
                                      [
                                        ["recommended", "Recommended"],
                                        ["cast_adherence", "Cast Sheets"],
                                        ["bw_manga", "B&W Manga"],
                                        ["anime", "Anime"],
                                        ["photoreal", "Photoreal"],
                                        ["all", "All Modern"],
                                      ] as const
                                    ).map(([key, label]) => (
                                      <button
                                        key={key}
                                        type="button"
                                        data-testid={`catalog-style-${key}-${eng.id}`}
                                        onClick={() => setCatalogStyleFilter(key)}
                                        className={`px-2 py-0.5 rounded border cursor-pointer ${
                                          catalogStyleFilter === key
                                            ? "bg-emerald-500/15 border-emerald-500/45 text-emerald-200"
                                            : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                                        }`}
                                      >
                                        {label}
                                      </button>
                                    ))}
                                    {catalogStyleFilter === "all" && legacyCatalogCount > 0 && (
                                      <button
                                        type="button"
                                        data-testid={`catalog-toggle-legacy-${eng.id}`}
                                        onClick={() => setShowLegacyCatalog((prev) => !prev)}
                                        className={`px-2 py-0.5 rounded border cursor-pointer ${
                                          showLegacyCatalog
                                            ? "bg-amber-500/15 border-amber-500/40 text-amber-200"
                                            : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                        }`}
                                      >
                                        {showLegacyCatalog
                                          ? `Hide legacy (${legacyCatalogCount})`
                                          : `Show legacy SD 1.5 / 2.x (${legacyCatalogCount})`}
                                      </button>
                                    )}
                                  </div>
                                ) : (
                                  <div className="flex items-center justify-between gap-2 text-[#8C93A3]">
                                    <span>Showing LoRAs ranked by architecture match</span>
                                    <button
                                      type="button"
                                      data-testid={`catalog-compatible-loras-${eng.id}`}
                                      onClick={() => setCompatibleLorasOnly((prev) => !prev)}
                                      className={`px-2 py-0.5 rounded border cursor-pointer ${
                                        compatibleLorasOnly
                                          ? "bg-emerald-500/15 border-emerald-500/45 text-emerald-200"
                                          : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
                                      }`}
                                    >
                                      {compatibleLorasOnly ? "Compatible only: ON" : "Compatible only: OFF"}
                                    </button>
                                  </div>
                                )}
                              </div>
                            )}

                            {isDrawThings && modelTab === "loras" && (
                              <div className="text-[10px] text-[#8C93A3]">
                                Attach installed LoRAs per panel or character in Panel Inspector / Characters.
                              </div>
                            )}

                            {modelsLoadingId === eng.id ? (
                              <div className="text-[11px] text-[#8C93A3] py-2">Loading models...</div>
                            ) : filtered.length === 0 ? (
                              <div className="text-[11px] text-[#8C93A3] py-2">
                                No matching models.
                              </div>
                            ) : (
                              <div className="space-y-1.5 max-h-72 overflow-y-auto pr-0.5">
                                {filtered.map((m) => {
                                  const dlKey = `${eng.id}:${m.file}`;
                                  const isBusy = modelBusyKey === dlKey;
                                  const kind = m.asset_kind || "checkpoint";
                                  const isNonPrimaryDrawThings =
                                    isDrawThings && kind !== "checkpoint";
                                  const missingComps = m.missing_companions ?? [];
                                  const totalRamGb = headroom?.total_ram_gb;
                                  const fitsRam =
                                    totalRamGb != null && m.ram_gb != null
                                      ? m.ram_gb <= totalRamGb
                                      : null;
                                  return (
                                    <div
                                      key={m.file}
                                      className="p-2 rounded-lg bg-[#181B22] border border-white/[0.06] space-y-1.5 min-w-0"
                                    >
                                      <div className="flex items-center justify-between gap-2 min-w-0">
                                        <div className="min-w-0">
                                          <div className="flex items-center gap-1.5 flex-wrap">
                                            <span className="text-xs font-medium text-[#E6E8EC] truncate">
                                              {m.name}
                                            </span>
                                            {m.tier === "recommended" && (
                                              <span className="px-1.5 py-0.2 rounded bg-emerald-500/15 border border-emerald-500/35 text-[9px] font-mono text-emerald-300">
                                                Recommended
                                              </span>
                                            )}
                                            {m.supports_reference && (
                                              <span className="px-1.5 py-0.2 rounded bg-sky-500/15 border border-sky-500/35 text-[9px] font-mono text-sky-300">
                                                Ref-Capable
                                              </span>
                                            )}
                                            {m.tier === "legacy" && (
                                              <span className="px-1.5 py-0.2 rounded bg-white/[0.06] border border-white/[0.1] text-[9px] font-mono text-[#8C93A3]">
                                                Legacy
                                              </span>
                                            )}
                                            {kind === "lora" && m.compatible_with_installed === false && (
                                              <span className="px-1.5 py-0.2 rounded bg-amber-500/15 border border-amber-500/35 text-[9px] font-mono text-amber-200">
                                                Incompatible arch
                                              </span>
                                            )}
                                            {fitsRam !== null && m.ram_gb != null && (
                                              <span
                                                className={`px-1.5 py-0.2 rounded border text-[9px] font-mono ${
                                                  fitsRam
                                                    ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                                                    : "bg-amber-500/15 border-amber-500/40 text-amber-200"
                                                }`}
                                              >
                                                {fitsRam
                                                  ? `Fits ${totalRamGb}GB`
                                                  : `Needs ~${m.ram_gb}GB`}
                                              </span>
                                            )}
                                            {m.min_vram_gb != null && m.min_vram_gb > 0 && (
                                              <span
                                                className={`px-1.5 py-0.2 rounded border text-[9px] font-mono ${
                                                  m.vram_fit === "exceeds"
                                                    ? "bg-amber-500/15 border-amber-500/40 text-amber-200"
                                                    : "bg-white/[0.06] border-white/[0.12] text-[#B8C0CC]"
                                                }`}
                                              >
                                                {m.min_vram_gb}GB VRAM
                                              </span>
                                            )}
                                            {m.max_refs != null && m.max_refs > 0 && (
                                              <span className="px-1.5 py-0.2 rounded bg-sky-500/15 border border-sky-500/35 text-[9px] font-mono text-sky-300">
                                                {m.max_refs} {m.max_refs === 1 ? "ref" : "refs"}
                                              </span>
                                            )}
                                            {m.lora_format && m.lora_format !== "none" && (
                                              <span className="px-1.5 py-0.2 rounded bg-purple-500/15 border border-purple-500/35 text-[9px] font-mono text-purple-200">
                                                LoRA: {m.lora_format}
                                              </span>
                                            )}
                                            {extractRecommendedGenres(m.recommended_genres).map(
                                              (genre) => (
                                                <span
                                                  key={genre}
                                                  className="px-1.5 py-0.2 rounded bg-teal-500/15 border border-teal-500/35 text-[9px] font-mono text-teal-200"
                                                >
                                                  {genre}
                                                </span>
                                              )
                                            )}
                                          </div>
                                          <div className="text-[10px] font-mono text-[#8C93A3] truncate">
                                            {m.file} · {m.family}
                                            {m.size_gb != null ? ` · ${m.size_gb} GB` : ""}
                                            {m.npu_pct != null ? ` · ${m.npu_pct}% NPU` : ""}
                                          </div>
                                          {m.recommended_for && !m.installed && (
                                            <div className="text-[10px] text-[#B8C0CC] truncate">
                                              {m.recommended_for}
                                            </div>
                                          )}
                                          {m.prefix && (
                                            <div className="text-[10px] text-[#8C93A3] truncate">
                                              Trigger: <span className="font-mono text-[#E6E8EC]">{m.prefix}</span>
                                            </div>
                                          )}
                                          {m.description && !m.installed && !m.recommended_for && (
                                            <div className="text-[10px] text-[#8C93A3] line-clamp-2 mt-0.5">
                                              {m.description}
                                            </div>
                                          )}
                                        </div>
                                        <div className="flex items-center gap-1 shrink-0">
                                          {m.loaded && (
                                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] font-mono text-emerald-300">
                                              Loaded
                                            </span>
                                          )}
                                          {m.protected ? (
                                            <span className="px-1.5 py-0.5 rounded bg-white/[0.06] border border-white/[0.1] text-[10px] font-mono text-[#8C93A3]">
                                              Resident (Protected)
                                            </span>
                                          ) : m.installed ? (
                                            isNonPrimaryDrawThings ? (
                                              <span className="px-2 py-1 rounded bg-[#12141A] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
                                                {kind === "lora" ? "Installed LoRA" : supportKindLabel(kind)}
                                              </span>
                                            ) : (
                                              <div className="flex items-center gap-1">
                                                {!isDrawThings && m.loaded && (
                                                  <button
                                                    type="button"
                                                    disabled={isBusy}
                                                    data-testid={`unload-model-${eng.id}-${m.file}`}
                                                    onClick={async () => {
                                                      setModelBusyKey(dlKey);
                                                      setError(null);
                                                      try {
                                                        if (onUnloadModel) {
                                                          await onUnloadModel(eng.id, m.file);
                                                        } else {
                                                          await api.unloadEngineModel(eng.id, {
                                                            model: m.file,
                                                          });
                                                        }
                                                        await loadModelsList(eng.id);
                                                      } catch (err) {
                                                        setError(
                                                          err instanceof Error
                                                            ? err.message
                                                            : "Unload failed"
                                                        );
                                                      } finally {
                                                        setModelBusyKey(null);
                                                      }
                                                    }}
                                                    className="min-h-[36px] px-2 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.12] text-[#E6E8EC] text-[11px] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                                  >
                                                    <Square className="w-2.5 h-2.5" />
                                                    <span>Unload</span>
                                                  </button>
                                                )}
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
                                                        await api.loadEngineModel(eng.id, {
                                                          model: m.file,
                                                        });
                                                      }
                                                      await loadModelsList(eng.id);
                                                    } catch (err) {
                                                      setError(
                                                        err instanceof Error ? err.message : "Load failed"
                                                      );
                                                    } finally {
                                                      setModelBusyKey(null);
                                                    }
                                                  }}
                                                  className="min-h-[36px] px-2.5 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                                >
                                                  <Play className="w-3 h-3" />
                                                  <span>{m.loaded ? "Reload" : "Load"}</span>
                                                </button>
                                              </div>
                                            )
                                          ) : (
                                            <button
                                              type="button"
                                              disabled={isBusy}
                                              data-testid={`download-model-${eng.id}-${m.file}`}
                                              onClick={() => void triggerDownload(m)}
                                              className="min-h-[36px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.12] text-[#E6E8EC] text-[11px] font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                            >
                                              <Download className="w-3 h-3" />
                                              <span>Download</span>
                                            </button>
                                          )}
                                        </div>
                                      </div>

                                      {missingComps.length > 0 && (
                                        <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                                          <span className="text-[10px] text-amber-300">
                                            Missing companion:
                                          </span>
                                          {missingComps.map((cf) => (
                                            <button
                                              key={cf}
                                              type="button"
                                              disabled={modelBusyKey === `${eng.id}:${cf}`}
                                              data-testid={`download-companion-${eng.id}-${cf}`}
                                              onClick={() =>
                                                void triggerDownload({
                                                  file: cf,
                                                  name: cf,
                                                  family: m.family,
                                                  asset_kind: "support",
                                                  media_type: "image",
                                                  installed: false,
                                                  loaded: false,
                                                  source: "catalog",
                                                })
                                              }
                                              className="px-2 py-0.5 rounded bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-[10px] font-mono text-amber-200 flex items-center gap-1 cursor-pointer disabled:opacity-50"
                                            >
                                              <Download className="w-2.5 h-2.5" />
                                              <span>{cf}</span>
                                            </button>
                                          ))}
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

                    {(probe.error || probe.wedged || probe.status === "wedged") && (
                      <div className="text-[11px] text-[#E5484D] bg-[#E5484D]/10 border border-[#E5484D]/30 rounded-lg px-2.5 py-1.5 space-y-2">
                        <div>
                          {probe.error || "Engine marked stalled / wedged after an incomplete render."}
                        </div>
                        {eng.adapter === "draw_things_grpc" && probe.status === "offline" && (
                          <div
                            data-testid={`drawthings-setup-hint-${eng.id}`}
                            className="text-[#E6E8EC]/90 bg-[#12141A]/70 border border-white/[0.08] rounded-md px-2 py-1"
                          >
                            Draw Things setup: open Settings → Advanced → API Server and enable Server Online (port 7859).
                          </div>
                        )}
                        {(probe.wedged || probe.status === "wedged") && (
                          <button
                            type="button"
                            disabled={probingId === eng.id}
                            data-testid={`reset-wedged-${eng.id}`}
                            onClick={async () => {
                              setProbingId(eng.id);
                              setError(null);
                              try {
                                if (onResetWedged) {
                                  await onResetWedged(eng.id);
                                } else {
                                  await api.resetEngineWedged(eng.id);
                                  await onProbeEngine(eng.id);
                                }
                              } catch (err) {
                                setError(
                                  err instanceof Error ? err.message : "Failed to clear wedged state"
                                );
                              } finally {
                                setProbingId(null);
                              }
                            }}
                            className="min-h-[32px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-[#E5484D]/45 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                          >
                            <RefreshCw
                              className={`w-3 h-3 ${probingId === eng.id ? "animate-spin" : ""}`}
                            />
                            <span>Clear Wedged &amp; Probe</span>
                          </button>
                        )}
                      </div>
                    )}

                    {/* Headroom Telemetry (for local hardware nodes or cloud errors) */}
                    {headroom && !(headroom.power_source === "cloud" && headroom.reasons.length === 0) && (
                      <div className="p-2.5 rounded-lg bg-[#12141A] border border-white/[0.06] text-[11px] text-[#8C93A3] space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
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
                          <div className="space-y-1">
                            <div className="text-[10px] uppercase tracking-wider text-[#8C93A3]">
                              Loaded LLMs on Host ({headroom.lmstudio_loaded_models.length})
                            </div>
                            <div className="flex flex-wrap gap-1">
                              {headroom.lmstudio_loaded_models.map((item, idx) => (
                                <span
                                  key={`${idx}-${formatLoadedLlmLabel(item)}`}
                                  className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] font-mono text-[10px] text-amber-300"
                                >
                                  {formatLoadedLlmLabel(item)}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        {(() => {
                          const normalizedErr = (probe.error || "").trim();
                          const uniqueReasons = Array.from(
                            new Set(
                              (headroom.reasons ?? [])
                                .map((r) => (r || "").trim())
                                .filter((r) => r && r !== normalizedErr)
                            )
                          );
                          return uniqueReasons.length > 0 ? (
                            <div className="text-[#E5484D] break-words">
                              {uniqueReasons.join(" · ")}
                            </div>
                          ) : null;
                        })()}
                        {(!headroom.eligible || headroom.lmstudio_loaded_models.length > 0) && (
                          <div className="flex items-center gap-1.5 flex-wrap pt-0.5">
                            {headroom.lmstudio_loaded_models.length > 0 && lmStudioEngine && (
                              <button
                                type="button"
                                data-testid={`headroom-unload-lmstudio-${eng.id}`}
                                disabled={modelBusyKey === `${lmStudioEngine.id}:__unload__`}
                                onClick={async () => {
                                  setModelBusyKey(`${lmStudioEngine.id}:__unload__`);
                                  setError(null);
                                  try {
                                    if (onUnloadModel) {
                                      await onUnloadModel(lmStudioEngine.id);
                                    } else {
                                      await api.unloadEngineModel(lmStudioEngine.id);
                                    }
                                    await onProbeEngine(eng.id);
                                    if (expandedModelsId === eng.id) {
                                      await loadModelsList(eng.id);
                                    }
                                  } catch (err) {
                                    setError(
                                      err instanceof Error
                                        ? err.message
                                        : "Failed to unload LM Studio"
                                    );
                                  } finally {
                                    setModelBusyKey(null);
                                  }
                                }}
                                className="min-h-[34px] px-2.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/50 text-[11px] font-semibold text-[#E5484D] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                              >
                                <Square className="w-3 h-3" />
                                <span>Unload LM Studio &amp; Re-Probe</span>
                              </button>
                            )}
                            {!headroom.eligible && (
                              <button
                                type="button"
                                data-testid={`recheck-headroom-${eng.id}`}
                                disabled={probingId === eng.id}
                                onClick={async () => {
                                  setProbingId(eng.id);
                                  setError(null);
                                  try {
                                    await onProbeEngine(eng.id);
                                  } catch (err) {
                                    setError(err instanceof Error ? err.message : "Re-check failed");
                                  } finally {
                                    setProbingId(null);
                                  }
                                }}
                                className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-50"
                              >
                                <RefreshCw
                                  className={`w-3 h-3 ${probingId === eng.id ? "animate-spin" : ""}`}
                                />
                                <span>Re-check Headroom</span>
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Protected Node / Cloud Spend 1-Tap Approval Controls */}
                    {isProtected && (() => {
                      const maxLeaseMinutes = Math.max(
                        60,
                        Math.min(1440, Math.round(eng.guard_policy?.max_lease_minutes ?? 1440))
                      );
                      const maxLeaseHours = Math.max(1, Math.floor(maxLeaseMinutes / 60));
                      const remTotalMins =
                        approval?.approved && approval.seconds_remaining != null
                          ? Math.ceil(approval.seconds_remaining / 60)
                          : null;
                      const remDisplay =
                        remTotalMins == null
                          ? "active"
                          : remTotalMins >= 60
                          ? `${Math.floor(remTotalMins / 60)}h${
                              remTotalMins % 60 > 0 ? ` ${remTotalMins % 60}m` : ""
                            }`
                          : `${remTotalMins}m`;
                      return (
                        <div className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.08] space-y-2">
                          <div className="flex items-center justify-between text-[11px] gap-2 flex-wrap">
                            <div className="flex items-center gap-1.5 font-semibold text-[#E6E8EC]">
                              <ShieldCheck className="w-3.5 h-3.5 text-[#E5484D]" />
                              <span>
                                {eng.adapter === "runpod_serverless" ||
                                eng.adapter === "openai_image" ||
                                eng.adapter === "fal_ai" ||
                                eng.adapter === "gemini_image"
                                  ? "Cloud Spend Lease ($0 Idle)"
                                  : "Active Approval Session"}
                              </span>
                            </div>
                            {approval?.approved ? (
                              <span
                                data-testid={`approval-status-${eng.id}`}
                                className="text-emerald-300 font-mono"
                              >
                                {approval.scope} ({remDisplay} / {maxLeaseHours}h max)
                              </span>
                            ) : (
                              <span className="text-[#E5484D]">Approval Required</span>
                            )}
                          </div>
                          <div className="grid grid-cols-3 sm:grid-cols-6 gap-1.5">
                            <button
                              type="button"
                              data-testid={`approve-panel-${eng.id}`}
                              onClick={() => void onApproveEngine(eng.id, "panel", 30, { extend: false })}
                              className="min-h-[38px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                            >
                              Panel 30m
                            </button>
                            <button
                              type="button"
                              data-testid={`approve-batch-${eng.id}`}
                              onClick={() => void onApproveEngine(eng.id, "batch", 240, { extend: false })}
                              className="min-h-[38px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                            >
                              Batch 240m
                            </button>
                            <button
                              type="button"
                              data-testid={`approve-window-${eng.id}`}
                              title={`Grant or stack +60m window lease (up to ${maxLeaseHours}h max)`}
                              onClick={() => void onApproveEngine(eng.id, "window", 60, { extend: true })}
                              className="min-h-[38px] px-1.5 rounded-lg bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/40 text-[11px] font-semibold text-sky-200 cursor-pointer"
                            >
                              Window 60m (+60m)
                            </button>
                            {maxLeaseMinutes >= 480 && (
                              <button
                                type="button"
                                data-testid={`approve-window-8h-${eng.id}`}
                                title="Grant an 8-hour window lease"
                                onClick={() => void onApproveEngine(eng.id, "window", 480, { extend: false })}
                                className="min-h-[38px] px-1.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
                              >
                                8h
                              </button>
                            )}
                            <button
                              type="button"
                              data-testid={`approve-window-max-${eng.id}`}
                              title={`Grant full ${maxLeaseHours}-hour window lease`}
                              onClick={() =>
                                void onApproveEngine(eng.id, "window", maxLeaseMinutes, { extend: false })
                              }
                              className="min-h-[38px] px-1.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-[11px] font-semibold text-emerald-200 cursor-pointer"
                            >
                              {maxLeaseHours}h
                            </button>
                            <button
                              type="button"
                              data-testid={`revoke-approval-${eng.id}`}
                              onClick={() => void onRevokeApproval(eng.id)}
                              className="min-h-[38px] px-1.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/50 text-[11px] font-semibold text-[#E5484D] flex items-center justify-center gap-1 cursor-pointer"
                            >
                              <ShieldOff className="w-3 h-3" />
                              <span>Revoke</span>
                            </button>
                          </div>
                        </div>
                      );
                    })()}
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

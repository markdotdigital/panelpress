import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Eye,
  Lock,
  MapPin,
  Plus,
  RefreshCw,
  Save,
  Shirt,
  Sparkles,
  Trash2,
  Users,
  Volume2,
  X,
} from "lucide-react";
import type {
  CastMember,
  CastSheetLayout,
  CastSheetPosePreset,
  CastWardrobeState,
  EngineEntry,
  EngineModelEntry,
  LocationProfile,
  ProjectState,
} from "../types/api";
import {
  auditCastSheet,
  autoCastVoices,
  type CastSheetPreviewResponse,
  type CastSheetQaResponse,
  deleteCastVoiceRef,
  fetchEngineModels,
  patchProject,
  previewCastSheet,
  previewVoice,
  projectFileUrl,
  uploadCastVoiceRef,
  upsertLocation,
} from "../api/client";
import { filterCompatibleLoras, filterImageCheckpoints } from "../utils/slice3";

export interface CastSheetGenerationOpts {
  stateId?: string | null;
  engineId?: string | null;
  model?: string | null;
  useQwenCharsheet?: boolean;
  sheetLayout?: CastSheetLayout;
  posePreset?: CastSheetPosePreset;
  usePoseControlnet?: boolean | null;
  artStyle?: string | null;
  sheetNotes?: string | null;
  customPrompt?: string | null;
  customNegative?: string | null;
  seed?: number | null;
  referenceImagePath?: string | null;
}

export interface CastTurnaroundOpts {
  heroImagePath?: string | null;
  engineId?: string | null;
  model?: string | null;
  posePreset?: CastSheetPosePreset;
  seed?: number | null;
  allowInsufficientOverride?: boolean;
}

const ART_STYLE_PRESETS: Array<{ label: string; value: string }> = [
  { label: "Auto", value: "" },
  { label: "1980s Cel Noir", value: "1980s hand-drawn cel animation, film noir lighting" },
  { label: "Modern Anime Cel", value: "crisp modern anime cel shading, clean linework" },
  { label: "Manga Ink", value: "monochrome manga ink screentone illustration" },
  { label: "Western Comic", value: "bold western comic book ink and vibrant color" },
  { label: "Painterly", value: "rich painterly digital concept art" },
];

const SHEET_LAYOUT_OPTIONS: Array<{ value: CastSheetLayout; label: string }> = [
  { value: "auto", label: "Auto (1024×1024 turnaround or 832×1216 portrait)" },
  { value: "portrait", label: "Hero Portrait (832×1216)" },
  { value: "square", label: "Square Portrait (1024×1024)" },
  { value: "turnaround", label: "3-View Turnaround (1344×768)" },
];

const POSE_PRESET_OPTIONS: Array<{ value: CastSheetPosePreset; label: string }> = [
  { value: "a_pose", label: "Neutral A-Pose (Recommended)" },
  { value: "relaxed_standing", label: "Relaxed Standing" },
  { value: "dynamic", label: "Dynamic Pose" },
];

function sufficiencyBadgeStyle(sufficiency?: string): string {
  switch (sufficiency) {
    case "recommended":
      return "bg-emerald-500/15 border-emerald-500/40 text-emerald-200";
    case "usable":
      return "bg-sky-500/15 border-sky-500/40 text-sky-200";
    case "limited":
      return "bg-amber-500/15 border-amber-400/40 text-amber-200";
    default:
      return "bg-[#E5484D]/15 border-[#E5484D]/50 text-[#E6E8EC]";
  }
}

export function isImageModelId(modelName: string | null | undefined): boolean {
  if (!modelName) return false;
  return /z[-_]?image|qwen[-_]?image|characterdesignsheet|flux|sdxl|nova|wai|chroma|blueprint|illustrious|pony|noob|ideogram|krea|ernie|hidream|minimax|gpt[-_]?image|dall[-_]?e|fal[-_]?ai\/|gemini[-_a-z0-9./]*image|nano[-_]?banana|cloud_(?:flux_kontext|flux_2|gemini_image|gpt_image)/i.test(
    modelName
  );
}

interface CastBibleModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  engines?: EngineEntry[];
  installedLoras?: EngineModelEntry[];
  cacheBust: number;
  onSaveCast: (nextCast: Record<string, CastMember>) => Promise<void>;
  onGenerateCastSheet: (
    profileId: string,
    opts?: CastSheetGenerationOpts
  ) => Promise<void>;
  onBuildTurnaroundSheet?: (
    profileId: string,
    opts?: CastTurnaroundOpts
  ) => Promise<void>;
  onGenerateMissingSheets?: (opts?: CastSheetGenerationOpts) => Promise<void>;
  onRemoveCastSheet: (
    profileId: string,
    imagePath: string,
    stateId?: string | null
  ) => Promise<void>;
  onProjectUpdated?: (project: ProjectState) => void;
}

function emptyCastDraft(): {
  id: string;
  name: string;
  canonical_hair_lock: string;
  palette_locks: string;
  default_wardrobe: string;
  accessories: string;
  negative_hair_bans: string;
  art_style: string;
  sheet_layout: CastSheetLayout;
  sheet_notes: string;
} {
  return {
    id: "",
    name: "",
    canonical_hair_lock: "",
    palette_locks: "",
    default_wardrobe: "",
    accessories: "",
    negative_hair_bans: "",
    art_style: "",
    sheet_layout: "auto",
    sheet_notes: "",
  };
}

export function CastBibleModal({
  open,
  onClose,
  project,
  engines = [],
  installedLoras = [],
  cacheBust,
  onSaveCast,
  onGenerateCastSheet,
  onBuildTurnaroundSheet,
  onGenerateMissingSheets,
  onRemoveCastSheet,
  onProjectUpdated,
}: CastBibleModalProps) {
  const [draftCast, setDraftCast] = useState<Record<string, CastMember>>(() =>
    structuredClone(project.cast)
  );
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [busyProfileId, setBusyProfileId] = useState<string | null>(null);
  const [batchBusy, setBatchBusy] = useState(false);
  const [addingNew, setAddingNew] = useState(false);
  const [newForm, setNewForm] = useState(emptyCastDraft);
  const [error, setError] = useState<string | null>(null);
  const [selectedEngineId, setSelectedEngineId] = useState<string>(
    () => project.cast_sheet_engine_id ?? ""
  );
  const [selectedModel, setSelectedModel] = useState<string>(
    () => project.cast_sheet_model ?? ""
  );
  const [lockedEngineId, setLockedEngineId] = useState<string>(
    () => project.cast_sheet_engine_id ?? ""
  );
  const [lockedModel, setLockedModel] = useState<string>(
    () => project.cast_sheet_model ?? ""
  );
  const [styleLockBusy, setStyleLockBusy] = useState(false);
  const [rerollMismatchedBusy, setRerollMismatchedBusy] = useState(false);
  const [lockedEngineModels, setLockedEngineModels] = useState<EngineModelEntry[]>([]);
  const [addingStateFor, setAddingStateFor] = useState<string | null>(null);
  const [newStateForm, setNewStateForm] = useState<{
    id: string;
    label: string;
    wardrobe: string;
    accessories: string;
    sheet_notes: string;
  }>({ id: "", label: "", wardrobe: "", accessories: "", sheet_notes: "" });
  const [busyStateKey, setBusyStateKey] = useState<string | null>(null);
  const [useQwenCharsheet, setUseQwenCharsheet] = useState<boolean>(false);
  const [usePoseControlnet, setUsePoseControlnet] = useState<boolean>(true);
  const [allowInsufficientOverride, setAllowInsufficientOverride] = useState<boolean>(false);
  const [ambientMoodByLoc, setAmbientMoodByLoc] = useState<Record<string, string>>(() => {
    const initial: Record<string, string> = {};
    for (const [id, loc] of Object.entries(project.locations ?? {})) {
      initial[id] = loc.ambient_mood ?? "";
    }
    return initial;
  });
  const [savingLocId, setSavingLocId] = useState<string | null>(null);
  const [turnaroundBusyProfileId, setTurnaroundBusyProfileId] = useState<string | null>(null);
  const [engineModels, setEngineModels] = useState<EngineModelEntry[]>([]);
  const [lightboxSheet, setLightboxSheet] = useState<{
    url: string;
    name: string;
    path: string;
  } | null>(null);
  const [refSheetByProfile, setRefSheetByProfile] = useState<Record<string, string>>({});
  const [seedByProfile, setSeedByProfile] = useState<Record<string, string>>({});
  const [inspectOpenByProfile, setInspectOpenByProfile] = useState<Record<string, boolean>>({});
  const [previewByProfile, setPreviewByProfile] = useState<Record<string, CastSheetPreviewResponse>>({});
  const [previewBusyProfileId, setPreviewBusyProfileId] = useState<string | null>(null);
  const [previewErrorByProfile, setPreviewErrorByProfile] = useState<Record<string, string>>({});
  const [voiceRefBusyProfileId, setVoiceRefBusyProfileId] = useState<string | null>(null);
  const [voiceRefMsgByProfile, setVoiceRefMsgByProfile] = useState<Record<string, string>>({});
  const [sheetQaByProfile, setSheetQaByProfile] = useState<Record<string, CastSheetQaResponse>>({});
  const [sheetQaBusyProfileId, setSheetQaBusyProfileId] = useState<string | null>(null);
  const [sheetQaErrorByProfile, setSheetQaErrorByProfile] = useState<Record<string, string>>({});
  const [overrideEnabledByProfile, setOverrideEnabledByProfile] = useState<Record<string, boolean>>({});
  const [customPromptByProfile, setCustomPromptByProfile] = useState<Record<string, string>>({});
  const [customNegByProfile, setCustomNegByProfile] = useState<Record<string, string>>({});
  const [voiceBusyProfileId, setVoiceBusyProfileId] = useState<string | null>(null);
  const [autoCastBusy, setAutoCastBusy] = useState(false);

  useEffect(() => {
    if (!open || !selectedEngineId) {
      setEngineModels([]);
      return;
    }
    let cancelled = false;
    fetchEngineModels(selectedEngineId, { includeCatalog: false, includeVideo: false })
      .then((res) => {
        if (!cancelled) {
          setEngineModels(res.models ?? []);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setEngineModels([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, selectedEngineId]);

  useEffect(() => {
    if (!open || !lockedEngineId) {
      setLockedEngineModels([]);
      return;
    }
    let cancelled = false;
    fetchEngineModels(lockedEngineId, { includeCatalog: false, includeVideo: false })
      .then((res) => {
        if (!cancelled) {
          setLockedEngineModels(res.models ?? []);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLockedEngineModels([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, lockedEngineId]);

  useEffect(() => {
    if (open && !dirty) {
      setDraftCast(structuredClone(project.cast));
    }
  }, [open, project.cast, dirty]);

  useEffect(() => {
    if (open) {
      setError(null);
      setDraftCast(structuredClone(project.cast));
      setDirty(false);
      setLockedEngineId(project.cast_sheet_engine_id ?? "");
      setLockedModel(project.cast_sheet_model ?? "");
      setSelectedEngineId(project.cast_sheet_engine_id ?? "");
      setSelectedModel(project.cast_sheet_model ?? "");
      setAddingStateFor(null);
      const nextLocMoods: Record<string, string> = {};
      for (const [id, loc] of Object.entries(project.locations ?? {})) {
        nextLocMoods[id] = loc.ambient_mood ?? "";
      }
      setAmbientMoodByLoc(nextLocMoods);
    }
  }, [open, project.slug]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    setLockedEngineId(project.cast_sheet_engine_id ?? "");
    setLockedModel(project.cast_sheet_model ?? "");
  }, [project.cast_sheet_engine_id, project.cast_sheet_model]);

  useEffect(() => {
    setAmbientMoodByLoc((prev) => {
      const next: Record<string, string> = {};
      for (const [id, loc] of Object.entries(project.locations ?? {})) {
        next[id] = id in prev ? prev[id] : (loc.ambient_mood ?? "");
      }
      return next;
    });
  }, [project.locations]);

  useEffect(() => {
    setSheetQaByProfile({});
    setSheetQaErrorByProfile({});
    setPreviewByProfile({});
    setPreviewErrorByProfile({});
    setRefSheetByProfile({});
    setSeedByProfile({});
    setInspectOpenByProfile({});
    setOverrideEnabledByProfile({});
    setCustomPromptByProfile({});
    setCustomNegByProfile({});
    setLightboxSheet(null);
  }, [project.slug]);

  const mergeLiveCastAssets = (
    draft: Record<string, CastMember>
  ): Record<string, CastMember> => {
    const merged: Record<string, CastMember> = {};
    for (const [id, m] of Object.entries(draft)) {
      const live = project.cast[id];
      if (!live) {
        merged[id] = m;
        continue;
      }
      const nextStates: Record<string, CastWardrobeState> = {};
      for (const [sid, st] of Object.entries(m.wardrobe_states ?? {})) {
        const liveState = live.wardrobe_states?.[sid];
        nextStates[sid] = liveState
          ? {
              ...st,
              sheet_paths: [...(liveState.sheet_paths ?? [])],
              latest_sheet_qa: liveState.latest_sheet_qa ?? null,
            }
          : st;
      }
      merged[id] = {
        ...m,
        sheet_paths: live.sheet_paths ?? m.sheet_paths,
        variant_sheets: live.variant_sheets ?? m.variant_sheets,
        latest_sheet_qa: live.latest_sheet_qa ?? m.latest_sheet_qa,
        sheet_engine_id: live.sheet_engine_id ?? m.sheet_engine_id,
        sheet_model: live.sheet_model ?? m.sheet_model,
        voice_ref_audio_path:
          m.voice_ref_audio_path !== undefined ? m.voice_ref_audio_path : live.voice_ref_audio_path,
        wardrobe_states: nextStates,
      };
    }
    return merged;
  };

  const auditionAudioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (!open && auditionAudioRef.current) {
      auditionAudioRef.current.pause();
      auditionAudioRef.current = null;
    }
    return () => {
      if (auditionAudioRef.current) {
        auditionAudioRef.current.pause();
        auditionAudioRef.current = null;
      }
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
      if (lightboxSheet) {
        setLightboxSheet(null);
        return;
      }
      onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose, lightboxSheet]);

  if (!open) return null;

  const members = Object.values(draftCast);
  const missingSheetCount = Object.values(project.cast).filter(
    (m) => (m.sheet_paths ?? []).length === 0
  ).length;
  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const filteredModels = filterImageCheckpoints(engineModels);
  const filteredLockedModels = filterImageCheckpoints(lockedEngineModels);
  const activeProjectEngine = engines.find(
    (e) => e.id === project.default_image_engine_id
  );
  const activeProjectImageModel =
    activeProjectEngine?.role === "both" &&
    typeof activeProjectEngine.extra?.default_image_model === "string" &&
    activeProjectEngine.extra.default_image_model.trim()
      ? activeProjectEngine.extra.default_image_model.trim()
      : activeProjectEngine?.default_model || activeProjectEngine?.last_probe?.active_model;

  // Detect mixed or mismatched character sheet engines/models across cast
  const membersWithSheets = members.filter((m) => {
    const live = project.cast[m.id] ?? m;
    return (live.sheet_paths ?? []).length > 0;
  });
  const distinctModels = new Set(
    membersWithSheets
      .map((m) => (project.cast[m.id]?.sheet_model ?? m.sheet_model ?? "").trim())
      .filter(Boolean)
  );
  const distinctEngines = new Set(
    membersWithSheets
      .map((m) => (project.cast[m.id]?.sheet_engine_id ?? m.sheet_engine_id ?? "").trim())
      .filter(Boolean)
  );
  const hasMixedSheets = distinctModels.size > 1 || distinctEngines.size > 1;
  const targetLockedEngine = (
    lockedEngineId ||
    project.cast_sheet_engine_id ||
    project.default_image_engine_id ||
    ""
  ).trim();
  const targetLockedModel = (
    lockedModel ||
    project.cast_sheet_model ||
    activeProjectImageModel ||
    ""
  ).trim();
  const hasExplicitLock = Boolean(
    lockedEngineId ||
      lockedModel ||
      project.cast_sheet_engine_id ||
      project.cast_sheet_model
  );
  const mismatchedMembers = membersWithSheets.filter((m) => {
    const live = project.cast[m.id] ?? m;
    const mEng = (live.sheet_engine_id ?? "").trim();
    const mMod = (live.sheet_model ?? "").trim();
    if (hasExplicitLock) {
      const engMismatch = Boolean(lockedEngineId && mEng !== lockedEngineId);
      const modMismatch = Boolean(lockedModel && mMod !== lockedModel);
      return engMismatch || modMismatch;
    }
    if (!hasMixedSheets) return false;
    const engDiff = Boolean(targetLockedEngine && mEng && mEng !== targetLockedEngine);
    const modDiff = Boolean(targetLockedModel && mMod && mMod !== targetLockedModel);
    return engDiff || modDiff;
  });

  const handleSaveStyleLock = async (nextEngineId: string, nextModel: string) => {
    setLockedEngineId(nextEngineId);
    setLockedModel(nextModel);
    setSelectedEngineId(nextEngineId);
    setSelectedModel(nextModel);
    setStyleLockBusy(true);
    setError(null);
    try {
      const updated = await patchProject(project.slug, {
        cast_sheet_engine_id: nextEngineId || null,
        cast_sheet_model: nextModel || null,
      });
      onProjectUpdated?.(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save cast sheet style lock");
    } finally {
      setStyleLockBusy(false);
    }
  };

  const handleRerollMismatched = async () => {
    if (mismatchedMembers.length === 0) return;
    setRerollMismatchedBusy(true);
    setError(null);
    try {
      if (dirty) {
        const merged = mergeLiveCastAssets(draftCast);
        await onSaveCast(merged);
        setDraftCast(merged);
        setDirty(false);
      }
      for (const m of mismatchedMembers) {
        await onGenerateCastSheet(m.id, {
          ...buildSheetOptsForProfile(m.id),
          engineId: lockedEngineId || selectedEngineId || null,
          model: lockedModel || selectedModel || null,
        });
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to re-roll mismatched character sheets"
      );
    } finally {
      setRerollMismatchedBusy(false);
    }
  };
  const compatibleCastLoras = filterCompatibleLoras(
    installedLoras,
    selectedModel || activeProjectImageModel
  );
  const sheetOpts: CastSheetGenerationOpts = {
    engineId: selectedEngineId || null,
    model: selectedModel || null,
    ...(useQwenCharsheet ? { useQwenCharsheet: true } : {}),
  };

  const buildSheetOptsForProfile = (profileId: string): CastSheetGenerationOpts => {
    const opts: CastSheetGenerationOpts = {
      engineId: selectedEngineId || null,
      model: selectedModel || null,
      ...(useQwenCharsheet ? { useQwenCharsheet: true } : {}),
    };
    if (!usePoseControlnet) {
      opts.usePoseControlnet = false;
    }
    const refPath = (refSheetByProfile[profileId] ?? "").trim();
    if (refPath) {
      opts.referenceImagePath = refPath;
    }
    const rawSeed = (seedByProfile[profileId] ?? "").trim();
    if (rawSeed) {
      const parsedSeed = Number(rawSeed);
      if (Number.isFinite(parsedSeed)) {
        opts.seed = Math.trunc(parsedSeed);
      }
    }
    if (overrideEnabledByProfile[profileId]) {
      const cp = (customPromptByProfile[profileId] ?? "").trim();
      const cn = (customNegByProfile[profileId] ?? "").trim();
      if (cp) opts.customPrompt = cp;
      if (cn) opts.customNegative = cn;
    }
    return opts;
  };

  const loadPromptPreview = async (member: CastMember) => {
    setPreviewBusyProfileId(member.id);
    setPreviewErrorByProfile((prev) => ({ ...prev, [member.id]: "" }));
    const rawSeed = (seedByProfile[member.id] ?? "").trim();
    const parsedSeed = rawSeed && Number.isFinite(Number(rawSeed)) ? Math.trunc(Number(rawSeed)) : null;
    try {
      const res = await previewCastSheet(project.slug, member.id, {
        engine_id: selectedEngineId || null,
        model: selectedModel || null,
        use_qwen_charsheet: useQwenCharsheet,
        seed: parsedSeed,
        use_pose_controlnet: usePoseControlnet,
        reference_image_path: (refSheetByProfile[member.id] ?? "").trim() || null,
        custom_prompt: overrideEnabledByProfile[member.id]
          ? (customPromptByProfile[member.id] ?? "").trim() || null
          : null,
        custom_negative: overrideEnabledByProfile[member.id]
          ? (customNegByProfile[member.id] ?? "").trim() || null
          : null,
        member_override: {
          name: member.name,
          canonical_hair_lock: member.canonical_hair_lock,
          palette_locks: member.palette_locks ?? [],
          default_wardrobe: member.default_wardrobe,
          accessories: member.accessories,
          negative_hair_bans: member.negative_hair_bans,
          art_style: member.art_style ?? "",
          sheet_layout: member.sheet_layout ?? "auto",
          sheet_pose: member.sheet_pose ?? "a_pose",
          sheet_notes: member.sheet_notes ?? "",
          lora_name: member.lora_name,
          lora_strength: member.lora_strength,
        },
      });
      setPreviewByProfile((prev) => ({ ...prev, [member.id]: res }));
      setCustomPromptByProfile((prev) => ({
        ...prev,
        [member.id]: prev[member.id] || res.positive_prompt,
      }));
      setCustomNegByProfile((prev) => ({
        ...prev,
        [member.id]: prev[member.id] || res.negative_prompt,
      }));
    } catch (err) {
      setPreviewErrorByProfile((prev) => ({
        ...prev,
        [member.id]: err instanceof Error ? err.message : "Failed to preview prompt",
      }));
    } finally {
      setPreviewBusyProfileId(null);
    }
  };

  const updateMemberField = (
    id: string,
    patch: Partial<CastMember>
  ) => {
    setDirty(true);
    setDraftCast((prev) => {
      const existing = prev[id];
      if (!existing) return prev;
      return {
        ...prev,
        [id]: { ...existing, ...patch },
      };
    });
  };

  const handleSaveAll = async () => {
    setSaving(true);
    setError(null);
    try {
      const merged = mergeLiveCastAssets(draftCast);
      await onSaveCast(merged);
      setDraftCast(merged);
      setDirty(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save characters");
    } finally {
      setSaving(false);
    }
  };

  const createNewMember = async (andGenerateSheet: boolean) => {
    const cleanName = newForm.name.trim();
    if (!cleanName) {
      setError("Character name is required.");
      return;
    }
    const rawId =
      newForm.id.trim() ||
      cleanName
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, "_")
        .replace(/^[_-]+|[_-]+$/g, "");
    if (!rawId) {
      setError("Valid profile id is required.");
      return;
    }
    if (draftCast[rawId]) {
      setError(`Character ID '${rawId}' already exists.`);
      return;
    }
    const member: CastMember = {
      id: rawId,
      name: cleanName,
      canonical_hair_lock: newForm.canonical_hair_lock.trim(),
      palette_locks: newForm.palette_locks
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      default_wardrobe: newForm.default_wardrobe.trim(),
      accessories: newForm.accessories.trim(),
      negative_hair_bans: newForm.negative_hair_bans
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      lora_name: null,
      lora_strength: 0.75,
      art_style: newForm.art_style.trim(),
      sheet_layout: newForm.sheet_layout,
      sheet_notes: newForm.sheet_notes.trim(),
      sheet_paths: [],
      variant_sheets: {},
    };
    const nextCast = { ...mergeLiveCastAssets(draftCast), [rawId]: member };
    setSaving(true);
    setError(null);
    try {
      await onSaveCast(nextCast);
      setDraftCast(nextCast);
      setDirty(false);
      setNewForm(emptyCastDraft());
      setAddingNew(false);
      if (andGenerateSheet) {
        setBusyProfileId(rawId);
        try {
          await onGenerateCastSheet(rawId, sheetOpts);
        } finally {
          setBusyProfileId(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add character");
    } finally {
      setSaving(false);
    }
  };

  const handleAddMember = async (e: React.FormEvent) => {
    e.preventDefault();
    await createNewMember(false);
  };

  const handleDeleteMember = async (id: string) => {
    const nextCast = mergeLiveCastAssets(draftCast);
    delete nextCast[id];
    setSaving(true);
    setError(null);
    try {
      await onSaveCast(nextCast);
      setDraftCast(nextCast);
      setDirty(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete character");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      data-testid="cast-bible-modal"
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-end sm:items-center justify-center p-0 sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Characters & Looks"
    >
      <div className="w-full sm:max-w-2xl bg-[#12141A] border border-white/[0.08] rounded-t-2xl sm:rounded-2xl shadow-2xl max-h-[90dvh] flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 flex-wrap shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Users className="w-4 h-4 text-[#E5484D] shrink-0" />
            <h2 className="text-sm font-semibold text-[#E6E8EC] truncate">
              Characters &amp; Looks ({members.length})
            </h2>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {members.length > 0 && (
              <button
                type="button"
                data-testid="cast-modal-autocast-voices"
                disabled={autoCastBusy || batchBusy}
                title="Design unique Qwen3-VoiceDesign prompts for all characters using Qwen4"
                onClick={async () => {
                  setAutoCastBusy(true);
                  setError(null);
                  try {
                    if (dirty) {
                      const merged = mergeLiveCastAssets(draftCast);
                      await onSaveCast(merged);
                      setDraftCast(merged);
                      setDirty(false);
                    }
                    const res = await autoCastVoices(project.slug, false);
                    setDraftCast(structuredClone(res.project.cast));
                    onProjectUpdated?.(res.project);
                  } catch (err) {
                    setError(
                      err instanceof Error ? err.message : "Auto-casting voices failed"
                    );
                  } finally {
                    setAutoCastBusy(false);
                  }
                }}
                className="min-h-[38px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-xs font-semibold text-[#00CEC9] flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
              >
                <Volume2 className="w-3.5 h-3.5" />
                <span>{autoCastBusy ? "Casting Voices..." : "Auto-Cast Voices"}</span>
              </button>
            )}
            {onGenerateMissingSheets && missingSheetCount > 0 && (
              <button
                type="button"
                data-testid="cast-modal-gen-missing"
                disabled={batchBusy || Boolean(busyProfileId)}
                onClick={async () => {
                  setBatchBusy(true);
                  setError(null);
                  try {
                    if (dirty) {
                      const merged = mergeLiveCastAssets(draftCast);
                      await onSaveCast(merged);
                      setDraftCast(merged);
                      setDirty(false);
                    }
                    await onGenerateMissingSheets(sheetOpts);
                  } finally {
                    setBatchBusy(false);
                  }
                }}
                className="min-h-[38px] px-2.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/50 text-xs font-semibold text-amber-200 flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>
                  {batchBusy
                    ? "Generating..."
                    : `Generate Missing Sheets (${missingSheetCount})`}
                </span>
              </button>
            )}
            <button
              type="button"
              data-testid="cast-modal-add-btn"
              onClick={() => setAddingNew((v) => !v)}
              className="min-h-[38px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Profile</span>
            </button>
            {dirty && (
              <button
                type="button"
                data-testid="cast-modal-save-btn"
                disabled={saving}
                onClick={() => void handleSaveAll()}
                className="min-h-[38px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1 cursor-pointer disabled:opacity-50"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{saving ? "Saving..." : "Save Cast"}</span>
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close Characters & Looks"
              className="min-h-[38px] min-w-[38px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 overflow-y-auto space-y-3">
          {/* Wave 2 Project Style & Sheet Consistency Banner */}
          <div
            data-testid="cast-style-consistency-banner"
            className="p-3 rounded-xl bg-[#0B0C0F] border border-white/[0.08] space-y-2"
          >
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#E6E8EC]">
                <Lock className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
                <span>Character Style &amp; Sheet Consistency</span>
              </div>
              <span className="px-2 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#CBD5E1]">
                Style: {project.style_preset || "Custom / Default"}
              </span>
            </div>

            {imageEngines.length > 0 && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <div>
                  <label
                    htmlFor="cast-locked-engine-select"
                    className="block text-[10px] text-[#8C93A3] mb-0.5"
                  >
                    Locked Sheet Engine
                  </label>
                  <select
                    id="cast-locked-engine-select"
                    data-testid="cast-locked-engine-select"
                    disabled={styleLockBusy}
                    value={lockedEngineId}
                    onChange={(e) => {
                      void handleSaveStyleLock(e.target.value, "");
                    }}
                    className="w-full h-9 py-1.5 px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  >
                    <option value="">Auto (Project Default Engine)</option>
                    {imageEngines.map((eng) => (
                      <option key={eng.id} value={eng.id}>
                        {eng.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label
                    htmlFor="cast-locked-model-select"
                    className="block text-[10px] text-[#8C93A3] mb-0.5"
                  >
                    Locked Sheet Model
                  </label>
                  <select
                    id="cast-locked-model-select"
                    data-testid="cast-locked-model-select"
                    disabled={styleLockBusy}
                    value={lockedModel}
                    onChange={(e) => {
                      void handleSaveStyleLock(lockedEngineId, e.target.value);
                    }}
                    className="w-full h-9 py-1.5 px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  >
                    <option value="">Auto / Engine Default</option>
                    {lockedModel &&
                      !filteredLockedModels.some((m) => m.file === lockedModel) && (
                        <option value={lockedModel}>{lockedModel}</option>
                      )}
                    {filteredLockedModels.map((m) => (
                      <option key={m.file} value={m.file}>
                        {m.name || m.file}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}

            {(hasMixedSheets || mismatchedMembers.length > 0) && (
              <div className="p-2 rounded-lg bg-amber-500/15 border border-amber-400/45 flex items-center justify-between gap-2 flex-wrap">
                <div className="flex items-center gap-1.5 text-[11px] text-amber-200 min-w-0">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-300" />
                  <span>
                    {mismatchedMembers.length > 0
                      ? `${mismatchedMembers.length} character sheet(s) use a different engine/model (${mismatchedMembers
                          .map((m) => m.name)
                          .join(", ")}).`
                      : "Character sheets were generated with mixed engines or models."}
                  </span>
                </div>
                {mismatchedMembers.length > 0 && (
                  <button
                    type="button"
                    data-testid="cast-reroll-mismatched-btn"
                    disabled={rerollMismatchedBusy || batchBusy || Boolean(busyProfileId)}
                    onClick={() => void handleRerollMismatched()}
                    className="min-h-[34px] px-2.5 rounded-lg bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/60 text-[11px] font-semibold text-amber-100 flex items-center gap-1.5 cursor-pointer disabled:opacity-45 shrink-0"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    <span>
                      {rerollMismatchedBusy ? "Re-rolling..." : "Re-roll Mismatched Sheets"}
                    </span>
                  </button>
                )}
              </div>
            )}
          </div>
          <details className="rounded-xl bg-[#181B22] border border-white/[0.08]">
            <summary className="px-2.5 py-2 text-[11px] font-medium text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer select-none">
              One-off sheet override (optional — uses locked engine &amp; model above by default)
            </summary>
            <div className="p-2.5 pt-1 border-t border-white/[0.06] flex flex-wrap items-center gap-2">
            {imageEngines.length > 0 && (
              <>
                <label
                  htmlFor="cast-sheet-engine-select"
                  className="text-[11px] font-medium text-[#8C93A3] shrink-0"
                >
                  Sheet Engine
                </label>
                <select
                  id="cast-sheet-engine-select"
                  data-testid="cast-sheet-engine-select"
                  value={selectedEngineId}
                  onChange={(e) => {
                    setSelectedEngineId(e.target.value);
                    setSelectedModel("");
                  }}
                  className="h-9 py-1.5 leading-normal flex-1 min-w-[190px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                >
                  <option value="">
                    Auto (Dedicated Character Sheet model if available)
                  </option>
                  {imageEngines.map((eng) => {
                    const showDefault =
                      eng.default_model &&
                      (eng.role === "image" || isImageModelId(eng.default_model));
                    return (
                      <option key={eng.id} value={eng.id}>
                        {eng.name}
                        {showDefault ? ` · ${eng.default_model}` : ""}
                      </option>
                    );
                  })}
                </select>
                {selectedEngineId && (
                  <div className="flex items-center gap-2 flex-1 min-w-[220px]">
                    <label
                      htmlFor="cast-sheet-model-select"
                      className="text-[11px] font-medium text-[#8C93A3] shrink-0"
                    >
                      Sheet Model
                    </label>
                    <select
                      id="cast-sheet-model-select"
                      aria-label="Sheet Model"
                      data-testid="cast-sheet-model-select"
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="h-9 py-1.5 leading-normal flex-1 min-w-[160px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                    >
                      <option value="">Auto / Engine Default</option>
                      {filteredModels.map((m) => (
                        <option key={m.file} value={m.file}>
                          {m.name || m.file}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </>
            )}
            <div
              className={`w-full flex items-center justify-between gap-3 flex-wrap text-[11px] text-[#8C93A3] ${
                imageEngines.length > 0 ? "pt-1 border-t border-white/[0.06]" : ""
              }`}
            >
              <label className="flex items-center gap-1.5 cursor-pointer text-[#E6E8EC]">
                <input
                  type="checkbox"
                  data-testid="cast-use-qwen-charsheet-toggle"
                  checked={useQwenCharsheet}
                  onChange={(e) => setUseQwenCharsheet(e.target.checked)}
                />
                <span>
                  Use Qwen 2.1 (<code className="font-mono text-[#00CEC9]">qwen_image_2.1_q8p.ckpt</code>)
                </span>
              </label>
              {imageEngines.length > 0 && (
                <>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="cast-pose-controlnet-toggle"
                      checked={usePoseControlnet}
                      onChange={(e) => setUsePoseControlnet(e.target.checked)}
                    />
                    <span>OpenPose ControlNet (auto when engine supports Pose)</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      data-testid="cast-insufficient-override-toggle"
                      checked={allowInsufficientOverride}
                      onChange={(e) => setAllowInsufficientOverride(e.target.checked)}
                    />
                    <span>Allow turnaround override on weak/unknown models</span>
                  </label>
                </>
              )}
            </div>
            </div>
          </details>

          {error && (
            <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}

          {addingNew && (
            <form
              onSubmit={handleAddMember}
              className="p-3 rounded-xl bg-[#181B22] border border-[#E5484D]/45 space-y-2.5"
            >
              <div className="text-xs font-semibold text-[#E6E8EC]">Add Character</div>
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  data-testid="cast-new-name"
                  placeholder="Display Name (e.g. Papa Bear)"
                  value={newForm.name}
                  onChange={(e) => setNewForm((p) => ({ ...p, name: e.target.value }))}
                  className="min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                />
                <input
                  type="text"
                  data-testid="cast-new-id"
                  placeholder="Profile ID (optional, e.g. papa_bear)"
                  value={newForm.id}
                  onChange={(e) => setNewForm((p) => ({ ...p, id: e.target.value }))}
                  className="min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                />
              </div>
              <input
                type="text"
                placeholder="Identity / Hair / Species Lock"
                value={newForm.canonical_hair_lock}
                onChange={(e) =>
                  setNewForm((p) => ({ ...p, canonical_hair_lock: e.target.value }))
                }
                className="w-full min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
              />
              <input
                type="text"
                data-testid="cast-new-palette-locks"
                placeholder="Palette Locks (comma-separated, e.g. crimson hair streak, navy jacket)"
                value={newForm.palette_locks}
                onChange={(e) =>
                  setNewForm((p) => ({ ...p, palette_locks: e.target.value }))
                }
                className="w-full min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
              />
              <input
                type="text"
                data-testid="cast-new-wardrobe"
                placeholder="Default Wardrobe (e.g. blue plaid vest, trousers)"
                value={newForm.default_wardrobe}
                onChange={(e) =>
                  setNewForm((p) => ({ ...p, default_wardrobe: e.target.value }))
                }
                className="w-full min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
              />
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  placeholder="Accessories"
                  value={newForm.accessories}
                  onChange={(e) => setNewForm((p) => ({ ...p, accessories: e.target.value }))}
                  className="min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                />
                <input
                  type="text"
                  placeholder="Negative bans (comma-separated)"
                  value={newForm.negative_hair_bans}
                  onChange={(e) =>
                    setNewForm((p) => ({ ...p, negative_hair_bans: e.target.value }))
                  }
                  className="min-h-[38px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                />
              </div>
              <div className="flex justify-end gap-2 flex-wrap">
                <button
                  type="button"
                  onClick={() => setAddingNew(false)}
                  className="min-h-[36px] px-3 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#8C93A3] cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  data-testid="cast-new-submit"
                  disabled={saving || Boolean(busyProfileId)}
                  className="min-h-[36px] px-3 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.12] text-[#E6E8EC] text-xs font-medium cursor-pointer disabled:opacity-45"
                >
                  Add Character
                </button>
                <button
                  type="button"
                  data-testid="cast-modal-add-and-gen-btn"
                  disabled={saving || Boolean(busyProfileId)}
                  onClick={() => void createNewMember(true)}
                  className="min-h-[36px] px-3 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-45"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Add & Generate Sheet</span>
                </button>
              </div>
            </form>
          )}

          {members.length === 0 ? (
            <p className="text-xs text-[#8C93A3] py-6 text-center">
              No characters yet. Add one above or ask the AI Assistant to create your cast.
            </p>
          ) : (
            members.map((member) => {
              const liveMember = project.cast[member.id] ?? member;
              const sheets = liveMember.sheet_paths ?? [];
              const isBusy =
                busyProfileId === member.id ||
                turnaroundBusyProfileId === member.id ||
                batchBusy;
              return (
                <div
                  key={member.id}
                  data-testid={`cast-card-${member.id}`}
                  className="p-3 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2.5"
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
                        {member.id}
                      </span>
                      <span className="text-xs font-semibold text-[#E6E8EC] truncate">
                        {member.name}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <button
                        type="button"
                        data-testid={`cast-inspect-prompt-${member.id}`}
                        onClick={() => {
                          const nextOpen = !inspectOpenByProfile[member.id];
                          setInspectOpenByProfile((prev) => ({
                            ...prev,
                            [member.id]: nextOpen,
                          }));
                          if (nextOpen) {
                            void loadPromptPreview(member);
                          }
                        }}
                        className="min-h-[34px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-white/[0.10] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                      >
                        <Eye className="w-3 h-3 text-[#8C93A3]" />
                        <span>{inspectOpenByProfile[member.id] ? "Hide Prompt" : "Inspect Prompt"}</span>
                      </button>
                      <button
                        type="button"
                        data-testid={`cast-modal-gen-${member.id}`}
                        disabled={isBusy}
                        onClick={async () => {
                          setBusyProfileId(member.id);
                          setError(null);
                          setSheetQaByProfile((prev) => {
                            if (!(member.id in prev)) return prev;
                            const next = { ...prev };
                            delete next[member.id];
                            return next;
                          });
                          try {
                            if (dirty) {
                              const merged = mergeLiveCastAssets(draftCast);
                              await onSaveCast(merged);
                              setDraftCast(merged);
                              setDirty(false);
                            }
                            await onGenerateCastSheet(
                              member.id,
                              buildSheetOptsForProfile(member.id)
                            );
                          } finally {
                            setBusyProfileId(null);
                          }
                        }}
                        className="min-h-[34px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-[#E5484D]/45 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-45"
                      >
                        <Sparkles className="w-3 h-3 text-[#E5484D]" />
                        <span>{busyProfileId === member.id ? "Generating..." : "Gen Sheet"}</span>
                      </button>
                      {sheets.length > 0 && (
                        <button
                          type="button"
                          data-testid={`cast-modal-audit-${member.id}`}
                          disabled={isBusy || sheetQaBusyProfileId === member.id}
                          title="Check this character sheet for visual consistency"
                          onClick={async () => {
                            setSheetQaBusyProfileId(member.id);
                            setSheetQaErrorByProfile((prev) => ({ ...prev, [member.id]: "" }));
                            try {
                              const qaRes = await auditCastSheet(project.slug, member.id, {
                                sheet_path: (refSheetByProfile[member.id] ?? "").trim() || sheets[0],
                                use_vlm: true,
                                sheet_layout: "auto",
                              });
                              setSheetQaByProfile((prev) => ({ ...prev, [member.id]: qaRes }));
                            } catch (err) {
                              setSheetQaErrorByProfile((prev) => ({
                                ...prev,
                                [member.id]:
                                  err instanceof Error ? err.message : "Cast sheet audit failed",
                              }));
                            } finally {
                              setSheetQaBusyProfileId(null);
                            }
                          }}
                          className="min-h-[34px] px-2.5 rounded-lg bg-sky-500/10 hover:bg-sky-500/20 border border-sky-500/40 text-[11px] font-semibold text-sky-200 flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          <Eye className="w-3 h-3 text-sky-300" />
                          <span>
                            {sheetQaBusyProfileId === member.id ? "Auditing..." : "Audit Sheet"}
                          </span>
                        </button>
                      )}
                      {onBuildTurnaroundSheet && sheets.length > 0 && (
                        <button
                          type="button"
                          data-testid={`cast-modal-turnaround-${member.id}`}
                          disabled={isBusy}
                          title="Generate Side & Back views from Hero sheet and stitch a 1920×1024 3-view turnaround"
                          onClick={async () => {
                              setTurnaroundBusyProfileId(member.id);
                              setError(null);
                              setSheetQaByProfile((prev) => {
                                if (!(member.id in prev)) return prev;
                                const next = { ...prev };
                                delete next[member.id];
                                return next;
                              });
                              try {
                                if (dirty) {
                                  const merged = mergeLiveCastAssets(draftCast);
                                  await onSaveCast(merged);
                                  setDraftCast(merged);
                                  setDirty(false);
                                }
                              const rawSeed = (seedByProfile[member.id] ?? "").trim();
                              const parsedSeed =
                                rawSeed && Number.isFinite(Number(rawSeed))
                                  ? Math.trunc(Number(rawSeed))
                                  : null;
                              await onBuildTurnaroundSheet(member.id, {
                                heroImagePath: (refSheetByProfile[member.id] ?? "").trim() || sheets[0],
                                engineId: selectedEngineId || null,
                                model: selectedModel || null,
                                posePreset: member.sheet_pose ?? "a_pose",
                                seed: parsedSeed,
                                allowInsufficientOverride,
                              });
                            } finally {
                              setTurnaroundBusyProfileId(null);
                            }
                          }}
                          className="min-h-[34px] px-2.5 rounded-lg bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/40 text-[11px] font-semibold text-emerald-200 flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          <Sparkles className="w-3 h-3 text-emerald-300" />
                          <span>
                            {turnaroundBusyProfileId === member.id
                              ? "Building 3-View..."
                              : "Build 3-View Sheet"}
                          </span>
                        </button>
                      )}
                      <button
                        type="button"
                        aria-label={`Delete ${member.name}`}
                        disabled={saving}
                        onClick={() => void handleDeleteMember(member.id)}
                        className="min-h-[34px] min-w-[34px] flex items-center justify-center rounded-lg bg-[#12141A] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Sheet thumbnails */}
                  {sheets.length > 0 && (
                    <div className="space-y-2">
                      <div className="flex flex-wrap gap-2">
                        {sheets.map((sp) => {
                          const thumbUrl = projectFileUrl(project.slug, sp, cacheBust);
                          return (
                            <div
                              key={sp}
                              className="relative group rounded-lg overflow-hidden border border-white/[0.12] bg-[#0B0C0F]"
                            >
                              <button
                                type="button"
                                data-testid={`cast-sheet-thumb-${member.id}`}
                                onClick={() =>
                                  setLightboxSheet({
                                    url: thumbUrl,
                                    name: member.name,
                                    path: sp,
                                  })
                                }
                                title="Click to inspect full-size character sheet"
                                className="block cursor-zoom-in"
                              >
                                <img
                                  src={thumbUrl}
                                  alt={`${member.name} sheet`}
                                  className="w-16 h-16 object-cover block"
                                />
                              </button>
                              <button
                                type="button"
                                aria-label={`Remove sheet ${sp}`}
                                onClick={() => void onRemoveCastSheet(member.id, sp)}
                                className="absolute top-0.5 right-0.5 w-5 h-5 rounded-full bg-black/75 text-white text-[11px] flex items-center justify-center hover:bg-[#E5484D] cursor-pointer"
                              >
                                ×
                              </button>
                            </div>
                          );
                        })}
                      </div>
                      {sheetQaErrorByProfile[member.id] && (
                        <div className="text-[11px] text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg px-2.5 py-1.5">
                          {sheetQaErrorByProfile[member.id]}
                        </div>
                      )}
                      {(() => {
                        const manualQa = sheetQaByProfile[member.id];
                        const activeSheet = (sheets[0] ?? "").replace(/^\/+/, "");
                        const selectedSheet = (
                          (refSheetByProfile[member.id] ?? "").trim() || activeSheet
                        ).replace(/^\/+/, "");
                        const normalizedSheets = new Set(
                          sheets.map((sp) => sp.replace(/^\/+/, ""))
                        );
                        const liveQa = liveMember.latest_sheet_qa;
                        const persistedQa =
                          liveQa &&
                          activeSheet &&
                          (!liveQa.sheet_path ||
                            liveQa.sheet_path.replace(/^\/+/, "") === activeSheet)
                            ? liveQa
                            : null;
                        const manualPath = manualQa
                          ? manualQa.sheet_path.replace(/^\/+/, "")
                          : "";
                        const qa =
                          manualQa &&
                          selectedSheet &&
                          manualPath === selectedSheet &&
                          normalizedSheets.has(manualPath)
                            ? manualQa.qa_report
                            : persistedQa;
                        if (!qa) return null;
                        return (
                          <div
                            data-testid={`cast-sheet-qa-${member.id}`}
                            className={`rounded-lg border px-2.5 py-2 text-[11px] space-y-1 ${
                              qa.passed
                                ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-100"
                                : "bg-[#E5484D]/10 border-[#E5484D]/45 text-[#E6E8EC]"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 flex-wrap">
                              <span className="font-semibold flex items-center gap-1.5 flex-wrap">
                                <span>
                                  Sheet QA: {qa.passed ? "PASS" : "REROLL RECOMMENDED"} · {qa.score}/100
                                  {qa.effective_layout && qa.figure_count != null
                                    ? ` · ${qa.effective_layout} (${qa.figure_count} fig${qa.row_count && qa.row_count > 1 ? `/${qa.row_count} rows` : ""})`
                                    : ""}
                                </span>
                                {qa.auto_healed && (
                                  <span
                                    data-testid={`cast-sheet-healed-${member.id}`}
                                    className="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-200 text-[9px] font-bold uppercase tracking-wide"
                                  >
                                    Auto-Healed
                                  </span>
                                )}
                              </span>
                              <span className="text-[10px] font-mono opacity-80">
                                {qa.vlm_model || qa.vlm_mode}
                              </span>
                            </div>
                            {qa.heal_action && (
                              <p className="text-[10px] text-amber-200/90">
                                Repair: {qa.heal_action}
                              </p>
                            )}
                            {(() => {
                              const checklist: Record<string, boolean> = {
                                ...(qa.hair_lock_ok !== undefined
                                  ? { hair_color_streak_ok: qa.hair_lock_ok }
                                  : {}),
                                ...(qa.palette_lock_ok !== undefined
                                  ? { costume_palette_ok: qa.palette_lock_ok }
                                  : {}),
                                ...(qa.artifact_blotch_free_ok !== undefined
                                  ? { artifact_blotches_free_ok: qa.artifact_blotch_free_ok }
                                  : {}),
                                ...(qa.trait_checklist ?? {}),
                              };
                              const entries = Object.entries(checklist);
                              if (entries.length === 0) return null;
                              return (
                                <div
                                  data-testid={`cast-sheet-trait-checklist-${member.id}`}
                                  className="flex flex-wrap gap-1 pt-0.5"
                                >
                                  {entries.map(([key, ok]) => {
                                    const friendlyMap: Record<string, string> = {
                                      hair_color_streak_ok: "Hair",
                                      costume_palette_ok: "Outfit Colors",
                                      artifact_blotches_free_ok: "Clean Art",
                                    };
                                    const friendlyLabel =
                                      friendlyMap[key] ??
                                      key
                                        .replace(/_ok$/i, "")
                                        .replace(/_/g, " ")
                                        .replace(/\b\w/g, (ch) => ch.toUpperCase());
                                    return (
                                      <span
                                        key={key}
                                        className={`px-1.5 py-0.5 rounded border text-[9px] font-mono ${
                                          ok
                                            ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-200"
                                            : "bg-[#E5484D]/20 border-[#E5484D]/50 text-[#F3999C]"
                                        }`}
                                      >
                                        {friendlyLabel}: {ok ? "OK" : "FAIL"}
                                      </span>
                                    );
                                  })}
                                </div>
                              );
                            })()}
                            {qa.notes && <p className="text-[11px] opacity-90">{qa.notes}</p>}
                            {qa.defects.length > 0 && (
                              <ul className="list-disc pl-4 space-y-0.5 text-[10px] opacity-90">
                                {qa.defects.slice(0, 4).map((d, i) => (
                                  <li key={i}>{d}</li>
                                ))}
                              </ul>
                            )}
                          </div>
                        );
                      })()}
                    </div>
                  )}

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">Name</label>
                      <input
                        type="text"
                        value={member.name}
                        onChange={(e) =>
                          updateMemberField(member.id, { name: e.target.value })
                        }
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Sheet Layout
                      </label>
                      <select
                        data-testid={`cast-layout-select-${member.id}`}
                        aria-label={`Sheet Layout for ${member.name}`}
                        value={member.sheet_layout ?? "auto"}
                        onChange={(e) =>
                          updateMemberField(member.id, {
                            sheet_layout: e.target.value as CastSheetLayout,
                          })
                        }
                        className="w-full h-9 py-1.5 leading-normal px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      >
                        {SHEET_LAYOUT_OPTIONS.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Pose Lock
                      </label>
                      <select
                        data-testid={`cast-pose-select-${member.id}`}
                        aria-label={`Pose Lock for ${member.name}`}
                        value={member.sheet_pose ?? "a_pose"}
                        onChange={(e) =>
                          updateMemberField(member.id, {
                            sheet_pose: e.target.value as CastSheetPosePreset,
                          })
                        }
                        className="w-full h-9 py-1.5 leading-normal px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      >
                        {POSE_PRESET_OPTIONS.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Identity / Hair Lock
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-identity-${member.id}`}
                        value={member.canonical_hair_lock}
                        onChange={(e) =>
                          updateMemberField(member.id, { canonical_hair_lock: e.target.value })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Palette Locks (comma-separated)
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-palette-locks-${member.id}`}
                        placeholder="e.g. crimson hair streak, black trenchcoat, emerald eyes"
                        value={(member.palette_locks ?? []).join(", ")}
                        onChange={(e) =>
                          updateMemberField(member.id, {
                            palette_locks: e.target.value
                              .split(",")
                              .map((s) => s.trim())
                              .filter(Boolean),
                          })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Default Wardrobe
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-wardrobe-${member.id}`}
                        value={member.default_wardrobe}
                        onChange={(e) =>
                          updateMemberField(member.id, { default_wardrobe: e.target.value })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Accessories (Included in Sheets)
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-accessories-${member.id}`}
                        placeholder="Props, jewelry, signature items (or leave empty)"
                        value={member.accessories}
                        onChange={(e) =>
                          updateMemberField(member.id, { accessories: e.target.value })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Negative Bans
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-negative-bans-${member.id}`}
                        value={(member.negative_hair_bans ?? []).join(", ")}
                        onChange={(e) =>
                          updateMemberField(member.id, {
                            negative_hair_bans: e.target.value
                              .split(",")
                              .map((s) => s.trim())
                              .filter(Boolean),
                          })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <div className="flex items-center justify-between gap-2 mb-1 flex-wrap">
                        <label className="block text-[10px] text-[#8C93A3]">
                          Art Style Lock
                        </label>
                        <div className="flex items-center gap-1 flex-wrap">
                          {ART_STYLE_PRESETS.map((preset) => {
                            const active = (member.art_style ?? "") === preset.value;
                            return (
                              <button
                                key={preset.label}
                                type="button"
                                onClick={() =>
                                  updateMemberField(member.id, { art_style: preset.value })
                                }
                                className={`px-1.5 py-0.5 rounded text-[10px] border cursor-pointer ${
                                  active
                                    ? "bg-[#E5484D]/20 border-[#E5484D]/60 text-[#E6E8EC]"
                                    : "bg-[#12141A] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                                }`}
                              >
                                {preset.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <input
                        type="text"
                        data-testid={`cast-art-style-${member.id}`}
                        placeholder="Leave blank for engine default, or e.g. 1980s hand-drawn cel animation"
                        value={member.art_style ?? ""}
                        onChange={(e) =>
                          updateMemberField(member.id, { art_style: e.target.value })
                        }
                        className="w-full min-h-[34px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Reference Sheet Notes (Pose / Framing / Lighting)
                      </label>
                      <textarea
                        rows={2}
                        data-testid={`cast-sheet-notes-${member.id}`}
                        placeholder="Optional pose, expression, or framing direction used only for sheet generation"
                        value={member.sheet_notes ?? ""}
                        onChange={(e) =>
                          updateMemberField(member.id, { sheet_notes: e.target.value })
                        }
                        className="w-full px-2 py-1.5 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                      />
                    </div>
                    <div className="sm:col-span-2">
                      <div className="flex items-center justify-between gap-2 mb-0.5">
                        <label className="block text-[10px] text-[#8C93A3]">
                          Voice Design (Qwen3-VoiceDesign Prompt)
                        </label>
                        <button
                          type="button"
                          data-testid={`cast-voice-audition-${member.id}`}
                          disabled={voiceBusyProfileId === member.id}
                          onClick={async () => {
                            setVoiceBusyProfileId(member.id);
                            setError(null);
                            try {
                              const sampleLine = `Hi, I'm ${member.name}. Let's check the alley before the rain clears.`;
                              const res = await previewVoice(project.slug, {
                                text: sampleLine,
                                instruct: (member.voice_description ?? "").trim(),
                                cast_id: member.id,
                                voice: (member.voice_id ?? "").trim() || null,
                                voice_id: (member.voice_id ?? "").trim() || null,
                                speed: member.voice_speed ?? 1.0,
                                engine_id: (member.voice_engine_id ?? "").trim() || null,
                                exaggeration: member.voice_exaggeration ?? 0.5,
                                cfg_weight: member.voice_cfg_weight ?? 0.5,
                              });
                              if (res.audio_url && typeof Audio !== "undefined") {
                                if (auditionAudioRef.current) {
                                  auditionAudioRef.current.pause();
                                  auditionAudioRef.current = null;
                                }
                                const sep = res.audio_url.includes("?") ? "&" : "?";
                                const audio = new Audio(`${res.audio_url}${sep}cb=${Date.now()}`);
                                auditionAudioRef.current = audio;
                                await audio.play();
                              } else if (
                                typeof window !== "undefined" &&
                                "speechSynthesis" in window &&
                                typeof SpeechSynthesisUtterance !== "undefined"
                              ) {
                                window.speechSynthesis.speak(
                                  new SpeechSynthesisUtterance(sampleLine)
                                );
                              }
                            } catch (err) {
                              setError(
                                err instanceof Error ? err.message : "Voice audition failed"
                              );
                            } finally {
                              setVoiceBusyProfileId(null);
                            }
                          }}
                          className="px-2 py-0.5 rounded bg-[#12141A] hover:bg-[#1F232C] border border-[#00CEC9]/45 text-[10px] font-medium text-[#00CEC9] flex items-center gap-1 cursor-pointer disabled:opacity-45"
                        >
                          <Volume2 className="w-3 h-3" />
                          <span>
                            {voiceBusyProfileId === member.id ? "Voicing..." : "Audition"}
                          </span>
                        </button>
                      </div>
                      <input
                        type="text"
                        data-testid={`cast-voice-desc-${member.id}`}
                        placeholder="e.g. Gravelly noir detective, mid-low cynical baritone, measured drawl"
                        value={member.voice_description ?? ""}
                        onChange={(e) =>
                          updateMemberField(member.id, { voice_description: e.target.value })
                        }
                        className="w-full min-h-[34px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                      <div className="mt-2 grid grid-cols-1 sm:grid-cols-2 gap-2">
                        <div>
                          <label
                            htmlFor={`cast-voice-id-${member.id}`}
                            className="block text-[10px] text-[#8C93A3] mb-0.5"
                          >
                            Voice ID (Timbre / Kokoro)
                          </label>
                          <input
                            id={`cast-voice-id-${member.id}`}
                            type="text"
                            list="panelpress-tts-voice-ids"
                            data-testid={`cast-voice-id-${member.id}`}
                            placeholder="auto-assign (e.g. af_heart, am_michael)"
                            value={member.voice_id ?? ""}
                            onChange={(e) =>
                              updateMemberField(member.id, {
                                voice_id: e.target.value.trim() ? e.target.value : null,
                              })
                            }
                            className="w-full min-h-[32px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`cast-voice-speed-${member.id}`}
                            className="flex items-center justify-between text-[10px] text-[#8C93A3] mb-0.5"
                          >
                            <span>Voice Speed</span>
                            <span className="font-mono text-[#E6E8EC]">
                              {(member.voice_speed ?? 1.0).toFixed(2)}×
                            </span>
                          </label>
                          <input
                            id={`cast-voice-speed-${member.id}`}
                            type="range"
                            data-testid={`cast-voice-speed-${member.id}`}
                            aria-valuetext={`${(member.voice_speed ?? 1.0).toFixed(2)}x speed`}
                            min={0.7}
                            max={1.4}
                            step={0.05}
                            value={member.voice_speed ?? 1.0}
                            onChange={(e) =>
                              updateMemberField(member.id, {
                                voice_speed: Number(e.target.value),
                              })
                            }
                            className="w-full h-8 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
                          />
                        </div>
                        <div className="sm:col-span-2">
                          <label
                            htmlFor={`cast-voice-engine-${member.id}`}
                            className="block text-[10px] text-[#8C93A3] mb-0.5"
                          >
                            Character TTS Engine (Chatterbox / Kokoro / VoiceDesign)
                          </label>
                          <select
                            id={`cast-voice-engine-${member.id}`}
                            data-testid={`cast-voice-engine-${member.id}`}
                            value={member.voice_engine_id ?? ""}
                            onChange={(e) =>
                              updateMemberField(member.id, {
                                voice_engine_id: e.target.value.trim() ? e.target.value : null,
                              })
                            }
                            className="w-full min-h-[32px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                          >
                            <option value="">Issue Default TTS Engine</option>
                            {(engines ?? [])
                              .filter((eng) => eng.enabled && (eng.role === "tts" || eng.role === "both"))
                              .map((eng) => (
                                <option key={eng.id} value={eng.id}>
                                  {eng.name} ({eng.id})
                                </option>
                              ))}
                          </select>
                        </div>
                        <div>
                          <label
                            htmlFor={`cast-voice-exag-${member.id}`}
                            className="flex items-center justify-between text-[10px] text-[#8C93A3] mb-0.5"
                          >
                            <span>Expressiveness (Exaggeration)</span>
                            <span className="font-mono text-[#E6E8EC]">
                              {(member.voice_exaggeration ?? 0.5).toFixed(2)}
                            </span>
                          </label>
                          <input
                            id={`cast-voice-exag-${member.id}`}
                            type="range"
                            data-testid={`cast-voice-exaggeration-${member.id}`}
                            aria-valuetext={`${(member.voice_exaggeration ?? 0.5).toFixed(2)} expressiveness`}
                            min={0.25}
                            max={2.0}
                            step={0.05}
                            value={member.voice_exaggeration ?? 0.5}
                            onChange={(e) =>
                              updateMemberField(member.id, {
                                voice_exaggeration: Number(e.target.value),
                              })
                            }
                            className="w-full h-8 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
                          />
                        </div>
                        <div>
                          <label
                            htmlFor={`cast-voice-cfg-${member.id}`}
                            className="flex items-center justify-between text-[10px] text-[#8C93A3] mb-0.5"
                          >
                            <span>Pace Adherence (CFG)</span>
                            <span className="font-mono text-[#E6E8EC]">
                              {(member.voice_cfg_weight ?? 0.5).toFixed(2)}
                            </span>
                          </label>
                          <input
                            id={`cast-voice-cfg-${member.id}`}
                            type="range"
                            data-testid={`cast-voice-cfg-${member.id}`}
                            aria-valuetext={`${(member.voice_cfg_weight ?? 0.5).toFixed(2)} pace adherence`}
                            min={0.0}
                            max={1.0}
                            step={0.05}
                            value={member.voice_cfg_weight ?? 0.5}
                            onChange={(e) =>
                              updateMemberField(member.id, {
                                voice_cfg_weight: Number(e.target.value),
                              })
                            }
                            className="w-full h-8 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
                          />
                        </div>
                        <div
                          data-testid={`cast-voice-ref-panel-${member.id}`}
                          className="sm:col-span-2 mt-1 p-2 rounded bg-[#0E1016] border border-white/[0.07] space-y-1.5"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="text-[10px] font-medium text-[#C5CBD8]">
                              Zero-Shot Voice Clone Reference Clip (WAV/MP3/OGG/M4A)
                            </span>
                            <div className="flex items-center gap-1.5">
                              <label
                                htmlFor={`cast-voice-ref-input-${member.id}`}
                                className={`px-2 py-1 rounded text-[10px] font-medium border cursor-pointer transition-colors ${
                                  voiceRefBusyProfileId === member.id
                                    ? "bg-white/5 border-white/10 text-[#8C93A3] opacity-60 pointer-events-none"
                                    : "bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border-[#00CEC9]/45 text-[#00CEC9]"
                                }`}
                              >
                                {voiceRefBusyProfileId === member.id
                                  ? "Uploading..."
                                  : member.voice_ref_audio_path
                                  ? "Replace Clip"
                                  : "Upload Ref Clip"}
                              </label>
                              <input
                                id={`cast-voice-ref-input-${member.id}`}
                                data-testid={`cast-voice-ref-input-${member.id}`}
                                type="file"
                                accept=".wav,.mp3,.ogg,.flac,.m4a,audio/*"
                                className="sr-only"
                                onChange={async (e) => {
                                  const f = e.target.files?.[0];
                                  e.target.value = "";
                                  if (!f) return;
                                  setVoiceRefBusyProfileId(member.id);
                                  setVoiceRefMsgByProfile((prev) => ({ ...prev, [member.id]: "" }));
                                  try {
                                    const res = await uploadCastVoiceRef(
                                      project.slug,
                                      member.id,
                                      f,
                                      member.voice_ref_text ?? ""
                                    );
                                    setDraftCast((prev) => {
                                      const cur = prev[member.id];
                                      if (!cur) return prev;
                                      return {
                                        ...prev,
                                        [member.id]: {
                                          ...cur,
                                          voice_ref_audio_path: res.voice_ref_audio_path,
                                          voice_ref_text: res.voice_ref_text,
                                        },
                                      };
                                    });
                                    onProjectUpdated?.(res.project);
                                    setVoiceRefMsgByProfile((prev) => ({
                                      ...prev,
                                      [member.id]: `Uploaded ${(res.size_bytes / 1024).toFixed(1)} KB reference clip.`,
                                    }));
                                  } catch (err) {
                                    setVoiceRefMsgByProfile((prev) => ({
                                      ...prev,
                                      [member.id]:
                                        err instanceof Error ? err.message : "Voice ref upload failed",
                                    }));
                                  } finally {
                                    setVoiceRefBusyProfileId(null);
                                  }
                                }}
                              />
                              {member.voice_ref_audio_path && (
                                <button
                                  type="button"
                                  data-testid={`cast-voice-ref-delete-${member.id}`}
                                  disabled={voiceRefBusyProfileId === member.id}
                                  onClick={async () => {
                                    setVoiceRefBusyProfileId(member.id);
                                    try {
                                      const res = await deleteCastVoiceRef(project.slug, member.id);
                                      setDraftCast((prev) => {
                                        const cur = prev[member.id];
                                        if (!cur) return prev;
                                        return {
                                          ...prev,
                                          [member.id]: {
                                            ...cur,
                                            voice_ref_audio_path: null,
                                            voice_ref_text: "",
                                          },
                                        };
                                      });
                                      onProjectUpdated?.(res.project);
                                      setVoiceRefMsgByProfile((prev) => ({
                                        ...prev,
                                        [member.id]: "Cleared voice reference clip.",
                                      }));
                                    } catch (err) {
                                      setVoiceRefMsgByProfile((prev) => ({
                                        ...prev,
                                        [member.id]:
                                          err instanceof Error ? err.message : "Failed to clear clip",
                                      }));
                                    } finally {
                                      setVoiceRefBusyProfileId(null);
                                    }
                                  }}
                                  className="px-2 py-1 rounded text-[10px] font-medium bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/40 text-[#FCA5A5] cursor-pointer disabled:opacity-50"
                                >
                                  Clear
                                </button>
                              )}
                            </div>
                          </div>
                          {member.voice_ref_audio_path && (
                            <div className="space-y-1">
                              <audio
                                data-testid={`cast-voice-ref-player-${member.id}`}
                                controls
                                preload="metadata"
                                src={projectFileUrl(project.slug, member.voice_ref_audio_path, cacheBust)}
                                className="w-full h-8"
                              />
                              <p className="text-[10px] font-mono text-[#8C93A3] truncate">
                                {member.voice_ref_audio_path}
                              </p>
                            </div>
                          )}
                          <div>
                            <label
                              htmlFor={`cast-voice-ref-text-${member.id}`}
                              className="block text-[10px] text-[#8C93A3] mb-0.5"
                            >
                              Reference Clip Transcript (improves Qwen3-TTS Base voice cloning)
                            </label>
                            <input
                              id={`cast-voice-ref-text-${member.id}`}
                              data-testid={`cast-voice-ref-text-${member.id}`}
                              type="text"
                              placeholder="Exact words spoken in the 3-15s reference audio clip"
                              value={member.voice_ref_text ?? ""}
                              onChange={(e) =>
                                updateMemberField(member.id, { voice_ref_text: e.target.value })
                              }
                              className="w-full min-h-[30px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                            />
                          </div>
                          {voiceRefMsgByProfile[member.id] && (
                            <p
                              role="status"
                              aria-live="polite"
                              className="text-[10px] text-[#00CEC9]"
                            >
                              {voiceRefMsgByProfile[member.id]}
                            </p>
                          )}
                        </div>
                      </div>
                    </div>
                    <details
                      data-testid={`cast-persona-section-${member.id}`}
                      className="sm:col-span-2 rounded-lg bg-[#12141A] border border-white/[0.08] overflow-hidden"
                    >
                      <summary className="px-2.5 py-2 text-[11px] font-medium text-[#E6E8EC] cursor-pointer select-none flex items-center justify-between gap-2">
                        <span>Story Persona (Director Chat)</span>
                        <span className="text-[10px] font-normal text-[#8C93A3]">
                          {(
                            member.archetype ||
                            member.personality ||
                            member.speech_style ||
                            member.cadence ||
                            member.subtext_avoidance ||
                            (member.verbal_habits?.length ?? 0) > 0 ||
                            (member.never_says?.length ?? 0) > 0 ||
                            (member.sample_lines?.length ?? 0) > 0 ||
                            member.relationships
                          )
                            ? "Configured"
                            : "Optional"}
                        </span>
                      </summary>
                      <div className="px-2.5 pb-2.5 pt-1.5 border-t border-white/[0.06] space-y-2">
                        <p className="text-[10px] text-[#8C93A3]">
                          Used by Director Chat &amp; Writers&apos; Room when writing dialogue &amp; beats — never sent to image generators.
                        </p>
                        <div>
                          <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                            Archetype
                          </label>
                          <input
                            type="text"
                            data-testid={`cast-archetype-${member.id}`}
                            maxLength={200}
                            placeholder="e.g. Sharp-tongued watchmaker turned reluctant detective"
                            value={member.archetype ?? ""}
                            onChange={(e) =>
                              updateMemberField(member.id, { archetype: e.target.value })
                            }
                            className="w-full min-h-[32px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                          />
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <div>
                            <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                              Personality &amp; Goals
                            </label>
                            <textarea
                              rows={2}
                              maxLength={600}
                              data-testid={`cast-personality-${member.id}`}
                              placeholder="Motivations, flaws, secrets..."
                              value={member.personality ?? ""}
                              onChange={(e) =>
                                updateMemberField(member.id, { personality: e.target.value })
                              }
                              className="w-full p-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                            />
                          </div>
                          <div>
                            <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                              Dialogue / Speech Style
                            </label>
                            <textarea
                              rows={2}
                              maxLength={400}
                              data-testid={`cast-speech-style-${member.id}`}
                              placeholder="Cadence, verbal tics, formality..."
                              value={member.speech_style ?? ""}
                              onChange={(e) =>
                                updateMemberField(member.id, { speech_style: e.target.value })
                              }
                              className="w-full p-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                            />
                          </div>
                        </div>
                        <div>
                          <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                            Dynamics / Relationships
                          </label>
                          <textarea
                            rows={2}
                            maxLength={600}
                            data-testid={`cast-relationships-${member.id}`}
                            placeholder="How they clash with, trust, or protect other cast members..."
                            value={member.relationships ?? ""}
                            onChange={(e) =>
                              updateMemberField(member.id, { relationships: e.target.value })
                            }
                            className="w-full p-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                          />
                        </div>
                        <div className="pt-2 border-t border-white/[0.06] space-y-2">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#00CEC9]">
                            Voice Fingerprints (Anti-Slop Subtext)
                          </div>
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            <div>
                              <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                Cadence
                              </label>
                              <input
                                type="text"
                                data-testid={`cast-cadence-${member.id}`}
                                maxLength={400}
                                placeholder="e.g. clipped 4-word fragments, dry pauses"
                                value={member.cadence ?? ""}
                                onChange={(e) =>
                                  updateMemberField(member.id, { cadence: e.target.value })
                                }
                                className="w-full min-h-[36px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>
                            <div>
                              <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                Subtext Avoidance (Talks Around)
                              </label>
                              <input
                                type="text"
                                data-testid={`cast-subtext-avoidance-${member.id}`}
                                maxLength={400}
                                placeholder="e.g. never admits fear; deflects to tool specs"
                                value={member.subtext_avoidance ?? ""}
                                onChange={(e) =>
                                  updateMemberField(member.id, {
                                    subtext_avoidance: e.target.value,
                                  })
                                }
                                className="w-full min-h-[36px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>
                          </div>
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            <div>
                              <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                Verbal Habits (comma-separated)
                              </label>
                              <input
                                type="text"
                                data-testid={`cast-verbal-habits-${member.id}`}
                                placeholder="Look., Two minutes., Keep moving."
                                value={(member.verbal_habits ?? []).join(", ")}
                                onChange={(e) =>
                                  updateMemberField(member.id, {
                                    verbal_habits: e.target.value
                                      .split(",")
                                      .map((s) => s.trim())
                                      .filter(Boolean),
                                  })
                                }
                                className="w-full min-h-[36px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>
                            <div>
                              <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                Never Says (comma-separated)
                              </label>
                              <input
                                type="text"
                                data-testid={`cast-never-says-${member.id}`}
                                placeholder="You dare, Too late, Enjoy the dark"
                                value={(member.never_says ?? []).join(", ")}
                                onChange={(e) =>
                                  updateMemberField(member.id, {
                                    never_says: e.target.value
                                      .split(",")
                                      .map((s) => s.trim())
                                      .filter(Boolean),
                                  })
                                }
                                className="w-full min-h-[36px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>
                          </div>
                          <div>
                            <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                              Sample Lines (one per line)
                            </label>
                            <textarea
                              rows={2}
                              data-testid={`cast-sample-lines-${member.id}`}
                              placeholder={"Check the seal. Again.\nLeave the lantern."}
                              value={(member.sample_lines ?? []).join("\n")}
                              onChange={(e) =>
                                updateMemberField(member.id, {
                                  sample_lines: e.target.value
                                    .split(/\r?\n/)
                                    .map((s) => s.trim())
                                    .filter(Boolean),
                                })
                              }
                              className="w-full p-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                            />
                          </div>
                        </div>
                      </div>
                    </details>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Character LoRA
                      </label>
                      <select
                        data-testid={`cast-lora-select-${member.id}`}
                        aria-label={`Character LoRA for ${member.name}`}
                        value={member.lora_name ?? ""}
                        onChange={(e) =>
                          updateMemberField(member.id, { lora_name: e.target.value || null })
                        }
                        className="w-full h-9 py-1.5 leading-normal px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      >
                        <option value="">None</option>
                        {member.lora_name &&
                          !compatibleCastLoras.some((l) => l.file === member.lora_name) && (
                            <option value={member.lora_name}>{member.lora_name}</option>
                          )}
                        {compatibleCastLoras.map((l) => (
                          <option key={l.file} value={l.file}>
                            {l.name || l.file}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        LoRA Strength
                      </label>
                      <input
                        type="number"
                        data-testid={`cast-lora-strength-${member.id}`}
                        step="0.05"
                        min={0}
                        max={2}
                        disabled={!member.lora_name}
                        value={member.lora_strength ?? 0.75}
                        onChange={(e) => {
                          const parsed = Number(e.target.value);
                          if (!Number.isFinite(parsed)) return;
                          updateMemberField(member.id, {
                            lora_strength: Math.max(0, Math.min(2, parsed)),
                          });
                        }}
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC] disabled:opacity-45"
                      />
                    </div>
                    {sheets.length > 0 && (
                      <div>
                        <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                          Refine / Turnaround From Sheet
                        </label>
                        <select
                          data-testid={`cast-ref-sheet-${member.id}`}
                          value={refSheetByProfile[member.id] ?? ""}
                          onChange={(e) =>
                            setRefSheetByProfile((prev) => ({
                              ...prev,
                              [member.id]: e.target.value,
                            }))
                          }
                          className="w-full h-9 py-1.5 leading-normal px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                        >
                          <option value="">None (Fresh text-to-sheet)</option>
                          {sheets.map((sp, idx) => (
                            <option key={sp} value={sp}>
                              Sheet #{idx + 1}: {sp.split("/").pop()}
                            </option>
                          ))}
                        </select>
                      </div>
                    )}
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Seed Override (blank = auto-bump)
                      </label>
                      <div className="flex items-center gap-1.5">
                        <input
                          type="number"
                          data-testid={`cast-seed-input-${member.id}`}
                          placeholder="Auto"
                          value={seedByProfile[member.id] ?? ""}
                          onChange={(e) =>
                            setSeedByProfile((prev) => ({
                              ...prev,
                              [member.id]: e.target.value,
                            }))
                          }
                          className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                        />
                        <button
                          type="button"
                          title="Pick random seed"
                          onClick={() =>
                            setSeedByProfile((prev) => ({
                              ...prev,
                              [member.id]: String(Math.floor(100000 + Math.random() * 899999)),
                            }))
                          }
                          className="min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[10px] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer shrink-0"
                        >
                          Rand
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Wave 2 Wardrobe / Look States Editor */}
                  {(() => {
                    const memberStates = Object.values(member.wardrobe_states ?? {});
                    const liveStates = liveMember.wardrobe_states ?? {};
                    const isAddingState = addingStateFor === member.id;
                    return (
                      <div
                        data-testid={`cast-wardrobe-states-${member.id}`}
                        className="p-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2 flex-wrap">
                          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#E6E8EC]">
                            <Shirt className="w-3.5 h-3.5 text-[#00CEC9]" />
                            <span>Outfits / Looks ({memberStates.length})</span>
                          </div>
                          <button
                            type="button"
                            data-testid={`cast-add-state-btn-${member.id}`}
                            onClick={() => {
                              if (isAddingState) {
                                setAddingStateFor(null);
                              } else {
                                setAddingStateFor(member.id);
                                setNewStateForm({
                                  id: "",
                                  label: "",
                                  wardrobe: "",
                                  accessories: "",
                                  sheet_notes: "",
                                });
                              }
                            }}
                            className="min-h-[30px] px-2 rounded-md bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[10px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                          >
                            <Plus className="w-3 h-3 text-[#00CEC9]" />
                            <span>{isAddingState ? "Cancel" : "Add Outfit / Look"}</span>
                          </button>
                        </div>

                        <div className="px-2 py-1 rounded bg-[#0B0C0F] border border-white/[0.06] text-[10px] text-[#8C93A3]">
                          <span className="font-semibold text-[#CBD5E1]">Base Look:</span>{" "}
                          {member.default_wardrobe || "(default wardrobe not set)"}
                        </div>

                        {isAddingState && (
                          <div className="p-2 rounded-lg bg-[#0B0C0F] border border-[#00CEC9]/40 space-y-1.5">
                            <div className="grid grid-cols-2 gap-1.5">
                              <input
                                type="text"
                                data-testid={`cast-new-state-label-${member.id}`}
                                placeholder="Look Label (e.g. Raincoat)"
                                value={newStateForm.label}
                                onChange={(e) =>
                                  setNewStateForm((p) => ({ ...p, label: e.target.value }))
                                }
                                className="min-h-[32px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                              <input
                                type="text"
                                data-testid={`cast-new-state-id-${member.id}`}
                                placeholder="Look ID (optional)"
                                value={newStateForm.id}
                                onChange={(e) =>
                                  setNewStateForm((p) => ({ ...p, id: e.target.value }))
                                }
                                className="min-h-[32px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                              />
                            </div>
                            <input
                              type="text"
                              data-testid={`cast-new-state-wardrobe-${member.id}`}
                              placeholder="Outfit / wardrobe description"
                              value={newStateForm.wardrobe}
                              onChange={(e) =>
                                setNewStateForm((p) => ({ ...p, wardrobe: e.target.value }))
                              }
                              className="w-full min-h-[32px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                            />
                            <div className="grid grid-cols-2 gap-1.5">
                              <input
                                type="text"
                                placeholder="Accessories (optional)"
                                value={newStateForm.accessories}
                                onChange={(e) =>
                                  setNewStateForm((p) => ({ ...p, accessories: e.target.value }))
                                }
                                className="min-h-[32px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                              <input
                                type="text"
                                placeholder="Look sheet notes (optional)"
                                value={newStateForm.sheet_notes}
                                onChange={(e) =>
                                  setNewStateForm((p) => ({ ...p, sheet_notes: e.target.value }))
                                }
                                className="min-h-[32px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                              />
                            </div>
                            <div className="flex justify-end">
                              <button
                                type="button"
                                data-testid={`cast-save-new-state-${member.id}`}
                                onClick={() => {
                                  const cleanLabel = newStateForm.label.trim();
                                  if (!cleanLabel) {
                                    setError("Look label is required.");
                                    return;
                                  }
                                  const stateId =
                                    newStateForm.id.trim() ||
                                    cleanLabel
                                      .toLowerCase()
                                      .replace(/[^a-z0-9_-]+/g, "_")
                                      .replace(/^[_-]+|[_-]+$/g, "");
                                  if (!stateId) {
                                    setError("Valid Look ID is required.");
                                    return;
                                  }
                                  const created: CastWardrobeState = {
                                    id: stateId,
                                    label: cleanLabel,
                                    wardrobe: newStateForm.wardrobe.trim(),
                                    accessories: newStateForm.accessories.trim(),
                                    sheet_notes: newStateForm.sheet_notes.trim(),
                                    sheet_paths: [],
                                    latest_sheet_qa: null,
                                  };
                                  updateMemberField(member.id, {
                                    wardrobe_states: {
                                      ...(member.wardrobe_states ?? {}),
                                      [stateId]: created,
                                    },
                                  });
                                  setAddingStateFor(null);
                                }}
                                className="min-h-[32px] px-2.5 rounded bg-[#00CEC9] text-[#0B0C0F] text-xs font-semibold cursor-pointer"
                              >
                                Add Look
                              </button>
                            </div>
                          </div>
                        )}

                        {memberStates.map((st) => {
                          const liveSt = liveStates[st.id] ?? st;
                          const stSheets = liveSt.sheet_paths ?? st.sheet_paths ?? [];
                          const stKey = `${member.id}:${st.id}`;
                          const isStateBusy = busyStateKey === stKey || isBusy;
                          return (
                            <div
                              key={st.id}
                              data-testid={`cast-wardrobe-state-${member.id}-${st.id}`}
                              className="p-2 rounded-lg bg-[#0B0C0F] border border-white/[0.08] space-y-1.5"
                            >
                              <div className="flex items-center justify-between gap-1.5 flex-wrap">
                                <div className="flex items-center gap-1.5 min-w-0 flex-1">
                                  <span className="px-1.5 py-0.5 rounded bg-[#181B22] text-[10px] font-mono text-[#00CEC9] shrink-0">
                                    {st.id}
                                  </span>
                                  <input
                                    type="text"
                                    aria-label={`Look label for ${st.id}`}
                                    value={st.label}
                                    onChange={(e) =>
                                      updateMemberField(member.id, {
                                        wardrobe_states: {
                                          ...(member.wardrobe_states ?? {}),
                                          [st.id]: { ...st, label: e.target.value },
                                        },
                                      })
                                    }
                                    className="flex-1 min-w-[120px] min-h-[28px] px-1.5 rounded bg-[#181B22] border border-white/[0.08] text-xs font-medium text-[#E6E8EC]"
                                  />
                                </div>
                                <div className="flex items-center gap-1 shrink-0">
                                  <button
                                    type="button"
                                    data-testid={`cast-gen-state-sheet-${member.id}-${st.id}`}
                                    disabled={isStateBusy}
                                    onClick={async () => {
                                      setBusyStateKey(stKey);
                                      setError(null);
                                      try {
                                        if (dirty) {
                                          const merged = mergeLiveCastAssets(draftCast);
                                          await onSaveCast(merged);
                                          setDraftCast(merged);
                                          setDirty(false);
                                        }
                                        await onGenerateCastSheet(member.id, {
                                          ...buildSheetOptsForProfile(member.id),
                                          stateId: st.id,
                                        });
                                      } finally {
                                        setBusyStateKey(null);
                                      }
                                    }}
                                    className="min-h-[28px] px-2 rounded bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/45 text-[10px] font-semibold text-[#00CEC9] flex items-center gap-1 cursor-pointer disabled:opacity-45"
                                  >
                                    <Sparkles className="w-3 h-3" />
                                    <span>
                                      {busyStateKey === stKey
                                        ? "Generating..."
                                        : "Generate Look Sheet"}
                                    </span>
                                  </button>
                                  <button
                                    type="button"
                                    data-testid={`cast-delete-state-${member.id}-${st.id}`}
                                    aria-label={`Remove look ${st.label}`}
                                    onClick={() => {
                                      const nextStates = { ...(member.wardrobe_states ?? {}) };
                                      delete nextStates[st.id];
                                      updateMemberField(member.id, {
                                        wardrobe_states: nextStates,
                                      });
                                    }}
                                    className="min-h-[28px] min-w-[28px] flex items-center justify-center rounded bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                                  >
                                    <Trash2 className="w-3 h-3" />
                                  </button>
                                </div>
                              </div>

                              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                                <input
                                  type="text"
                                  aria-label={`Wardrobe for ${st.label}`}
                                  placeholder="Outfit / wardrobe"
                                  value={st.wardrobe}
                                  onChange={(e) =>
                                    updateMemberField(member.id, {
                                      wardrobe_states: {
                                        ...(member.wardrobe_states ?? {}),
                                        [st.id]: { ...st, wardrobe: e.target.value },
                                      },
                                    })
                                  }
                                  className="min-h-[30px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                                />
                                <input
                                  type="text"
                                  aria-label={`Accessories for ${st.label}`}
                                  placeholder="Accessories"
                                  value={st.accessories}
                                  onChange={(e) =>
                                    updateMemberField(member.id, {
                                      wardrobe_states: {
                                        ...(member.wardrobe_states ?? {}),
                                        [st.id]: { ...st, accessories: e.target.value },
                                      },
                                    })
                                  }
                                  className="min-h-[30px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                                />
                              </div>

                              {stSheets.length > 0 && (
                                <div className="flex items-center gap-2 flex-wrap pt-1">
                                  {stSheets.map((sp) => {
                                    const thumbUrl = projectFileUrl(
                                      project.slug,
                                      sp,
                                      cacheBust
                                    );
                                    return (
                                      <div
                                        key={sp}
                                        className="relative rounded overflow-hidden border border-white/[0.12] bg-[#12141A]"
                                      >
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setLightboxSheet({
                                              url: thumbUrl,
                                              name: `${member.name} · ${st.label}`,
                                              path: sp,
                                            })
                                          }
                                          className="block cursor-zoom-in"
                                        >
                                          <img
                                            src={thumbUrl}
                                            alt={`${member.name} ${st.label} look sheet`}
                                            className="w-12 h-12 object-cover block"
                                          />
                                        </button>
                                        <button
                                          type="button"
                                          aria-label={`Remove look sheet ${sp}`}
                                          onClick={() =>
                                            void onRemoveCastSheet(member.id, sp, st.id)
                                          }
                                          className="absolute top-0.5 right-0.5 w-4 h-4 rounded-full bg-black/75 text-white text-[10px] flex items-center justify-center hover:bg-[#E5484D] cursor-pointer"
                                        >
                                          ×
                                        </button>
                                      </div>
                                    );
                                  })}
                                  {liveSt.latest_sheet_qa && (
                                    <span
                                      className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${
                                        liveSt.latest_sheet_qa.passed
                                          ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-200"
                                          : "bg-[#E5484D]/15 border-[#E5484D]/45 text-[#F3999C]"
                                      }`}
                                    >
                                      {liveSt.latest_sheet_qa.passed ? "PASS" : "CHECK"} ·{" "}
                                      {liveSt.latest_sheet_qa.score}/100
                                    </span>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    );
                  })()}

                  {inspectOpenByProfile[member.id] && (
                    <div
                      data-testid={`cast-prompt-preview-${member.id}`}
                      className="p-2.5 rounded-lg bg-[#12141A] border border-white/[0.10] space-y-2 text-[11px]"
                    >
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="font-semibold text-[#E6E8EC]">
                          Compiled Sheet Prompt Preview
                        </span>
                        <div className="flex items-center gap-2">
                          <label className="flex items-center gap-1 text-[10px] text-[#8C93A3] cursor-pointer">
                            <input
                              type="checkbox"
                              data-testid={`cast-override-toggle-${member.id}`}
                              checked={Boolean(overrideEnabledByProfile[member.id])}
                              onChange={(e) =>
                                setOverrideEnabledByProfile((prev) => ({
                                  ...prev,
                                  [member.id]: e.target.checked,
                                }))
                              }
                            />
                            <span>Override Prompt</span>
                          </label>
                          <button
                            type="button"
                            onClick={() => void loadPromptPreview(member)}
                            disabled={previewBusyProfileId === member.id}
                            className="px-2 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] text-[#8C93A3] hover:text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                          >
                            <RefreshCw className="w-2.5 h-2.5" />
                            <span>{previewBusyProfileId === member.id ? "Refreshing..." : "Refresh"}</span>
                          </button>
                        </div>
                      </div>

                      {previewErrorByProfile[member.id] && (
                        <div className="text-[11px] text-[#E5484D]">
                          {previewErrorByProfile[member.id]}
                        </div>
                      )}

                      {previewByProfile[member.id] && (
                        <>
                          <div className="flex flex-wrap gap-1.5 text-[10px] font-mono text-[#8C93A3]">
                            <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                              {previewByProfile[member.id].engine_name} ·{" "}
                              {previewByProfile[member.id].model || "default"}
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                              {previewByProfile[member.id].width}×{previewByProfile[member.id].height}
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                              Seed {previewByProfile[member.id].seed}
                            </span>
                            {previewByProfile[member.id].sufficiency && (
                              <span
                                data-testid={`cast-sufficiency-badge-${member.id}`}
                                className={`px-1.5 py-0.5 rounded border ${sufficiencyBadgeStyle(
                                  previewByProfile[member.id].sufficiency
                                )}`}
                              >
                                {previewByProfile[member.id].model_family} ·{" "}
                                {previewByProfile[member.id].sufficiency}
                              </span>
                            )}
                            {previewByProfile[member.id].pose_controlnet_file && (
                              <span
                                data-testid={`cast-pose-cn-badge-${member.id}`}
                                className="px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/35 text-emerald-200"
                              >
                                Pose ControlNet: {previewByProfile[member.id].pose_controlnet_file}
                              </span>
                            )}
                          </div>

                          {previewByProfile[member.id].warnings.map((w) => (
                            <div
                              key={w}
                              className="px-2 py-1 rounded bg-amber-500/10 border border-amber-400/40 text-[10px] text-amber-200"
                            >
                              {w}
                            </div>
                          ))}

                          {overrideEnabledByProfile[member.id] ? (
                            <div className="space-y-1.5">
                              <div>
                                <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                  Custom Positive Prompt (sent verbatim)
                                </label>
                                <textarea
                                  rows={3}
                                  data-testid={`cast-custom-prompt-${member.id}`}
                                  value={
                                    customPromptByProfile[member.id] ??
                                    previewByProfile[member.id].positive_prompt
                                  }
                                  onChange={(e) =>
                                    setCustomPromptByProfile((prev) => ({
                                      ...prev,
                                      [member.id]: e.target.value,
                                    }))
                                  }
                                  className="w-full px-2 py-1 rounded bg-[#0B0C0F] border border-[#E5484D]/40 text-[11px] font-mono text-[#E6E8EC] resize-y"
                                />
                              </div>
                              <div>
                                <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                  Custom Negative Prompt
                                </label>
                                <textarea
                                  rows={2}
                                  data-testid={`cast-custom-negative-${member.id}`}
                                  value={
                                    customNegByProfile[member.id] ??
                                    previewByProfile[member.id].negative_prompt
                                  }
                                  onChange={(e) =>
                                    setCustomNegByProfile((prev) => ({
                                      ...prev,
                                      [member.id]: e.target.value,
                                    }))
                                  }
                                  className="w-full px-2 py-1 rounded bg-[#0B0C0F] border border-white/[0.10] text-[11px] font-mono text-[#E6E8EC] resize-y"
                                />
                              </div>
                            </div>
                          ) : (
                            <div className="space-y-1">
                              <div>
                                <span className="text-[10px] text-[#8C93A3]">Positive:</span>
                                <pre className="mt-0.5 p-1.5 rounded bg-[#0B0C0F] border border-white/[0.06] text-[10px] font-mono text-[#E6E8EC] whitespace-pre-wrap break-words">
                                  {previewByProfile[member.id].positive_prompt}
                                </pre>
                              </div>
                              <div>
                                <span className="text-[10px] text-[#8C93A3]">Negative:</span>
                                <pre className="mt-0.5 p-1.5 rounded bg-[#0B0C0F] border border-white/[0.06] text-[10px] font-mono text-[#8C93A3] whitespace-pre-wrap break-words">
                                  {previewByProfile[member.id].negative_prompt}
                                </pre>
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}

          {Object.keys(project.locations ?? {}).length > 0 && (
            <div
              data-testid="cast-locations-ambient-section"
              className="p-3 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2.5"
            >
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#E6E8EC]">
                <MapPin className="w-3.5 h-3.5 text-[#00CEC9]" />
                <span>Location Ambient Moods ({Object.keys(project.locations ?? {}).length})</span>
              </div>
              <div className="space-y-2">
                {Object.values(project.locations ?? {}).map((loc: LocationProfile) => {
                  const draftAmbient = ambientMoodByLoc[loc.id] ?? loc.ambient_mood ?? "";
                  const isLocSaving = savingLocId === loc.id;
                  return (
                    <div
                      key={loc.id}
                      data-testid={`cast-location-row-${loc.id}`}
                      className="p-2.5 rounded-lg bg-[#12141A] border border-white/[0.06] space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="min-w-0">
                          <span className="text-xs font-semibold text-[#E6E8EC]">{loc.name}</span>
                          <span className="ml-2 text-[10px] font-mono text-[#8C93A3]">{loc.id}</span>
                        </div>
                        {loc.lighting_mood && (
                          <span className="text-[10px] text-[#8C93A3] truncate">
                            Lighting: {loc.lighting_mood}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2">
                        <input
                          type="text"
                          data-testid={`cast-location-ambient-${loc.id}`}
                          placeholder="Ambient audio mood (e.g. rainy neon dock, quiet forest breeze)"
                          value={draftAmbient}
                          onChange={(e) =>
                            setAmbientMoodByLoc((prev) => ({
                              ...prev,
                              [loc.id]: e.target.value,
                            }))
                          }
                          className="flex-1 min-h-[34px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                        />
                        <button
                          type="button"
                          data-testid={`cast-location-ambient-save-${loc.id}`}
                          disabled={isLocSaving}
                          onClick={async () => {
                            setSavingLocId(loc.id);
                            setError(null);
                            try {
                              const updated = await upsertLocation(project.slug, {
                                id: loc.id,
                                name: loc.name,
                                visual_description: loc.visual_description,
                                lighting_mood: loc.lighting_mood,
                                ambient_mood: draftAmbient.trim(),
                                art_style: loc.art_style,
                                notes: loc.notes,
                              });
                              onProjectUpdated?.(updated);
                            } catch (err) {
                              setError(
                                err instanceof Error
                                  ? err.message
                                  : "Failed to save location ambient mood"
                              );
                            } finally {
                              setSavingLocId(null);
                            }
                          }}
                          className="min-h-[34px] px-2.5 rounded bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-[11px] font-semibold text-[#00CEC9] cursor-pointer disabled:opacity-45 shrink-0"
                        >
                          {isLocSaving ? "Saving..." : "Save Mood"}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>

      {lightboxSheet && (
        <div
          data-testid="cast-sheet-lightbox"
          onClick={() => setLightboxSheet(null)}
          className="fixed inset-0 z-[60] bg-black/85 backdrop-blur-xs flex flex-col items-center justify-center p-4 gap-3"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex items-center justify-between gap-4 w-full max-w-4xl text-xs text-[#E6E8EC]"
          >
            <div className="min-w-0">
              <span className="font-semibold">{lightboxSheet.name}</span>
              <span className="ml-2 font-mono text-[#8C93A3] truncate">
                {lightboxSheet.path}
              </span>
            </div>
            <button
              type="button"
              data-testid="cast-sheet-lightbox-close"
              onClick={() => setLightboxSheet(null)}
              className="min-h-[36px] px-3 rounded-lg bg-[#181B22] border border-white/[0.12] text-xs text-[#E6E8EC] hover:bg-[#1F232C] cursor-pointer shrink-0"
            >
              Close
            </button>
          </div>
          <img
            src={lightboxSheet.url}
            alt={`${lightboxSheet.name} full character sheet`}
            onClick={(e) => e.stopPropagation()}
            className="max-w-[90vw] max-h-[82vh] object-contain rounded-xl border border-white/[0.15] bg-[#0B0C0F] shadow-2xl"
          />
        </div>
      )}
      <datalist id="panelpress-tts-voice-ids">
        <option value="af_heart" />
        <option value="af_bella" />
        <option value="af_nova" />
        <option value="am_michael" />
        <option value="am_echo" />
        <option value="bm_george" />
        <option value="bf_emma" />
        <option value="warm" />
        <option value="narrator" />
        <option value="bright" />
      </datalist>
    </div>
  );
}

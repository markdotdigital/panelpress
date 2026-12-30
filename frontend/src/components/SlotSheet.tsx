import { Suspense, lazy, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Copy,
  Crosshair,
  Dices,
  Eye,
  FileText,
  Lock,
  LockOpen,
  MessageSquare,
  Play,
  Plus,
  RefreshCw,
  Save,
  ShieldCheck,
  Shirt,
  Sparkles,
  Swords,
  Trash2,
  Users,
  X,
  XCircle,
} from "lucide-react";
import type {
  Balloon,
  BalloonStyle,
  Caption,
  EngineEntry,
  EngineModelEntry,
  LoraSpec,
  NormPoint,
  PanelType,
  ProjectState,
  RenderProgressState,
  SfxItem,
  ShotScale,
  Slot,
} from "../types/api";
import { isQaPassed, isVlmAudited } from "../types/api";
import { fetchEngineModels, projectFileUrl } from "../api/client";
import {
  getMissingCastMembersForSlots,
  previewSlotReferencePaths,
  resolveSlotCastMembers,
} from "../utils/castRefs";
import { clamp } from "../utils/geometry";
import {
  filterCompatibleLoras,
  filterImageCheckpoints,
  qaBadgeClasses,
  shortModelLabel,
} from "../utils/slice3";
import { DirectorChatPane, type DirectorChatPaneProps } from "./DirectorChatPane";

const StyleShootoutModal = lazy(() =>
  import("./StyleShootoutModal").then((m) => ({ default: m.StyleShootoutModal }))
);

interface SlotSheetProps {
  slug: string;
  pageNumber: number;
  slot: Slot | null;
  slotRole: string;
  engines: EngineEntry[];
  defaultImageEngineId: string | null;
  installedModels?: EngineModelEntry[];
  installedLoras?: EngineModelEntry[];
  progress: RenderProgressState | undefined;
  cacheBust: number;
  isDesktop: boolean;
  initialAdvancedOpen?: boolean;
  qaBusy?: boolean;
  project?: ProjectState | null;
  directorChatProps?: Omit<
    DirectorChatPaneProps,
    "activePageNumber" | "activeSlotId" | "embeddedInSlot" | "activeSlotHasRender"
  >;
  activeTab?: "inspect" | "director";
  onChangeTab?: (tab: "inspect" | "director") => void;
  onPinCastSheet?: (profileId: string, imagePath: string) => Promise<void>;
  onRemoveCastSheet?: (profileId: string, imagePath: string) => Promise<void>;
  onGenerateCastSheet?: (profileId: string) => Promise<void>;
  onClose: () => void;
  onSaveSlot: (pageNumber: number, slotId: string, patch: Partial<Slot>) => Promise<void>;
  onToggleLock: (pageNumber: number, slotId: string) => Promise<void>;
  onRenderSlot: (
    pageNumber: number,
    slotId: string,
    opts: {
      engineId?: string | null;
      seed?: number | null;
      overrideLocked?: boolean;
      runQa?: boolean;
    }
  ) => Promise<void>;
  onRecenterCrop: (
    pageNumber: number,
    slotId: string,
    cropCenter: NormPoint,
    renderId?: string | null
  ) => Promise<void>;
  onSelectTake?: (
    pageNumber: number,
    slotId: string,
    renderId: string
  ) => Promise<void>;
  onRunSlotQa?: (
    pageNumber: number,
    slotId: string,
    opts: {
      autoReroll: boolean;
      overrideLocked?: boolean;
      engineId?: string | null;
    }
  ) => Promise<void>;
  onAutofixSlot?: (
    pageNumber: number,
    slotId: string,
    opts: {
      overrideLocked?: boolean;
      engineId?: string | null;
    }
  ) => Promise<void>;
  onProjectUpdated?: (project: ProjectState) => void;
}

const CHUNK_LABELS = [
  "Subject & Pose",
  "Outfit & Props",
  "Expression & Action",
  "Scene & Lighting",
] as const;

export function SlotSheet({
  slug,
  pageNumber,
  slot,
  slotRole,
  engines,
  defaultImageEngineId,
  installedModels = [],
  installedLoras = [],
  progress,
  cacheBust,
  isDesktop,
  qaBusy = false,
  project = null,
  directorChatProps,
  activeTab: controlledTab,
  onChangeTab,
  onPinCastSheet,
  onRemoveCastSheet,
  onGenerateCastSheet,
  onClose,
  onSaveSlot,
  onToggleLock,
  onRenderSlot,
  onRecenterCrop,
  onSelectTake,
  onRunSlotQa,
  onAutofixSlot,
  onProjectUpdated,
  initialAdvancedOpen = false,
}: SlotSheetProps) {
  const [shootoutOpen, setShootoutOpen] = useState(false);
  const [switchingTakeId, setSwitchingTakeId] = useState<string | null>(null);
  const [internalTab, setInternalTab] = useState<"inspect" | "director">(
    controlledTab ?? "inspect"
  );
  const activeTab = controlledTab ?? internalTab;
  const setActiveTab = (next: "inspect" | "director") => {
    setInternalTab(next);
    onChangeTab?.(next);
  };
  const [refBusyKey, setRefBusyKey] = useState<string | null>(null);
  const [snapExpanded, setSnapExpanded] = useState(false);
  const [previewMode, setPreviewMode] = useState<"full" | "crop">("full");
  const [recenterArmed, setRecenterArmed] = useState(false);
  const [aimingBalloonIdx, setAimingBalloonIdx] = useState<number | null>(null);
  const [receiptOpen, setReceiptOpen] = useState(false);
  const [copiedPromptKind, setCopiedPromptKind] = useState<null | "pos" | "neg">(null);
  const [advancedOpen, setAdvancedOpen] = useState(initialAdvancedOpen);
  const [lockConfirmAction, setLockConfirmAction] = useState<
    null | "render" | "blueprint" | "reroll" | "qa_reroll"
  >(null);
  const [saving, setSaving] = useState(false);
  const [runQaOnRender, setRunQaOnRender] = useState(false);
  const [inFlightQaByKey, setInFlightQaByKey] = useState<
    Record<string, "qa" | "reroll" | "autofix">
  >({});
  const [qaErrorByKey, setQaErrorByKey] = useState<Record<string, string>>({});
  const [pendingLoraFile, setPendingLoraFile] = useState<string>("");
  const [overrideInventory, setOverrideInventory] = useState<{
    engineId: string;
    models: EngineModelEntry[];
    loras: EngineModelEntry[];
  } | null>(null);

  // Local editable draft guarded by dirty tracking so SSE updates never overwrite active edits
  const [draft, setDraft] = useState<Slot | null>(() =>
    slot ? structuredClone(slot) : null
  );
  const [dirty, setDirty] = useState(false);
  const sheetKeyRef = useRef<string>(slot ? `${pageNumber}:${slot.slot_id}` : "");
  const dragStartYRef = useRef<number | null>(null);

  useEffect(() => {
    if (!slot) {
      setDraft(null);
      setDirty(false);
      sheetKeyRef.current = "";
      setLockConfirmAction(null);
      return;
    }
    const key = `${pageNumber}:${slot.slot_id}`;
    const slotChanged = sheetKeyRef.current !== key;
    if (slotChanged || !dirty) {
      setDraft(structuredClone(slot));
      setDirty(false);
      sheetKeyRef.current = key;
    }
    if (slotChanged) {
      setLockConfirmAction(null);
      setAimingBalloonIdx(null);
      setRecenterArmed(false);
      setReceiptOpen(false);
      setCopiedPromptKind(null);
    }
  }, [slot, pageNumber, dirty]);

  useEffect(() => {
    const targetEngId = draft?.engine_id ?? null;
    if (
      !targetEngId ||
      targetEngId === defaultImageEngineId ||
      targetEngId === "blueprint-local"
    ) {
      setOverrideInventory(null);
      return;
    }
    let cancelled = false;
    fetchEngineModels(targetEngId, { includeCatalog: false, includeVideo: false })
      .then((res) => {
        if (!cancelled) {
          setOverrideInventory({
            engineId: targetEngId,
            models: res.models ?? [],
            loras: res.loras ?? [],
          });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setOverrideInventory(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [draft?.engine_id, defaultImageEngineId]);

  if (!slot || !draft) return null;

  const activeSlotKey = `${pageNumber}:${slot.slot_id}`;
  const localQaBusy = inFlightQaByKey[activeSlotKey] ?? null;
  const qaError = qaErrorByKey[activeSlotKey] ?? null;

  const activeRender =
    slot.renders.find((r) => r.render_id === slot.active_render_id) ??
    slot.renders[slot.renders.length - 1] ??
    null;

  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const isLocked = slot.locked || slot.approval_state === "approved";

  const fullImageUrl = activeRender
    ? projectFileUrl(slug, activeRender.image_path, cacheBust)
    : "";
  const cropImageUrl = activeRender?.crop_512_path
    ? projectFileUrl(slug, activeRender.crop_512_path, cacheBust)
    : "";

  const livePreviewSrc = progress?.preview_b64_jpeg
    ? `data:image/jpeg;base64,${progress.preview_b64_jpeg}`
    : "";

  const updateDraft = (updater: (prev: Slot) => Slot) => {
    setDirty(true);
    setDraft((prev) => (prev ? updater(prev) : prev));
  };

  const effectiveEngineId = draft?.engine_id || defaultImageEngineId || "blueprint-local";
  const effectiveEngine = engines.find((e) => e.id === effectiveEngineId) ?? null;
  const effectiveModel =
    draft?.model ||
    effectiveEngine?.default_model ||
    effectiveEngine?.last_probe?.active_model ||
    (effectiveEngineId === "blueprint-local" ? "blueprint-grid-v1" : "auto");
  const activeModelsForSlot = filterImageCheckpoints(
    overrideInventory && overrideInventory.engineId === effectiveEngineId
      ? overrideInventory.models
      : installedModels
  );
  const activeLorasForSlot = filterCompatibleLoras(
    overrideInventory && overrideInventory.engineId === effectiveEngineId
      ? overrideInventory.loras
      : installedLoras,
    effectiveModel
  );

  const commitDraft = async (): Promise<boolean> => {
    if (!draft) return false;
    setSaving(true);
    try {
      await onSaveSlot(pageNumber, draft.slot_id, {
        panel_type: draft.panel_type,
        shot_scale: draft.shot_scale,
        chunks: draft.chunks,
        negative_prompt: draft.negative_prompt,
        character_profile_ids: draft.character_profile_ids,
        character_states: draft.character_states ?? {},
        reference_images: draft.reference_images,
        lora_name: draft.panel_type === "environment" ? null : draft.lora_name,
        lora_strength: draft.panel_type === "environment" ? 0.0 : draft.lora_strength,
        loras: draft.panel_type === "environment" ? [] : (draft.loras ?? []),
        balloons: draft.balloons,
        captions: draft.captions,
        sfx: draft.sfx,
        breakout_edges: draft.breakout_edges ?? [],
        breakout_strength: draft.breakout_strength ?? 0.0,
        seed: draft.seed,
        engine_id: draft.engine_id,
        model: draft.model,
        sampler: draft.sampler,
        steps: draft.steps,
        cfg_scale: draft.cfg_scale,
        clip_skip: draft.clip_skip,
        shift: draft.shift,
      });
      setDirty(false);
      return true;
    } catch {
      return false;
    } finally {
      setSaving(false);
    }
  };

  const executeRenderAction = async (
    kind: "render" | "blueprint" | "reroll",
    overrideLocked = false
  ) => {
    if (isLocked && !overrideLocked) {
      setLockConfirmAction(kind);
      return;
    }
    setLockConfirmAction(null);
    if (dirty) {
      const savedOk = await commitDraft();
      if (!savedOk) return;
    }
    const nextSeed =
      kind === "reroll"
        ? Math.floor(Math.random() * 2_000_000_000) + 1
        : draft.seed;
    const engineId =
      kind === "blueprint"
        ? "blueprint-local"
        : draft.engine_id || defaultImageEngineId || "blueprint-local";

    try {
      await onRenderSlot(pageNumber, draft.slot_id, {
        engineId,
        seed: nextSeed,
        overrideLocked,
        runQa: runQaOnRender,
      });
    } catch {
      // onRenderSlot surfaces API errors via toast
    }
  };

  const executeQaAction = async (autoReroll: boolean, overrideLocked = false) => {
    const reqKey = `${pageNumber}:${slot.slot_id}`;
    const targetPageNumber = pageNumber;
    const targetSlotId = slot.slot_id;
    const isBusyForReq = qaBusy || Boolean(inFlightQaByKey[reqKey]);
    if (!onRunSlotQa || !activeRender || isBusyForReq) return;
    if (autoReroll && isLocked && !overrideLocked) {
      setLockConfirmAction("qa_reroll");
      return;
    }
    setLockConfirmAction(null);
    setQaErrorByKey((prev) => {
      if (!(reqKey in prev)) return prev;
      const next = { ...prev };
      delete next[reqKey];
      return next;
    });
    const engineId = autoReroll
      ? (draft.engine_id ?? defaultImageEngineId ?? null)
      : (slot.engine_id ?? defaultImageEngineId ?? null);
    if (autoReroll && dirty) {
      const savedOk = await commitDraft();
      if (!savedOk) return;
    }
    setInFlightQaByKey((prev) => ({
      ...prev,
      [reqKey]: autoReroll ? "reroll" : "qa",
    }));
    try {
      await onRunSlotQa(targetPageNumber, targetSlotId, {
        autoReroll,
        overrideLocked,
        engineId,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Quality check failed";
      if (sheetKeyRef.current === reqKey) {
        setQaErrorByKey((prev) => ({ ...prev, [reqKey]: msg }));
      }
    } finally {
      setInFlightQaByKey((prev) => {
        if (!(reqKey in prev)) return prev;
        const next = { ...prev };
        delete next[reqKey];
        return next;
      });
    }
  };

  const executeAutofixAction = async () => {
    const reqKey = `${pageNumber}:${slot.slot_id}`;
    const isBusyForReq = qaBusy || Boolean(inFlightQaByKey[reqKey]);
    if (!onAutofixSlot || !activeRender || isBusyForReq) return;
    if (isLocked) {
      setQaErrorByKey((prev) => ({
        ...prev,
        [reqKey]: "Unlock this panel first before running Repair & Re-check.",
      }));
      return;
    }
    setQaErrorByKey((prev) => {
      if (!(reqKey in prev)) return prev;
      const next = { ...prev };
      delete next[reqKey];
      return next;
    });
    const engineId = draft.engine_id ?? defaultImageEngineId ?? null;
    if (dirty) {
      const savedOk = await commitDraft();
      if (!savedOk) return;
    }
    setInFlightQaByKey((prev) => ({ ...prev, [reqKey]: "autofix" }));
    try {
      await onAutofixSlot(pageNumber, slot.slot_id, { engineId, overrideLocked: false });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Auto-fix failed";
      if (sheetKeyRef.current === reqKey) {
        setQaErrorByKey((prev) => ({ ...prev, [reqKey]: msg }));
      }
    } finally {
      setInFlightQaByKey((prev) => {
        if (!(reqKey in prev)) return prev;
        const next = { ...prev };
        delete next[reqKey];
        return next;
      });
    }
  };

  const effectiveQaBusy = qaBusy || localQaBusy !== null;
  const qaReport = activeRender?.qa_report ?? null;
  const qaPassed = isQaPassed(qaReport);

  const handlePreviewTap = async (e: React.MouseEvent<HTMLDivElement>) => {
    if (aimingBalloonIdx !== null && previewMode === "full") {
      const rect = e.currentTarget.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const x = clamp((e.clientX - rect.left) / rect.width, 0.02, 0.98);
      const y = clamp((e.clientY - rect.top) / rect.height, 0.02, 0.98);
      const nextPt: NormPoint = [
        Math.round(x * 1000) / 1000,
        Math.round(y * 1000) / 1000,
      ];
      const targetIdx = aimingBalloonIdx;
      setAimingBalloonIdx(null);
      updateDraft((prev) => ({
        ...prev,
        balloons: prev.balloons.map((item, i) =>
          i === targetIdx ? { ...item, tail_target: nextPt } : item
        ),
      }));
      return;
    }
    if (!recenterArmed || !activeRender) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = clamp((e.clientX - rect.left) / rect.width, 0.05, 0.95);
    const y = clamp((e.clientY - rect.top) / rect.height, 0.05, 0.95);
    setRecenterArmed(false);
    await onRecenterCrop(
      pageNumber,
      slot.slot_id,
      [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000],
      activeRender.render_id
    );
  };

  const handleHandlePointerDown = (e: React.PointerEvent) => {
    dragStartYRef.current = e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleHandlePointerUp = (e: React.PointerEvent) => {
    if (dragStartYRef.current === null) return;
    const dy = e.clientY - dragStartYRef.current;
    dragStartYRef.current = null;
    if (dy < -40) {
      setSnapExpanded(true);
    } else if (dy > 55) {
      if (snapExpanded) {
        setSnapExpanded(false);
      } else {
        onClose();
      }
    }
  };

  const content = (
    <div className="flex flex-col h-full min-h-0 bg-[#12141A] text-[#E6E8EC]">
      {/* Drag Handle on Mobile */}
      {!isDesktop && (
        <div
          onPointerDown={handleHandlePointerDown}
          onPointerUp={handleHandlePointerUp}
          className="pt-2 pb-1 flex flex-col items-center cursor-ns-resize touch-none shrink-0"
        >
          <span className="w-10 h-1 rounded-full bg-white/25" />
        </div>
      )}

      {/* Sheet Header */}
      <div className="px-3 py-2 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="px-2 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[11px] font-mono font-semibold text-[#E6E8EC]">
              P{pageNumber} · {slot.slot_id.toUpperCase()}
            </span>
            <span className="text-[11px] text-[#8C93A3] truncate">{slotRole}</span>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          {/* Hanko Lock Stamp Toggle */}
          <button
            type="button"
            data-testid="slot-lock-btn"
            onClick={() => void onToggleLock(pageNumber, slot.slot_id)}
            aria-pressed={isLocked}
            className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg border text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition-colors ${
              isLocked
                ? "bg-[#E5484D]/20 border-[#E5484D] text-[#E5484D]"
                : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
            }`}
          >
            {isLocked ? <Lock className="w-3.5 h-3.5" /> : <LockOpen className="w-3.5 h-3.5" />}
            <span>{isLocked ? "Locked" : "Draft"}</span>
          </button>

          {!isDesktop && (
            <button
              type="button"
              data-testid="slot-sheet-snap-btn"
              onClick={() => setSnapExpanded((v) => !v)}
              aria-label={snapExpanded ? "Collapse sheet to 50%" : "Expand sheet to 92%"}
              className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
            >
              {snapExpanded ? (
                <ChevronDown className="w-4 h-4" />
              ) : (
                <ChevronUp className="w-4 h-4" />
              )}
            </button>
          )}

          <button
            type="button"
            data-testid="slot-sheet-close-btn"
            onClick={onClose}
            aria-label="Close panel inspector"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Inspect / Director Tab Strip */}
      {directorChatProps && (
        <div className="px-3 py-1.5 border-b border-white/[0.08] flex items-center gap-1.5 shrink-0 bg-[#101218]">
          <button
            type="button"
            data-testid="slot-tab-inspect"
            onClick={() => setActiveTab("inspect")}
            className={`flex-1 min-h-[36px] px-2.5 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
              activeTab === "inspect"
                ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]/70"
                : "text-[#8C93A3] hover:text-[#E6E8EC] border border-transparent"
            }`}
          >
            <span>Inspect</span>
          </button>
          <button
            type="button"
            data-testid="slot-tab-director"
            onClick={() => {
              setActiveTab("director");
              if (!isDesktop) setSnapExpanded(true);
            }}
            className={`flex-1 min-h-[36px] px-2.5 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
              activeTab === "director"
                ? "bg-[#181B22] text-[#E6E8EC] border border-[#E5484D]/70"
                : "text-[#8C93A3] hover:text-[#E6E8EC] border border-transparent"
            }`}
          >
            <MessageSquare className="w-3.5 h-3.5 text-[#E5484D]" />
            <span>Assistant</span>
            {directorChatProps.showrunnerStream?.active && (
              <span className="w-2 h-2 rounded-full bg-[#E5484D] animate-pulse" />
            )}
          </button>
        </div>
      )}

      {directorChatProps && activeTab === "director" ? (
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          <div
            data-testid="slot-director-preview-strip"
            className="px-3 py-1.5 border-b border-white/[0.08] bg-[#0B0C0F] flex items-center gap-2 shrink-0"
          >
            {livePreviewSrc || fullImageUrl ? (
              <img
                src={livePreviewSrc || fullImageUrl}
                alt={`Preview ${slot.panel_id}`}
                className="w-9 h-10 rounded-md object-cover border border-white/[0.1] shrink-0"
              />
            ) : (
              <div className="w-9 h-10 rounded-md bg-[#181B22] border border-white/[0.08] flex items-center justify-center text-[9px] font-mono text-[#8C93A3] shrink-0">
                EMPTY
              </div>
            )}
            <div className="min-w-0 flex-1 space-y-0.5">
              <div className="flex items-center gap-1.5 flex-wrap">
                <span className="text-[11px] font-mono font-semibold text-[#E6E8EC]">
                  P{pageNumber} · {slot.slot_id.toUpperCase()}
                </span>
                {activeRender && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px] font-mono inline-flex items-center gap-1">
                    <Eye className="w-2.5 h-2.5" />
                    Vision
                  </span>
                )}
                {qaReport && (
                  <span
                    className={`px-1.5 py-0.5 rounded border text-[10px] font-mono ${qaBadgeClasses(
                      qaPassed
                    )}`}
                  >
                    QA {qaReport.score}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-[#8C93A3] truncate">
                {slot.chunks[0] || "Empty prompt"}
              </p>
            </div>
          </div>
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <DirectorChatPane
              {...directorChatProps}
              activePageNumber={pageNumber}
              activeSlotId={slot.slot_id}
              embeddedInSlot={true}
              activeSlotHasRender={Boolean(activeRender)}
            />
          </div>
        </div>
      ) : (
      /* Scrollable Inspector Body */
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-3 pb-[max(16px,env(safe-area-inset-bottom))]">
        {/* Preview & 512x512 Audit Crop Toggle */}
        <div className="rounded-xl bg-[#0B0C0F] border border-white/[0.08] overflow-hidden">
          <div className="p-2 border-b border-white/[0.06] flex items-center justify-between gap-1.5">
            <div className="flex items-center bg-[#12141A] p-0.5 rounded-lg border border-white/[0.08]">
              <button
                type="button"
                data-testid="preview-mode-full"
                onClick={() => setPreviewMode("full")}
                className={`min-h-[40px] min-w-[40px] px-3 rounded-md text-[11px] font-medium cursor-pointer ${
                  previewMode === "full"
                    ? "bg-[#181B22] text-[#E6E8EC]"
                    : "text-[#8C93A3] hover:text-[#E6E8EC]"
                }`}
              >
                Full
              </button>
              <button
                type="button"
                data-testid="preview-mode-crop"
                onClick={() => {
                  setRecenterArmed(false);
                  setAimingBalloonIdx(null);
                  setPreviewMode("crop");
                }}
                className={`min-h-[40px] min-w-[40px] px-2.5 rounded-md text-[11px] font-medium cursor-pointer ${
                  previewMode === "crop"
                    ? "bg-[#181B22] text-[#E6E8EC]"
                    : "text-[#8C93A3] hover:text-[#E6E8EC]"
                }`}
              >
                512×512 Crop (100%)
              </button>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              {directorChatProps && (
                <button
                  type="button"
                  data-testid="slot-open-director-btn"
                  onClick={() => {
                    setActiveTab("director");
                    if (!isDesktop) setSnapExpanded(true);
                  }}
                  className="min-h-[40px] px-2.5 rounded-lg bg-[#E5484D]/15 hover:bg-[#E5484D]/25 border border-[#E5484D]/50 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                >
                  <MessageSquare className="w-3.5 h-3.5 text-[#E5484D]" />
                  <span>Edit w/ Assistant</span>
                </button>
              )}
              {activeRender && previewMode === "full" && (
                <button
                  type="button"
                  data-testid="recenter-crop-btn"
                  onClick={() => {
                    setAimingBalloonIdx(null);
                    setRecenterArmed((v) => !v);
                  }}
                  className={`min-h-[40px] min-w-[40px] px-2.5 rounded-lg border text-[11px] font-medium flex items-center gap-1 cursor-pointer ${
                    recenterArmed
                      ? "bg-[#E5484D] border-[#E5484D] text-white"
                      : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                  }`}
                >
                  <Crosshair className="w-3.5 h-3.5" />
                  <span>{recenterArmed ? "Tap Image" : "Recenter"}</span>
                </button>
              )}
            </div>
          </div>

          {aimingBalloonIdx !== null && previewMode === "full" && (
            <div
              data-testid="slot-aim-tail-banner"
              className="px-3 py-1.5 border-b border-[#00CEC9]/40 bg-[#00CEC9]/15 flex items-center justify-between gap-2 text-[11px] text-[#E6E8EC]"
            >
              <span>
                Tap the preview image to point Balloon #{aimingBalloonIdx + 1}&apos;s tail.
              </span>
              <button
                type="button"
                onClick={() => setAimingBalloonIdx(null)}
                className="px-2 py-0.5 rounded bg-[#181B22] border border-white/[0.12] text-[10px] text-[#E6E8EC] cursor-pointer"
              >
                Cancel
              </button>
            </div>
          )}

          {/* Preview Stage */}
          <div
            data-testid="slot-preview-stage"
            onClick={handlePreviewTap}
            className={`relative w-full min-h-[160px] max-h-[280px] flex items-center justify-center bg-[#0B0C0F] ${
              recenterArmed || (aimingBalloonIdx !== null && previewMode === "full")
                ? "cursor-crosshair"
                : ""
            }`}
          >
            {livePreviewSrc ? (
              <img
                src={livePreviewSrc}
                alt="Live render preview"
                className="max-h-[260px] w-auto object-contain"
              />
            ) : previewMode === "crop" ? (
              cropImageUrl ? (
                <div className="w-full overflow-auto max-h-[280px] p-2">
                  <img
                    src={cropImageUrl}
                    alt="512x512 native audit crop"
                    data-testid="audit-crop-img"
                    width={512}
                    height={512}
                    className="crisp-pixels block mx-auto max-w-none w-[512px] h-[512px] shrink-0 ring-1 ring-white/10"
                  />
                </div>
              ) : (
                <div className="py-10 text-xs text-[#8C93A3]">
                  No 512×512 audit crop generated yet.
                </div>
              )
            ) : fullImageUrl ? (
              <div className="relative inline-block">
                <img
                  src={fullImageUrl}
                  alt={`Panel ${slot.slot_id}`}
                  className="max-h-[260px] w-auto object-contain"
                />
                {/* Crop center reticle */}
                <span
                  style={{
                    left: `${slot.crop_center[0] * 100}%`,
                    top: `${slot.crop_center[1] * 100}%`,
                  }}
                  className="absolute -translate-x-1/2 -translate-y-1/2 w-4 h-4 rounded-full border-2 border-[#E5484D] pointer-events-none shadow"
                />
                {/* Balloon tail targets */}
                {draft.balloons.map((b, idx) =>
                  b.tail_target ? (
                    <span
                      key={`tail-dot-${b.id}`}
                      title={`Balloon #${idx + 1} tail`}
                      style={{
                        left: `${b.tail_target[0] * 100}%`,
                        top: `${b.tail_target[1] * 100}%`,
                      }}
                      className={`absolute -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 pointer-events-none shadow ${
                        aimingBalloonIdx === idx
                          ? "bg-[#00CEC9] border-white scale-125"
                          : "bg-[#00CEC9]/80 border-[#0B0C0F]"
                      }`}
                    />
                  ) : null
                )}
              </div>
            ) : (
              <div className="py-10 text-xs text-[#8C93A3]">
                Empty panel — use Render or Blueprint below.
              </div>
            )}
          </div>

          {/* SSE Render Progress Bar */}
          {progress && (
            <div
              data-testid="slot-sheet-progress"
              className="px-3 py-2 border-t border-white/[0.06] bg-[#181B22] space-y-1.5"
            >
              <div className="flex items-center justify-between text-[11px] gap-2">
                <span className="text-[#E6E8EC] font-medium truncate">
                  {progress.total_steps > 0 && progress.step > 0
                    ? `Sampling step ${progress.step}/${progress.total_steps}`
                    : progress.status === "queued"
                    ? "Queued for render…"
                    : progress.stage && progress.stage !== "rendering"
                    ? progress.stage
                    : "Loading model / encoding…"}
                </span>
                <span className="font-mono text-[#8C93A3] shrink-0">
                  {progress.total_steps > 0 && progress.step > 0
                    ? `${Math.round((progress.step / progress.total_steps) * 100)}%`
                    : "…"}
                </span>
              </div>
              {progress.model && (
                <div className="text-[10px] font-mono text-[#8C93A3] truncate">
                  {[progress.engine_name || progress.engine_id, progress.model]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              )}
              <div className="h-1.5 w-full rounded-full bg-[#0B0C0F] overflow-hidden">
                <div
                  className={`h-full transition-all ${
                    progress.total_steps > 0 && progress.step > 0
                      ? "bg-gradient-to-r from-[#E5484D] to-emerald-400"
                      : "w-1/3 bg-[#E5484D] animate-pulse"
                  }`}
                  style={
                    progress.total_steps > 0 && progress.step > 0
                      ? {
                          width: `${Math.min(
                            100,
                            Math.round((progress.step / progress.total_steps) * 100)
                          )}%`,
                        }
                      : undefined
                  }
                />
              </div>
            </div>
          )}
          {/* Render Take History Strip */}
          {slot.renders.length > 0 && (
            <div
              data-testid="slot-takes-strip"
              className="px-2.5 py-2 border-t border-white/[0.06] bg-[#12141A]/90 space-y-1.5"
            >
              <div className="flex items-center justify-between text-[10px] text-[#8C93A3]">
                <span className="font-semibold text-[#E6E8EC]">
                  Takes ({slot.renders.length})
                </span>
                {slot.renders.length > 1 && (
                  <span>Click any take to switch</span>
                )}
              </div>
              <div className="flex items-stretch gap-2 overflow-x-auto pb-1">
                {[...slot.renders].reverse().map((r) => {
                  const isActiveTake = r.render_id === activeRender?.render_id;
                  const takeQa = r.qa_report;
                  const takePass = takeQa ? isQaPassed(takeQa) : false;
                  const takeVlm = isVlmAudited(takeQa);
                  const isBlueprint =
                    r.model === "blueprint-grid-v1" && !takeVlm;
                  const takeLabel = !takeQa
                    ? "UNAUDITED"
                    : isBlueprint
                    ? "BP"
                    : takeVlm
                    ? takePass
                      ? "PASS"
                      : "FAIL"
                    : takePass
                    ? "CV OK"
                    : "CV FAIL";
                  const takeBusy = switchingTakeId === r.render_id;
                  return (
                    <button
                      key={r.render_id}
                      type="button"
                      data-testid={`slot-take-${r.render_id}`}
                      disabled={
                        isActiveTake ||
                        !onSelectTake ||
                        isLocked ||
                        switchingTakeId !== null
                      }
                      onClick={async () => {
                        if (!onSelectTake || isActiveTake || isLocked) return;
                        setSwitchingTakeId(r.render_id);
                        try {
                          await onSelectTake(pageNumber, slot.slot_id, r.render_id);
                        } finally {
                          setSwitchingTakeId(null);
                        }
                      }}
                      className={`w-[104px] shrink-0 rounded-lg border p-1 text-left transition-colors ${
                        isActiveTake
                          ? "bg-[#181B22] border-[#E5484D] ring-1 ring-[#E5484D]/40"
                          : "bg-[#0B0C0F] border-white/[0.08] hover:border-white/[0.25] cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed"
                      }`}
                    >
                      <div className="relative h-14 w-full rounded overflow-hidden bg-[#0B0C0F] mb-1">
                        <img
                          src={projectFileUrl(slug, r.image_path, cacheBust)}
                          alt={`Take ${r.seed}`}
                          className="h-full w-full object-cover"
                        />
                        <span
                          className={`absolute top-1 left-1 px-1 py-0.5 rounded text-[9px] font-bold border ${
                            isActiveTake
                              ? "bg-[#E5484D] border-[#E5484D] text-white"
                              : "bg-black/75 border-white/15 text-[#E6E8EC]"
                          }`}
                        >
                          {takeBusy ? "..." : isActiveTake ? "ACTIVE" : "Use"}
                        </span>
                        <span
                          className={`absolute bottom-1 right-1 px-1 py-0.5 rounded text-[9px] font-bold border ${
                            !takeQa
                              ? "bg-[#181B22]/90 border-white/15 text-[#8C93A3]"
                              : isBlueprint
                              ? "bg-amber-950/90 border-amber-400/50 text-amber-200"
                              : qaBadgeClasses(takePass)
                          }`}
                        >
                          {takeLabel}
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-[#E6E8EC] truncate">
                        {shortModelLabel(r.model)}
                      </div>
                      <div className="text-[9px] font-mono text-[#8C93A3] truncate">
                        seed {r.seed}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Lock Guard Prompt */}
        {lockConfirmAction && (
          <div className="p-2.5 rounded-xl bg-[#E5484D]/15 border border-[#E5484D]/60 space-y-2">
            <p className="text-xs text-[#E6E8EC]">
              Panel is Locked/Approved. Override lock to run{" "}
              {lockConfirmAction === "qa_reroll" ? "Check & Redo if Flawed" : lockConfirmAction}?
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (lockConfirmAction === "qa_reroll") {
                    void executeQaAction(true, true);
                  } else {
                    void executeRenderAction(lockConfirmAction, true);
                  }
                }}
                className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] text-white text-xs font-semibold cursor-pointer"
              >
                Confirm Override
              </button>
              <button
                type="button"
                onClick={() => setLockConfirmAction(null)}
                className="min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] cursor-pointer"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Always-Visible Model, LoRA Count & Last Render Info */}
        {(() => {
          const castInheritedCount =
            draft.panel_type === "environment" || !project
              ? 0
              : draft.character_profile_ids.filter((cid) => Boolean(project.cast[cid]?.lora_name))
                  .length;
          const totalLoraCount =
            draft.panel_type === "environment"
              ? 0
              : (draft.loras?.length ?? 0) + (draft.lora_name ? 1 : 0) + castInheritedCount;
          return (
            <div
              data-testid="slot-effective-model-badge"
              className="px-2.5 py-1.5 rounded-lg bg-[#0B0C0F] border border-white/[0.08] flex items-center justify-between gap-2 text-[11px] flex-wrap"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <span className="text-[#8C93A3]">Next:</span>
                <span className="font-mono text-[#E6E8EC] truncate">
                  {shortModelLabel(effectiveModel)}
                </span>
                {totalLoraCount > 0 && (
                  <span className="px-1.5 py-0.5 rounded bg-[#E5484D]/15 text-[#E5484D] text-[10px] font-mono">
                    +{totalLoraCount} LoRA
                  </span>
                )}
              </div>
              {activeRender && (
                <span className="font-mono text-[10px] text-[#8C93A3] truncate">
                  Last: {shortModelLabel(activeRender.model || activeRender.engine_id)} · seed{" "}
                  {activeRender.seed}
                </span>
              )}
            </div>
          );
        })()}

        {/* Render / Blueprint / Reroll / Save Row */}
        <div className="grid grid-cols-4 gap-1.5">
          <button
            type="button"
            data-testid="slot-render-btn"
            onClick={() => void executeRenderAction("render")}
            className="min-h-[42px] px-2 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center justify-center gap-1 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            <span>Render</span>
          </button>
          <button
            type="button"
            data-testid="slot-blueprint-btn"
            onClick={() => void executeRenderAction("blueprint")}
            className="min-h-[42px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer"
          >
            <Sparkles className="w-3.5 h-3.5 text-[#8C93A3]" />
            <span>Blueprint</span>
          </button>
          <button
            type="button"
            data-testid="slot-reroll-btn"
            onClick={() => void executeRenderAction("reroll")}
            className="min-h-[42px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5 text-[#8C93A3]" />
            <span>Reroll</span>
          </button>
          <button
            type="button"
            data-testid="slot-save-btn"
            disabled={saving || !dirty}
            onClick={() => void commitDraft()}
            className={`min-h-[42px] px-2 rounded-lg border text-xs font-semibold flex items-center justify-center gap-1 cursor-pointer disabled:opacity-45 ${
              dirty
                ? "bg-[#181B22] border-[#E5484D] text-[#E6E8EC]"
                : "bg-[#181B22] border-white/[0.08] text-[#8C93A3]"
            }`}
          >
            <Save className="w-3.5 h-3.5" />
            <span>{saving ? "..." : "Save"}</span>
          </button>
        </div>

        {/* Interactive A/B Style & Model Shootout Lab */}
        <button
          type="button"
          data-testid="slot-open-shootout-btn"
          onClick={() => setShootoutOpen(true)}
          className="w-full min-h-[34px] px-3 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/35 text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Swords className="w-3.5 h-3.5 text-[#00CEC9]" aria-hidden="true" />
          <span>A/B Style &amp; Model Shootout Lab</span>
        </button>

        {shootoutOpen && (
          <Suspense fallback={null}>
            <StyleShootoutModal
              open={shootoutOpen}
              onClose={() => setShootoutOpen(false)}
              slug={slug}
              pageNumber={pageNumber}
              slot={draft}
              currentStylePreset={project?.style_preset ?? null}
              installedModels={activeModelsForSlot}
              defaultEngineId={draft.engine_id || defaultImageEngineId}
              onPromoted={(updatedProj) => {
                onProjectUpdated?.(updatedProj);
              }}
            />
          </Suspense>
        )}

        {/* Collapsible Last Render Receipt (Wave 1) */}
        {activeRender && (
          <div
            data-testid="slot-render-receipt"
            className="rounded-xl bg-[#0B0C0F] border border-white/[0.08] overflow-hidden"
          >
            <button
              type="button"
              data-testid="slot-render-receipt-toggle"
              aria-expanded={receiptOpen}
              onClick={() => setReceiptOpen((v) => !v)}
              className="w-full min-h-[40px] px-3 py-2 flex items-center justify-between gap-2 text-xs font-semibold text-[#E6E8EC] hover:bg-[#12141A] cursor-pointer"
            >
              <span className="flex items-center gap-1.5 min-w-0">
                <FileText className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
                <span>Last Render Receipt</span>
                <span className="text-[10px] font-mono font-normal text-[#8C93A3]">
                  ({(activeRender.resolved_cast_ids ?? []).length} cast ·{" "}
                  {(activeRender.reference_images_used ?? []).length} ref)
                </span>
              </span>
              {receiptOpen ? (
                <ChevronDown className="w-4 h-4 text-[#8C93A3] shrink-0" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[#8C93A3] shrink-0" />
              )}
            </button>
            {receiptOpen && (
              <div
                data-testid="slot-render-receipt-body"
                className="p-2.5 pt-2 border-t border-white/[0.06] space-y-2 text-[11px]"
              >
                <div className="flex flex-wrap gap-1.5 font-mono text-[10px] text-[#8C93A3]">
                  <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                    {activeRender.engine_id} · {shortModelLabel(activeRender.model)}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                    Seed {activeRender.seed}
                  </span>
                  <span className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.06]">
                    {activeRender.width}×{activeRender.height}
                  </span>
                </div>

                <div className="space-y-1">
                  <div className="text-[10px] font-semibold text-[#8C93A3]">
                    Characters Used
                  </div>
                  {(activeRender.resolved_cast_ids ?? []).length > 0 ? (
                    <div className="flex flex-wrap gap-1">
                      {(activeRender.resolved_cast_ids ?? []).map((cid) => {
                        const memberName = project?.cast[cid]?.name;
                        const overrideMode = activeRender.cast_wardrobe_override_mode?.[cid];
                        return (
                          <span
                            key={cid}
                            className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#E6E8EC]"
                          >
                            {memberName ? `${memberName} (${cid})` : cid}
                            {overrideMode ? ` · ${overrideMode}` : ""}
                          </span>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="text-[10px] text-[#8C93A3]">None</div>
                  )}
                </div>

                {activeRender.cast_wardrobe_override_mode &&
                  Object.keys(activeRender.cast_wardrobe_override_mode).length > 0 && (
                    <div className="text-[10px] font-mono text-[#8C93A3]">
                      Outfit mode:{" "}
                      {Object.entries(activeRender.cast_wardrobe_override_mode)
                        .map(([cid, mode]) => `${cid}=${mode}`)
                        .join(", ")}
                    </div>
                  )}

                <div className="space-y-1">
                  <div className="text-[10px] font-semibold text-[#8C93A3]">
                    Reference Images Sent ({(activeRender.reference_images_used ?? []).length})
                  </div>
                  {(activeRender.reference_images_used ?? []).length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {(activeRender.reference_images_used ?? []).map((refPath, i) => {
                        const refLabel = activeRender.used_reference_labels?.[i];
                        return (
                          <div
                            key={`${refPath}-${i}`}
                            className="flex items-center gap-1.5 p-1 rounded-lg bg-[#12141A] border border-white/[0.08] max-w-full"
                          >
                            <img
                              src={projectFileUrl(slug, refPath, cacheBust)}
                              alt={refLabel || refPath}
                              className="w-7 h-7 rounded object-cover shrink-0"
                            />
                            <div className="min-w-0">
                              {refLabel && (
                                <div className="text-[10px] font-medium text-[#E6E8EC] truncate max-w-[180px]">
                                  {refLabel}
                                </div>
                              )}
                              <div className="text-[9px] font-mono text-[#8C93A3] truncate max-w-[180px]">
                                {refPath}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="text-[10px] text-[#8C93A3]">No reference images sent</div>
                  )}
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold text-[#8C93A3]">
                      Compiled Prompt
                    </span>
                    {activeRender.compiled_prompt && (
                      <button
                        type="button"
                        data-testid="slot-receipt-copy-prompt"
                        onClick={() => {
                          void navigator.clipboard?.writeText(activeRender.compiled_prompt ?? "");
                          setCopiedPromptKind("pos");
                          window.setTimeout(() => setCopiedPromptKind(null), 1500);
                        }}
                        className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                      >
                        {copiedPromptKind === "pos" ? (
                          <Check className="w-2.5 h-2.5 text-emerald-300" />
                        ) : (
                          <Copy className="w-2.5 h-2.5 text-[#8C93A3]" />
                        )}
                        <span>{copiedPromptKind === "pos" ? "Copied" : "Copy"}</span>
                      </button>
                    )}
                  </div>
                  <pre className="p-2 rounded bg-[#12141A] border border-white/[0.06] text-[10px] font-mono text-[#E6E8EC] whitespace-pre-wrap break-words">
                    {activeRender.compiled_prompt || "(not recorded)"}
                  </pre>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold text-[#8C93A3]">
                      Compiled Negative Prompt
                    </span>
                    {activeRender.compiled_negative_prompt && (
                      <button
                        type="button"
                        data-testid="slot-receipt-copy-negative"
                        onClick={() => {
                          void navigator.clipboard?.writeText(
                            activeRender.compiled_negative_prompt ?? ""
                          );
                          setCopiedPromptKind("neg");
                          window.setTimeout(() => setCopiedPromptKind(null), 1500);
                        }}
                        className="px-1.5 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                      >
                        {copiedPromptKind === "neg" ? (
                          <Check className="w-2.5 h-2.5 text-emerald-300" />
                        ) : (
                          <Copy className="w-2.5 h-2.5 text-[#8C93A3]" />
                        )}
                        <span>{copiedPromptKind === "neg" ? "Copied" : "Copy"}</span>
                      </button>
                    )}
                  </div>
                  <pre className="p-2 rounded bg-[#12141A] border border-white/[0.06] text-[10px] font-mono text-[#8C93A3] whitespace-pre-wrap break-words">
                    {activeRender.compiled_negative_prompt || "(none)"}
                  </pre>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Panel Quality Check & Auto-Redraw Controls */}
        <div className="p-2.5 rounded-xl bg-[#0B0C0F] border border-white/[0.08] space-y-2 min-w-0">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#E6E8EC]">
              <ShieldCheck className="w-4 h-4 text-[#E5484D] shrink-0" />
              <span>Panel Quality Check</span>
            </div>
            <label className="min-h-[40px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] flex items-center gap-2 text-[11px] text-[#E6E8EC] cursor-pointer">
              <input
                type="checkbox"
                data-testid="slot-run-qa-toggle"
                checked={runQaOnRender}
                onChange={(e) => setRunQaOnRender(e.target.checked)}
                className="w-4 h-4 accent-[#E5484D] cursor-pointer shrink-0"
              />
              <span>Auto-check after render</span>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              data-testid="slot-run-qa-btn"
              disabled={!activeRender || effectiveQaBusy}
              onClick={() => void executeQaAction(false)}
              className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] disabled:opacity-45 text-xs font-medium text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5 text-[#8C93A3] shrink-0" />
              <span>{localQaBusy === "qa" ? "Checking..." : "Check Quality"}</span>
            </button>
            <button
              type="button"
              data-testid="slot-qa-reroll-btn"
              disabled={!activeRender || effectiveQaBusy}
              onClick={() => void executeQaAction(true)}
              className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#E5484D]/45 disabled:opacity-45 text-xs font-semibold text-[#E6E8EC] flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5 text-[#E5484D] shrink-0" />
              <span>
                {localQaBusy === "reroll" ? "Redrawing..." : "Check & Redo if Flawed"}
              </span>
            </button>
          </div>

          {onAutofixSlot && qaReport && (!qaPassed || qaReport.score < 92) && (
            <button
              type="button"
              data-testid="slot-autofix-btn"
              disabled={!activeRender || effectiveQaBusy}
              onClick={() => void executeAutofixAction()}
              className="w-full min-h-[38px] px-2.5 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/50 disabled:opacity-45 text-xs font-semibold text-[#00CEC9] flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0" />
              <span>
                {localQaBusy === "autofix"
                  ? "Repairing & Re-checking..."
                  : "Repair & Re-check (Keep Best)"}
              </span>
            </button>
          )}

          {qaError && (
            <div
              data-testid="slot-qa-error"
              className="p-2 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-[11px] text-[#E6E8EC] break-words"
            >
              {qaError}
            </div>
          )}

          {qaReport && (() => {
            const vlmAudited = isVlmAudited(qaReport);
            const isBlueprintRender = Boolean(
              activeRender && activeRender.model === "blueprint-grid-v1" && !vlmAudited
            );
            return (
              <div
                data-testid="slot-qa-report"
                className="p-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] space-y-2 min-w-0"
              >
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {isBlueprintRender ? (
                      <>
                        <span className="px-2 py-0.5 rounded-full border text-[10px] font-mono font-semibold bg-white/[0.05] border-white/[0.14] text-[#CBD5E1]">
                          BLUEPRINT
                        </span>
                        <span
                          data-testid="slot-qa-score"
                          className="text-[11px] font-mono text-[#8C93A3]"
                        >
                          Placeholder wireframe
                        </span>
                      </>
                    ) : !vlmAudited ? (
                      <>
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] font-mono font-semibold ${
                            qaPassed
                              ? "bg-cyan-500/15 border-cyan-400/40 text-cyan-200"
                              : "bg-[#E5484D]/20 border-[#E5484D] text-[#E5484D]"
                          }`}
                        >
                          {qaPassed ? "CV CHECK ONLY" : "CV FAIL"}
                        </span>
                        <span
                          data-testid="slot-qa-score"
                          className="text-xs font-mono font-semibold text-[#E6E8EC]"
                        >
                          {qaReport.score}/100
                        </span>
                      </>
                    ) : (
                      <>
                        <span
                          className={`px-2 py-0.5 rounded-full border text-[10px] font-mono font-semibold ${qaBadgeClasses(
                            qaPassed
                          )}`}
                        >
                          {qaPassed ? "PASS" : "FAIL"}
                        </span>
                        <span
                          data-testid="slot-qa-score"
                          className="text-xs font-mono font-semibold text-[#E6E8EC]"
                        >
                          {qaReport.score}/100
                        </span>
                      </>
                    )}
                    {!isBlueprintRender && qaReport.reroll_recommended && (
                      <span className="px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/50 text-[10px] font-mono text-amber-200">
                        Redraw Suggested
                      </span>
                    )}
                  </div>
                  <span className="px-2 py-0.5 rounded bg-[#181B22] border border-white/[0.08] text-[10px] font-mono text-[#8C93A3]">
                    {isBlueprintRender
                      ? "Layout sketch — render final art before checking quality"
                      : vlmAudited
                      ? qaReport.vlm_mode
                      : "Local check only (AI visual check not run)"}
                  </span>
                </div>

              {qaReport.vlm_warning && (
                <div className="p-2 rounded bg-amber-500/15 border border-amber-400/50 text-[11px] text-amber-200 break-words">
                  {qaReport.vlm_warning}
                </div>
              )}

              <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                {(
                  [
                    ["Fingers", qaReport.finger_anatomy_ok],
                    ["Face", qaReport.facial_coherence_ok],
                    ["Prompt", qaReport.prompt_adherence_ok],
                    ["Identity", qaReport.identity_match_ok],
                  ] as const
                ).map(([label, ok]) => (
                  <div
                    key={label}
                    className="px-2 py-1 rounded bg-[#181B22] border border-white/[0.06] flex items-center justify-between gap-1"
                  >
                    <span className="text-[#8C93A3]">{label}</span>
                    {!vlmAudited ? (
                      <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[#8C93A3]">
                        — Not run
                      </span>
                    ) : (
                      <span
                        className={`inline-flex items-center gap-1 font-mono text-[10px] ${
                          ok ? "text-emerald-300" : "text-[#E5484D]"
                        }`}
                      >
                        {ok ? (
                          <CheckCircle2 className="w-3 h-3" />
                        ) : (
                          <XCircle className="w-3 h-3" />
                        )}
                        {ok ? "OK" : "FAIL"}
                      </span>
                    )}
                  </div>
                ))}
              </div>

              {qaReport.defects.length > 0 && (
                <div className="flex flex-wrap gap-1">
                  {qaReport.defects.map((defect, idx) => (
                    <span
                      key={`${defect}-${idx}`}
                      className="px-1.5 py-0.5 rounded bg-[#E5484D]/15 border border-[#E5484D]/45 text-[10px] font-mono text-[#E5484D] break-words max-w-full"
                    >
                      {defect}
                    </span>
                  ))}
                </div>
              )}

              {qaReport.notes && (
                <p className="text-[11px] text-[#8C93A3] whitespace-pre-wrap break-words leading-snug">
                  {qaReport.notes}
                </p>
              )}

              <div className="text-[10px] font-mono text-[#8C93A3] break-words">
                {qaReport.width}×{qaReport.height} · luma {qaReport.mean_luma.toFixed(1)} · edge{" "}
                {qaReport.edge_energy.toFixed(1)}
                {qaReport.vlm_model ? ` · ${qaReport.vlm_model}` : ""}
              </div>
            </div>
            );
          })()}
        </div>

        {/* Panel Type & Shot Scale */}
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-[11px] text-[#8C93A3] mb-1">Panel Type</label>
            <select
              data-testid="slot-panel-type"
              value={draft.panel_type}
              onChange={(e) => {
                const nextType = e.target.value as PanelType;
                updateDraft((prev) => ({
                  ...prev,
                  panel_type: nextType,
                  lora_name: nextType === "environment" ? null : prev.lora_name,
                  lora_strength: nextType === "environment" ? 0 : prev.lora_strength,
                  loras: nextType === "environment" ? [] : prev.loras ?? [],
                }));
              }}
              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
            >
              <option value="character">character</option>
              <option value="environment">environment</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] text-[#8C93A3] mb-1">Shot Scale</label>
            <select
              data-testid="slot-shot-scale"
              value={draft.shot_scale}
              onChange={(e) =>
                updateDraft((prev) => ({ ...prev, shot_scale: e.target.value as ShotScale }))
              }
              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
            >
              <option value="wide_shot">wide_shot</option>
              <option value="medium_shot">medium_shot</option>
              <option value="medium_close_up">medium_close_up</option>
              <option value="close_up">close_up</option>
              <option value="extreme_close_up">extreme_close_up</option>
            </select>
          </div>
        </div>

        {/* Panel Frame Breakout Controls */}
        <div
          data-testid="slot-breakout-controls"
          className="p-2.5 rounded-xl bg-[#0B0C0F] border border-white/[0.08] space-y-2"
        >
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="text-[11px] font-semibold text-[#E6E8EC]">
              Panel Frame Breakout
            </span>
            <span className="text-[10px] font-mono text-[#8C93A3]">
              {(draft.breakout_edges ?? []).length > 0
                ? `${(draft.breakout_edges ?? []).join(", ")} · ${Math.round(
                    ((draft.breakout_strength ?? 0.72) || 0.72) * 100
                  )}%`
                : "Inside frame"}
            </span>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {(["top", "bottom", "left", "right"] as const).map((edge) => {
              const edges = draft.breakout_edges ?? [];
              const active = edges.includes(edge);
              return (
                <button
                  key={edge}
                  type="button"
                  data-testid={`slot-breakout-edge-${edge}`}
                  aria-pressed={active}
                  onClick={() =>
                    updateDraft((prev) => {
                      const cur = prev.breakout_edges ?? [];
                      const nextEdges = cur.includes(edge)
                        ? cur.filter((e) => e !== edge)
                        : [...cur, edge];
                      const nextStrength =
                        nextEdges.length > 0
                          ? prev.breakout_strength && prev.breakout_strength > 0
                            ? prev.breakout_strength
                            : 0.72
                          : 0.0;
                      return {
                        ...prev,
                        breakout_edges: nextEdges,
                        breakout_strength: nextStrength,
                      };
                    })
                  }
                  className={`min-h-[36px] px-2.5 rounded-lg border text-[11px] font-medium capitalize cursor-pointer transition-colors ${
                    active
                      ? "bg-[#00CEC9]/20 border-[#00CEC9] text-[#00CEC9]"
                      : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                  }`}
                >
                  {edge}
                </button>
              );
            })}
            <label className="flex items-center gap-1.5 flex-1 min-w-[120px] pl-1 text-[10px] text-[#8C93A3]">
              <span>Depth</span>
              <input
                type="range"
                data-testid="slot-breakout-strength"
                aria-label="Panel breakout depth strength"
                min={0}
                max={1}
                step={0.05}
                value={draft.breakout_strength ?? 0}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  updateDraft((prev) => ({
                    ...prev,
                    breakout_strength: Number.isFinite(val) ? clamp(val, 0, 1) : 0,
                  }));
                }}
                className="flex-1 h-6 accent-[#00CEC9] cursor-pointer"
              />
            </label>
          </div>
        </div>

        {/* Characters & Visual References Card */}
        {project && (() => {
          const draftSlotForPreview: Slot = {
            ...slot,
            panel_type: draft.panel_type,
            shot_scale: draft.shot_scale,
            chunks: draft.chunks,
            character_profile_ids: draft.character_profile_ids,
            character_states: draft.character_states ?? {},
            reference_images: draft.reference_images,
            balloons: draft.balloons,
            location_id: draft.location_id,
          };
          const resolvedCast = resolveSlotCastMembers(draftSlotForPreview, project.cast);
          const plannedRefs = previewSlotReferencePaths(
            draftSlotForPreview,
            project.cast,
            project.locations
          );
          const hasTurnaroundFallback = plannedRefs.some((item) => item.isTurnaroundFallback);
          const missingRefItems = plannedRefs.filter((item) => item.missingSheet);

          return (
          <div
            data-testid="slot-references-card"
            className="p-2.5 rounded-xl bg-[#0B0C0F] border border-white/[0.08] space-y-2.5 min-w-0"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#E6E8EC]">
                <Users className="w-3.5 h-3.5 text-[#E5484D] shrink-0" />
                <span>Characters &amp; Visual References</span>
              </div>
              <span className="text-[10px] font-mono text-[#8C93A3]">
                {draft.character_profile_ids.length} cast · {draft.reference_images.length} ref
              </span>
            </div>

            {Object.values(project.cast).length > 0 ? (
              <div className="space-y-2">
                <div className="flex flex-wrap gap-1.5">
                  {Object.values(project.cast).map((member) => {
                    const bound = draft.character_profile_ids.includes(member.id);
                    const refCount = (member.sheet_paths ?? []).length;
                    const wardrobeStates = Object.values(member.wardrobe_states ?? {});
                    const activeStateId = (draft.character_states ?? {})[member.id] ?? "";
                    return (
                      <div key={member.id} className="inline-flex items-center gap-1 flex-wrap">
                        <button
                          type="button"
                          data-testid={`slot-cast-pill-${member.id}`}
                          onClick={() =>
                            updateDraft((prev) => {
                              const exists = prev.character_profile_ids.includes(member.id);
                              return {
                                ...prev,
                                character_profile_ids: exists
                                  ? prev.character_profile_ids.filter((id) => id !== member.id)
                                  : [...prev.character_profile_ids, member.id],
                              };
                            })
                          }
                          className={`min-h-[34px] px-2.5 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 cursor-pointer transition-colors ${
                            bound
                              ? "bg-[#E5484D]/20 border-[#E5484D] text-[#E6E8EC]"
                              : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                          }`}
                        >
                          <span>{member.name}</span>
                          {refCount > 0 ? (
                            <span className="px-1 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[9px] font-mono">
                              {refCount} ref
                            </span>
                          ) : (
                            <span
                              data-testid={`slot-cast-nosheet-${member.id}`}
                              className={`px-1 py-0.5 rounded text-[9px] font-mono ${
                                bound
                                  ? "bg-amber-500/20 text-amber-300"
                                  : "bg-white/[0.06] text-[#8C93A3]"
                              }`}
                            >
                              no sheet
                            </span>
                          )}
                        </button>
                        {bound && wardrobeStates.length > 0 && (
                          <label className="inline-flex items-center gap-1">
                            <Shirt className="w-3 h-3 text-[#00CEC9] shrink-0" />
                            <select
                              data-testid={`slot-cast-state-${member.id}`}
                              aria-label={`Outfit or look for ${member.name}`}
                              value={activeStateId}
                              onChange={(e) => {
                                const val = e.target.value;
                                updateDraft((prev) => {
                                  const nextStates = { ...(prev.character_states ?? {}) };
                                  if (val) {
                                    nextStates[member.id] = val;
                                  } else {
                                    delete nextStates[member.id];
                                  }
                                  return { ...prev, character_states: nextStates };
                                });
                              }}
                              className="min-h-[30px] max-w-[140px] px-1.5 rounded-lg bg-[#181B22] border border-[#00CEC9]/40 text-[10px] text-[#E6E8EC]"
                            >
                              <option value="">Default Look</option>
                              {wardrobeStates.map((st) => (
                                <option key={st.id} value={st.id}>
                                  {st.label}
                                </option>
                              ))}
                            </select>
                          </label>
                        )}
                      </div>
                    );
                  })}
                </div>

                {/* Wave 1 Pre-Render Reference Preview Strip */}
                <div
                  data-testid="slot-prerefs-strip"
                  className="p-2 rounded-lg bg-[#12141A] border border-white/[0.06] space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2 text-[10px]">
                    <span className="font-semibold text-[#CBD5E1]">
                      Next Render References ({plannedRefs.length})
                    </span>
                    {resolvedCast.length > 0 && (
                      <span className="font-mono text-[#8C93A3] truncate">
                        Cast: {resolvedCast.map((m) => m.name).join(", ")}
                      </span>
                    )}
                  </div>
                  {plannedRefs.length === 0 ? (
                    <div className="text-[10px] font-mono text-[#8C93A3]">
                      Text-only (no visual references)
                    </div>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {plannedRefs.map((item, idx) => (
                        <div
                          key={`${item.kind}-${item.path || item.profileId || idx}`}
                          className={`flex items-center gap-1.5 px-1.5 py-1 rounded-lg border text-[10px] max-w-full ${
                            item.missingSheet || item.isTurnaroundFallback
                              ? "bg-amber-500/10 border-amber-400/45 text-amber-200"
                              : "bg-[#181B22] border-white/[0.08] text-[#E6E8EC]"
                          }`}
                        >
                          {item.path && !item.missingSheet ? (
                            <img
                              src={projectFileUrl(slug, item.path, cacheBust)}
                              alt={item.label}
                              className="w-6 h-6 rounded object-cover shrink-0 border border-white/10"
                            />
                          ) : (
                            <span className="w-6 h-6 rounded bg-amber-500/15 border border-amber-400/40 flex items-center justify-center shrink-0">
                              <AlertTriangle className="w-3 h-3 text-amber-300" />
                            </span>
                          )}
                          <div className="min-w-0">
                            <div className="font-medium truncate max-w-[140px]">
                              {item.label}
                              {item.stateId ? ` (${item.stateId})` : ""}
                            </div>
                            <div className="text-[9px] font-mono opacity-80 truncate max-w-[140px]">
                              {item.missingSheet
                                ? "no sheet"
                                : item.isTurnaroundFallback
                                ? "turnaround fallback"
                                : item.kind}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                  {(hasTurnaroundFallback || missingRefItems.length > 0) && (
                    <div
                      data-testid="slot-prerefs-warning"
                      className="p-1.5 rounded bg-amber-500/15 border border-amber-400/45 text-[10px] text-amber-200 flex items-start gap-1.5 leading-snug"
                    >
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-300" />
                      <span>
                        {hasTurnaroundFallback
                          ? "Turnaround composite fallback — generate a single-figure portrait for best consistency."
                          : ""}
                        {hasTurnaroundFallback && missingRefItems.length > 0 ? " " : ""}
                        {missingRefItems.length > 0
                          ? `Missing sheet for ${missingRefItems.map((m) => m.label).join(", ")}.`
                          : ""}
                      </span>
                    </div>
                  )}
                </div>

                {draft.panel_type !== "environment" && (() => {
                  const missingForSlot = getMissingCastMembersForSlots(
                    [draftSlotForPreview],
                    project.cast
                  );
                  if (missingForSlot.length === 0) return null;
                  return (
                    <div
                      data-testid="slot-missing-sheets-hint"
                      className="p-2 rounded-lg bg-amber-500/10 border border-amber-400/35 text-[11px] text-amber-200 leading-snug"
                    >
                      Missing character sheet for{" "}
                      <span className="font-semibold">
                        {missingForSlot.map((m) => m.name).join(", ")}
                      </span>{" "}
                      — will auto-render before this panel on real image engines (or click Gen Sheet now).
                    </div>
                  );
                })()}

                {/* Cast sheet management rows */}
                {(onPinCastSheet || onGenerateCastSheet) && (() => {
                  const allCastList = Object.values(project.cast);
                  const rowsMarkup = (
                    <div className="space-y-1.5">
                      {allCastList.map((member) => {
                      const sheets = member.sheet_paths ?? [];
                      const isGenBusy = refBusyKey === `gen:${member.id}`;
                      const isPinBusy = refBusyKey === `pin:${member.id}`;
                      return (
                        <div
                          key={`cast-ref-${member.id}`}
                          className="p-2 rounded-lg bg-[#12141A] border border-white/[0.06] flex items-center justify-between gap-2 flex-wrap"
                        >
                          <div className="flex items-center gap-1.5 min-w-0">
                            <span className="text-[11px] font-medium text-[#E6E8EC] truncate">
                              {member.name}
                            </span>
                            {sheets.slice(0, 2).map((sp) => (
                              <div key={sp} className="relative inline-flex items-center">
                                <img
                                  src={projectFileUrl(slug, sp, cacheBust)}
                                  alt={`${member.name} ref`}
                                  className="w-7 h-7 rounded object-cover border border-white/15"
                                />
                                {onRemoveCastSheet && (
                                  <button
                                    type="button"
                                    aria-label={`Remove ${member.name} sheet`}
                                    onClick={() => void onRemoveCastSheet(member.id, sp)}
                                    className="ml-0.5 px-1 rounded bg-[#181B22] text-[10px] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                                  >
                                    ×
                                  </button>
                                )}
                              </div>
                            ))}
                          </div>
                          <div className="flex items-center gap-1 shrink-0">
                            {activeRender && onPinCastSheet && (
                              <button
                                type="button"
                                data-testid={`pin-panel-to-${member.id}`}
                                disabled={Boolean(refBusyKey)}
                                onClick={async () => {
                                  setRefBusyKey(`pin:${member.id}`);
                                  try {
                                    await onPinCastSheet(member.id, activeRender.image_path);
                                  } finally {
                                    setRefBusyKey(null);
                                  }
                                }}
                                className="min-h-[30px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-[10px] text-[#E6E8EC] hover:border-[#E5484D]/60 disabled:opacity-45 cursor-pointer"
                              >
                                {isPinBusy ? "..." : "Pin Panel"}
                              </button>
                            )}
                            {onGenerateCastSheet && (
                              <button
                                type="button"
                                data-testid={`gen-cast-sheet-${member.id}`}
                                disabled={Boolean(refBusyKey)}
                                onClick={async () => {
                                  setRefBusyKey(`gen:${member.id}`);
                                  try {
                                    await onGenerateCastSheet(member.id);
                                  } finally {
                                    setRefBusyKey(null);
                                  }
                                }}
                                className={`min-h-[30px] px-2 rounded border text-[10px] disabled:opacity-45 cursor-pointer ${
                                  sheets.length === 0
                                    ? "bg-amber-500/15 border-amber-400/50 text-amber-200 hover:bg-amber-500/25 font-medium"
                                    : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                                }`}
                              >
                                {isGenBusy ? "..." : "Gen Sheet"}
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                    </div>
                  );
                  if (draft.character_profile_ids.length === 0) {
                    return (
                      <details
                        data-testid="slot-manage-cast-toggle"
                        className="rounded-lg bg-[#12141A] border border-white/[0.06] overflow-hidden"
                      >
                        <summary className="min-h-[32px] px-2 flex items-center justify-between text-[10px] font-medium text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer select-none">
                          <span>Manage Character Sheets ({allCastList.length})</span>
                          <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                        </summary>
                        <div className="p-1.5 pt-0 border-t border-white/[0.06]">
                          {rowsMarkup}
                        </div>
                      </details>
                    );
                  }
                  return rowsMarkup;
                })()}
              </div>
            ) : (
              <p className="text-[11px] text-[#8C93A3]">
                No characters yet — the AI Assistant can create them.
              </p>
            )}

            {/* Panel Explicit Reference Images */}
            <div className="pt-1.5 border-t border-white/[0.06] space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-[#8C93A3]">Panel Visual References</span>
                <select
                  data-testid="slot-add-ref-panel-select"
                  value=""
                  onChange={(e) => {
                    const chosen = e.target.value;
                    if (!chosen) return;
                    updateDraft((prev) => ({
                      ...prev,
                      reference_images: prev.reference_images.includes(chosen)
                        ? prev.reference_images
                        : [...prev.reference_images, chosen],
                    }));
                  }}
                  className="max-w-[190px] min-h-[34px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                >
                  <option value="">+ Pin rendered panel…</option>
                  {project.pages.flatMap((pg) =>
                    Object.values(pg.slots).flatMap((sl) => {
                      const ren =
                        sl.renders.find((r) => r.render_id === sl.active_render_id) ??
                        sl.renders[sl.renders.length - 1];
                      if (!ren || ren.image_path === activeRender?.image_path) return [];
                      return [
                        <option key={ren.image_path} value={ren.image_path}>
                          P{pg.page_number} · {sl.slot_id.toUpperCase()} ({sl.panel_id})
                        </option>,
                      ];
                    })
                  )}
                </select>
              </div>
              {draft.reference_images.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {draft.reference_images.map((refPath) => (
                    <div
                      key={refPath}
                      className="flex items-center gap-1 p-1 rounded-lg bg-[#12141A] border border-white/[0.08]"
                    >
                      <img
                        src={projectFileUrl(slug, refPath, cacheBust)}
                        alt={refPath}
                        className="w-8 h-8 rounded object-cover"
                      />
                      <button
                        type="button"
                        aria-label={`Remove reference ${refPath}`}
                        onClick={() =>
                          updateDraft((prev) => ({
                            ...prev,
                            reference_images: prev.reference_images.filter((p) => p !== refPath),
                          }))
                        }
                        className="px-1.5 text-xs text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        );
        })()}

        {/* Panel Prompt (4 Parts) Editor */}
        <div className="space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3]">
            Panel Prompt (4 Parts)
          </div>
          {CHUNK_LABELS.map((label, idx) => (
            <div key={label}>
              <label className="block text-[11px] text-[#8C93A3] mb-1">{label}</label>
              <textarea
                rows={2}
                data-testid={`slot-chunk-${idx}`}
                value={draft.chunks[idx] ?? ""}
                onChange={(e) => {
                  const val = e.target.value;
                  updateDraft((prev) => {
                    const nextChunks: [string, string, string, string] = [
                      prev.chunks[0] ?? "",
                      prev.chunks[1] ?? "",
                      prev.chunks[2] ?? "",
                      prev.chunks[3] ?? "",
                    ];
                    nextChunks[idx] = val;
                    return { ...prev, chunks: nextChunks };
                  });
                }}
                placeholder={`${label}...`}
                className="w-full p-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
              />
            </div>
          ))}
        </div>

        {/* Negative Prompt */}
        <div>
          <label className="block text-[11px] text-[#8C93A3] mb-1">Negative Prompt</label>
          <textarea
            rows={2}
            value={draft.negative_prompt}
            onChange={(e) =>
              updateDraft((prev) => ({ ...prev, negative_prompt: e.target.value }))
            }
            className="w-full p-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] focus:outline-none focus:border-[#E5484D]"
          />
        </div>

        {/* Balloons / Captions / SFX Editors */}
        <div className="space-y-2.5 pt-1 border-t border-white/[0.08]">
          {/* Balloons */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#E6E8EC]">
                Balloons ({draft.balloons.length})
              </span>
              <button
                type="button"
                data-testid="add-balloon-btn"
                onClick={() =>
                  updateDraft((prev) => ({
                    ...prev,
                    balloons: [
                      ...prev.balloons,
                      {
                        id: `bal_${Date.now().toString(36)}`,
                        speaker: "Character",
                        text: "Line of dialogue...",
                        style: "speech",
                        position: "auto",
                        coords: null,
                        lock_coords: false,
                        tail_target: null,
                      } satisfies Balloon,
                    ],
                  }))
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Balloon</span>
              </button>
            </div>
            {draft.balloons.map((b, idx) => (
              <div
                key={b.id}
                className="p-2 rounded-lg bg-[#181B22] border border-white/[0.08] space-y-1.5"
              >
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={b.speaker}
                    onChange={(e) =>
                      updateDraft((prev) => ({
                        ...prev,
                        balloons: prev.balloons.map((item, i) =>
                          i === idx ? { ...item, speaker: e.target.value } : item
                        ),
                      }))
                    }
                    placeholder="Speaker"
                    className="flex-1 min-h-[40px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      if (aimingBalloonIdx === idx) setAimingBalloonIdx(null);
                      const removedId = b.id;
                      updateDraft((prev) => ({
                        ...prev,
                        balloons: prev.balloons
                          .filter((_, i) => i !== idx)
                          .map((item) =>
                            item.linked_to === removedId ? { ...item, linked_to: null } : item
                          ),
                      }));
                    }}
                    aria-label="Remove balloon"
                    className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded bg-[#12141A] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <input
                  type="text"
                  value={b.text}
                  onChange={(e) =>
                    updateDraft((prev) => ({
                      ...prev,
                      balloons: prev.balloons.map((item, i) =>
                        i === idx ? { ...item, text: e.target.value || " " } : item
                      ),
                    }))
                  }
                  className="w-full min-h-[40px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <div>
                    <label
                      htmlFor={`balloon-style-${idx}`}
                      className="block text-[10px] text-[#8C93A3] mb-0.5"
                    >
                      Style
                    </label>
                    <select
                      id={`balloon-style-${idx}`}
                      data-testid={`balloon-style-${idx}`}
                      aria-label={`Balloon ${idx + 1} style`}
                      value={b.style ?? "speech"}
                      onChange={(e) => {
                        const nextStyle = e.target.value as BalloonStyle;
                        updateDraft((prev) => ({
                          ...prev,
                          balloons: prev.balloons.map((item, i) =>
                            i === idx ? { ...item, style: nextStyle } : item
                          ),
                        }));
                      }}
                      className="w-full min-h-[34px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      <option value="speech">Speech</option>
                      <option value="thought">Thought</option>
                      <option value="shout">Shout</option>
                      <option value="whisper">Whisper</option>
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor={`balloon-position-${idx}`}
                      className="block text-[10px] text-[#8C93A3] mb-0.5"
                    >
                      Position
                    </label>
                    <select
                      id={`balloon-position-${idx}`}
                      data-testid={`balloon-position-${idx}`}
                      aria-label={`Balloon ${idx + 1} position`}
                      value={b.position || "auto"}
                      onChange={(e) => {
                        const nextPos = e.target.value;
                        updateDraft((prev) => ({
                          ...prev,
                          balloons: prev.balloons.map((item, i) =>
                            i === idx ? { ...item, position: nextPos } : item
                          ),
                        }));
                      }}
                      className="w-full min-h-[34px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      <option value="auto">Auto</option>
                      <option value="top_left">Top Left</option>
                      <option value="top_right">Top Right</option>
                      <option value="bottom_left">Bottom Left</option>
                      <option value="bottom_right">Bottom Right</option>
                      <option value="top_center">Top Center</option>
                      <option value="bottom_center">Bottom Center</option>
                    </select>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-1.5 flex-wrap pt-0.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-[10px] font-mono text-[#8C93A3]">
                      Tail:{" "}
                      {b.tail_target
                        ? `[${b.tail_target[0].toFixed(2)}, ${b.tail_target[1].toFixed(2)}]`
                        : "Auto"}
                    </span>
                    <label className="min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] inline-flex items-center gap-1.5 text-[10px] text-[#E6E8EC] cursor-pointer">
                      <input
                        type="checkbox"
                        data-testid={`balloon-cross-gutter-${idx}`}
                        checked={Boolean(b.cross_gutter)}
                        onChange={(e) =>
                          updateDraft((prev) => ({
                            ...prev,
                            balloons: prev.balloons.map((item, i) =>
                              i === idx ? { ...item, cross_gutter: e.target.checked } : item
                            ),
                          }))
                        }
                        className="w-3.5 h-3.5 accent-[#00CEC9] cursor-pointer"
                      />
                      <span>Cross Gutter</span>
                    </label>
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      data-testid={`balloon-aim-tail-${idx}`}
                      onClick={() => {
                        setRecenterArmed(false);
                        setPreviewMode("full");
                        setAimingBalloonIdx((cur) => (cur === idx ? null : idx));
                      }}
                      className={`min-h-[30px] px-2 rounded border text-[10px] font-medium flex items-center gap-1 cursor-pointer ${
                        aimingBalloonIdx === idx
                          ? "bg-[#00CEC9]/20 border-[#00CEC9] text-[#00CEC9]"
                          : "bg-[#12141A] border-white/[0.08] text-[#E6E8EC] hover:border-[#00CEC9]/50"
                      }`}
                    >
                      <Crosshair className="w-3 h-3" />
                      <span>{aimingBalloonIdx === idx ? "Tap Preview…" : "Aim Tail"}</span>
                    </button>
                    <button
                      type="button"
                      data-testid={`balloon-reset-tail-${idx}`}
                      disabled={!b.tail_target}
                      onClick={() => {
                        if (aimingBalloonIdx === idx) setAimingBalloonIdx(null);
                        updateDraft((prev) => ({
                          ...prev,
                          balloons: prev.balloons.map((item, i) =>
                            i === idx ? { ...item, tail_target: null } : item
                          ),
                        }));
                      }}
                      className="min-h-[30px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-[10px] text-[#8C93A3] hover:text-[#E6E8EC] disabled:opacity-40 cursor-pointer"
                    >
                      Reset
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Captions */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#E6E8EC]">
                Captions ({draft.captions.length})
              </span>
              <button
                type="button"
                data-testid="add-caption-btn"
                onClick={() =>
                  updateDraft((prev) => ({
                    ...prev,
                    captions: [
                      ...prev.captions,
                      {
                        id: `cap_${Date.now().toString(36)}`,
                        text: "Editorial caption...",
                        position: "auto",
                        coords: null,
                        lock_coords: false,
                      } satisfies Caption,
                    ],
                  }))
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Caption</span>
              </button>
            </div>
            {draft.captions.map((c, idx) => (
              <div key={c.id} className="space-y-1">
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={c.text}
                    onChange={(e) =>
                      updateDraft((prev) => ({
                        ...prev,
                        captions: prev.captions.map((item, i) =>
                          i === idx ? { ...item, text: e.target.value || " " } : item
                        ),
                      }))
                    }
                    className="flex-1 min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  />
                  <label className="min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] inline-flex items-center gap-1 text-[10px] text-[#E6E8EC] cursor-pointer shrink-0">
                    <input
                      type="checkbox"
                      data-testid={`caption-cross-gutter-${idx}`}
                      checked={Boolean(c.cross_gutter)}
                      onChange={(e) =>
                        updateDraft((prev) => ({
                          ...prev,
                          captions: prev.captions.map((item, i) =>
                            i === idx ? { ...item, cross_gutter: e.target.checked } : item
                          ),
                        }))
                      }
                      className="w-3.5 h-3.5 accent-[#00CEC9] cursor-pointer"
                    />
                    <span>Cross Gutter</span>
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      updateDraft((prev) => ({
                        ...prev,
                        captions: prev.captions.filter((_, i) => i !== idx),
                      }))
                    }
                    aria-label="Remove caption"
                    className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          {/* SFX */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-[#E6E8EC]">
                SFX ({draft.sfx.length})
              </span>
              <button
                type="button"
                data-testid="add-sfx-btn"
                onClick={() =>
                  updateDraft((prev) => ({
                    ...prev,
                    sfx: [
                      ...prev.sfx,
                      {
                        id: `sfx_${Date.now().toString(36)}`,
                        text: "KRAK!",
                        position: "auto",
                        coords: null,
                        color: "#E5484D",
                        outline_color: "#10131A",
                      } satisfies SfxItem,
                    ],
                  }))
                }
                className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>SFX</span>
              </button>
            </div>
            {draft.sfx.map((s, idx) => (
              <div key={s.id} className="flex items-center gap-1.5 flex-wrap">
                <input
                  type="text"
                  value={s.text}
                  onChange={(e) =>
                    updateDraft((prev) => ({
                      ...prev,
                      sfx: prev.sfx.map((item, i) =>
                        i === idx ? { ...item, text: e.target.value || "!" } : item
                      ),
                    }))
                  }
                  className="flex-1 min-w-[90px] min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-semibold text-[#E6E8EC]"
                />
                <input
                  type="text"
                  value={s.color}
                  onChange={(e) =>
                    updateDraft((prev) => ({
                      ...prev,
                      sfx: prev.sfx.map((item, i) =>
                        i === idx ? { ...item, color: e.target.value } : item
                      ),
                    }))
                  }
                  className="w-20 min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                />
                <label className="min-h-[40px] px-2 rounded-lg bg-[#181B22] border border-white/[0.08] inline-flex items-center gap-1 text-[10px] text-[#E6E8EC] cursor-pointer shrink-0">
                  <input
                    type="checkbox"
                    data-testid={`sfx-cross-gutter-${idx}`}
                    checked={Boolean(s.cross_gutter)}
                    onChange={(e) =>
                      updateDraft((prev) => ({
                        ...prev,
                        sfx: prev.sfx.map((item, i) =>
                          i === idx ? { ...item, cross_gutter: e.target.checked } : item
                        ),
                      }))
                    }
                    className="w-3.5 h-3.5 accent-[#00CEC9] cursor-pointer"
                  />
                  <span>Cross Gutter</span>
                </label>
                <button
                  type="button"
                  onClick={() =>
                    updateDraft((prev) => ({
                      ...prev,
                      sfx: prev.sfx.filter((_, i) => i !== idx),
                    }))
                  }
                  aria-label="Remove SFX"
                  className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Collapsible Advanced Drawer */}
        <div className="rounded-xl border border-white/[0.08] bg-[#181B22]/60 overflow-hidden">
          <button
            type="button"
            data-testid="slot-advanced-toggle"
            onClick={() => setAdvancedOpen((v) => !v)}
            className="w-full min-h-[44px] px-3 flex items-center justify-between text-xs font-semibold text-[#E6E8EC] cursor-pointer"
          >
            <span>Advanced (LoRA, CLIP Skip, Seed, Engine)</span>
            {advancedOpen ? (
              <ChevronDown className="w-4 h-4 text-[#8C93A3]" />
            ) : (
              <ChevronRight className="w-4 h-4 text-[#8C93A3]" />
            )}
          </button>

          {advancedOpen && (
            <div
              data-testid="slot-advanced-body"
              className="p-3 pt-2 space-y-2.5 border-t border-white/[0.08]"
            >
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">
                  Engine Override
                </label>
                <select
                  value={draft.engine_id ?? ""}
                  onChange={(e) =>
                    updateDraft((prev) => ({
                      ...prev,
                      engine_id: e.target.value || null,
                    }))
                  }
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                >
                  <option value="">Project Default ({defaultImageEngineId || "blueprint-local"})</option>
                  {imageEngines.map((eng) => (
                    <option key={eng.id} value={eng.id}>
                      {eng.name} ({eng.adapter})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">
                  Model Override
                </label>
                <select
                  data-testid="slot-model-override"
                  aria-label="Panel Model Override"
                  value={draft.model ?? ""}
                  onChange={(e) =>
                    updateDraft((prev) => ({
                      ...prev,
                      model: e.target.value || null,
                    }))
                  }
                  className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                >
                  <option value="">
                    Engine Default (
                    {shortModelLabel(
                      effectiveEngine?.default_model || effectiveEngine?.last_probe?.active_model
                    )}
                    )
                  </option>
                  {draft.model &&
                    !activeModelsForSlot.some((m) => m.file === draft.model) && (
                      <option value={draft.model}>{shortModelLabel(draft.model)}</option>
                    )}
                  {activeModelsForSlot.map((m) => (
                    <option key={m.file} value={m.file}>
                      {m.name || shortModelLabel(m.file)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    LoRA {draft.panel_type === "environment" ? "(disabled)" : ""}
                  </label>
                  <input
                    type="text"
                    list="slot-installed-loras"
                    data-testid="slot-lora-name"
                    disabled={draft.panel_type === "environment"}
                    value={draft.panel_type === "environment" ? "" : draft.lora_name ?? ""}
                    onChange={(e) =>
                      updateDraft((prev) => ({ ...prev, lora_name: e.target.value || null }))
                    }
                    placeholder="optional.safetensors"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC] disabled:opacity-45"
                  />
                  <datalist id="slot-installed-loras">
                    {activeLorasForSlot.map((l) => (
                      <option key={l.file} value={l.file}>
                        {l.name || l.file}
                      </option>
                    ))}
                  </datalist>
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">
                    LoRA Strength
                  </label>
                  <input
                    type="number"
                    data-testid="slot-lora-strength-input"
                    step="0.05"
                    min={0}
                    max={2}
                    disabled={draft.panel_type === "environment"}
                    value={draft.panel_type === "environment" ? 0 : draft.lora_strength}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (raw === "") {
                        updateDraft((prev) => ({ ...prev, lora_strength: 0 }));
                        return;
                      }
                      const parsed = Number(raw);
                      if (!Number.isFinite(parsed)) return;
                      updateDraft((prev) => ({
                        ...prev,
                        lora_strength: clamp(parsed, 0, 2),
                      }));
                    }}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC] disabled:opacity-45"
                  />
                </div>
              </div>

              {draft.panel_type !== "environment" && (
                <div className="p-2 rounded-lg bg-[#12141A] border border-white/[0.06] space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-[#E6E8EC]">
                      LoRA Stack ({(draft.loras ?? []).length})
                    </span>
                    <div className="flex items-center gap-1 min-w-0">
                      <select
                        data-testid="slot-lora-picker-select"
                        aria-label="Add Installed LoRA"
                        value={pendingLoraFile}
                        onChange={(e) => setPendingLoraFile(e.target.value)}
                        className="min-h-[32px] max-w-[165px] px-2 rounded bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                      >
                        <option value="">Select installed LoRA…</option>
                        {activeLorasForSlot.map((l) => (
                          <option key={l.file} value={l.file}>
                            {l.name || l.file}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        data-testid="slot-lora-add-btn"
                        disabled={!pendingLoraFile}
                        onClick={() => {
                          if (!pendingLoraFile) return;
                          updateDraft((prev) => {
                            const existing = prev.loras ?? [];
                            if (
                              existing.some(
                                (item) => item.file.toLowerCase() === pendingLoraFile.toLowerCase()
                              )
                            ) {
                              return prev;
                            }
                            const nextSpec: LoraSpec = {
                              file: pendingLoraFile,
                              weight: 0.75,
                              mode: "all",
                            };
                            return { ...prev, loras: [...existing, nextSpec] };
                          });
                          setPendingLoraFile("");
                        }}
                        className="min-h-[32px] px-2.5 rounded bg-[#E5484D] hover:bg-[#d63b40] text-white text-[11px] font-semibold cursor-pointer disabled:opacity-40 shrink-0"
                      >
                        + Add
                      </button>
                    </div>
                  </div>

                  {(draft.loras ?? []).map((lItem, idx) => (
                    <div
                      key={`${lItem.file}-${idx}`}
                      data-testid={`slot-lora-stack-item-${idx}`}
                      className="flex items-center gap-1.5"
                    >
                      <span className="flex-1 text-[11px] font-mono text-[#E6E8EC] truncate">
                        {lItem.file}
                      </span>
                      <input
                        type="number"
                        step="0.05"
                        min={-2}
                        max={2}
                        aria-label={`Weight for ${lItem.file}`}
                        value={lItem.weight}
                        onChange={(e) => {
                          const parsed = Number(e.target.value);
                          if (!Number.isFinite(parsed)) return;
                          updateDraft((prev) => ({
                            ...prev,
                            loras: (prev.loras ?? []).map((it, i) =>
                              i === idx ? { ...it, weight: clamp(parsed, -2, 2) } : it
                            ),
                          }));
                        }}
                        className="w-16 min-h-[30px] px-1.5 rounded bg-[#181B22] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                      />
                      <button
                        type="button"
                        aria-label={`Remove LoRA ${lItem.file}`}
                        onClick={() =>
                          updateDraft((prev) => ({
                            ...prev,
                            loras: (prev.loras ?? []).filter((_, i) => i !== idx),
                          }))
                        }
                        className="min-h-[30px] min-w-[30px] flex items-center justify-center rounded bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}

                  {/* Quick SDXL Expression & Speed LoRA Sliders */}
                  {(() => {
                    const getLoraWeight = (file: string): number => {
                      const found = (draft.loras ?? []).find(
                        (it) => it.file.toLowerCase() === file.toLowerCase()
                      );
                      return found ? Number(found.weight) : 0;
                    };
                    const setSliderLora = (file: string, nextWeight: number) => {
                      updateDraft((prev) => {
                        const rest = (prev.loras ?? []).filter(
                          (it) => it.file.toLowerCase() !== file.toLowerCase()
                        );
                        if (Math.abs(nextWeight) < 0.05) {
                          return { ...prev, loras: rest };
                        }
                        return {
                          ...prev,
                          loras: [
                            ...rest,
                            {
                              file,
                              weight: Math.round(clamp(nextWeight, -2, 2) * 20) / 20,
                              mode: "all",
                            },
                          ],
                        };
                      });
                    };
                    const smileW = getLoraWeight("smiling_slider_lora_f16.ckpt");
                    const surpriseW = getLoraWeight("surprised_look_slider_lora_f16.ckpt");
                    const ageW = getLoraWeight("age_slider_lora_f16.ckpt");
                    const fixHandsOn = getLoraWeight("fix_hands_slider_lora_f16.ckpt") > 0;
                    const hyperOn = getLoraWeight("hyper_sdxl_8_step_lora_f16.ckpt") > 0;
                    return (
                      <div
                        data-testid="slot-expression-sliders"
                        className="pt-2 mt-1 border-t border-white/[0.06] space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-wide text-[#8C93A3]">
                            SDXL Expression &amp; Speed Sliders
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              data-testid="slot-toggle-fix-hands"
                              aria-pressed={fixHandsOn}
                              onClick={() =>
                                setSliderLora("fix_hands_slider_lora_f16.ckpt", fixHandsOn ? 0 : 0.85)
                              }
                              className={`px-2 py-0.5 rounded text-[10px] font-medium border cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9] ${
                                fixHandsOn
                                  ? "bg-[#00CEC9]/20 border-[#00CEC9]/60 text-[#00CEC9]"
                                  : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                              }`}
                            >
                              Fix Hands
                            </button>
                            <button
                              type="button"
                              data-testid="slot-toggle-hyper-8step"
                              aria-pressed={hyperOn}
                              onClick={() =>
                                setSliderLora("hyper_sdxl_8_step_lora_f16.ckpt", hyperOn ? 0 : 0.8)
                              }
                              className={`px-2 py-0.5 rounded text-[10px] font-medium border cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-400 ${
                                hyperOn
                                  ? "bg-amber-500/20 border-amber-400/60 text-amber-200"
                                  : "bg-[#181B22] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                              }`}
                            >
                              Hyper 8-Step
                            </button>
                          </div>
                        </div>
                        <div className="grid grid-cols-3 gap-2">
                          {[
                            {
                              id: "smile",
                              label: "Smile",
                              file: "smiling_slider_lora_f16.ckpt",
                              val: smileW,
                            },
                            {
                              id: "surprise",
                              label: "Surprise",
                              file: "surprised_look_slider_lora_f16.ckpt",
                              val: surpriseW,
                            },
                            {
                              id: "age",
                              label: "Age",
                              file: "age_slider_lora_f16.ckpt",
                              val: ageW,
                            },
                          ].map((sl) => (
                            <div key={sl.id} className="space-y-0.5">
                              <label
                                htmlFor={`slot-expr-${sl.id}`}
                                className="flex items-center justify-between text-[10px] text-[#8C93A3]"
                              >
                                <span>{sl.label}</span>
                                <span className="font-mono text-[#E6E8EC]">
                                  {sl.val > 0 ? `+${sl.val.toFixed(1)}` : sl.val.toFixed(1)}
                                </span>
                              </label>
                              <input
                                id={`slot-expr-${sl.id}`}
                                data-testid={`slot-expr-${sl.id}`}
                                type="range"
                                min={-2}
                                max={2}
                                step={0.1}
                                value={sl.val}
                                aria-valuetext={`${sl.label} ${sl.val.toFixed(1)}`}
                                onChange={(e) => setSliderLora(sl.file, Number(e.target.value))}
                                className="w-full h-6 accent-[#00CEC9] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })()}

                  {project &&
                    draft.character_profile_ids.some((cid) =>
                      Boolean(project.cast[cid]?.lora_name)
                    ) && (
                      <div className="text-[10px] text-[#8C93A3] font-mono">
                        Inherited from Cast:{" "}
                        {draft.character_profile_ids
                          .map((cid) => project.cast[cid])
                          .filter((m) => m && m.lora_name)
                          .map((m) => `${m.name} → ${m.lora_name} (${m.lora_strength})`)
                          .join(", ")}
                      </div>
                    )}
                </div>
              )}

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Seed</label>
                  <div className="flex items-center gap-1">
                    <input
                      type="number"
                      data-testid="slot-seed-input"
                      value={draft.seed ?? ""}
                      onChange={(e) => {
                        const raw = e.target.value;
                        if (raw === "") {
                          updateDraft((prev) => ({ ...prev, seed: null }));
                          return;
                        }
                        const parsed = Number(raw);
                        if (!Number.isFinite(parsed)) return;
                        updateDraft((prev) => ({
                          ...prev,
                          seed: Math.trunc(parsed),
                        }));
                      }}
                      placeholder="random"
                      className="flex-1 min-w-0 min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        updateDraft((prev) => ({
                          ...prev,
                          seed: Math.floor(Math.random() * 2_000_000_000) + 1,
                        }))
                      }
                      aria-label="Randomize seed"
                      className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#12141A] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
                    >
                      <Dices className="w-4 h-4" />
                    </button>
                  </div>
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">CLIP Skip</label>
                  <input
                    type="number"
                    data-testid="slot-clip-skip-input"
                    min={1}
                    max={12}
                    value={draft.clip_skip ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (raw === "") {
                        updateDraft((prev) => ({ ...prev, clip_skip: null }));
                        return;
                      }
                      const parsed = Number(raw);
                      if (!Number.isFinite(parsed)) return;
                      updateDraft((prev) => ({
                        ...prev,
                        clip_skip: clamp(Math.round(parsed), 1, 12),
                      }));
                    }}
                    placeholder="auto"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Model</label>
                  <input
                    type="text"
                    value={draft.model ?? ""}
                    onChange={(e) =>
                      updateDraft((prev) => ({ ...prev, model: e.target.value || null }))
                    }
                    placeholder="engine default"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Sampler</label>
                  <input
                    type="text"
                    value={draft.sampler ?? ""}
                    onChange={(e) =>
                      updateDraft((prev) => ({ ...prev, sampler: e.target.value || null }))
                    }
                    placeholder="DPM++ 2M AYS"
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Steps</label>
                  <input
                    type="number"
                    data-testid="slot-steps-input"
                    min={1}
                    max={150}
                    value={draft.steps ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (raw === "") {
                        updateDraft((prev) => ({ ...prev, steps: null }));
                        return;
                      }
                      const parsed = Number(raw);
                      if (!Number.isFinite(parsed)) return;
                      updateDraft((prev) => ({
                        ...prev,
                        steps: clamp(Math.round(parsed), 1, 150),
                      }));
                    }}
                    placeholder="24"
                    className="w-full min-h-[40px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">CFG</label>
                  <input
                    type="number"
                    data-testid="slot-cfg-input"
                    step="0.5"
                    min={0}
                    max={30}
                    value={draft.cfg_scale ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (raw === "") {
                        updateDraft((prev) => ({ ...prev, cfg_scale: null }));
                        return;
                      }
                      const parsed = Number(raw);
                      if (!Number.isFinite(parsed)) return;
                      updateDraft((prev) => ({
                        ...prev,
                        cfg_scale: clamp(parsed, 0, 30),
                      }));
                    }}
                    placeholder="5.5"
                    className="w-full min-h-[40px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Shift</label>
                  <input
                    type="number"
                    data-testid="slot-shift-input"
                    step="0.1"
                    min={0.1}
                    max={20}
                    value={draft.shift ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      if (raw === "") {
                        updateDraft((prev) => ({ ...prev, shift: null }));
                        return;
                      }
                      const parsed = Number(raw);
                      if (!Number.isFinite(parsed)) return;
                      updateDraft((prev) => ({
                        ...prev,
                        shift: clamp(parsed, 0.1, 20),
                      }));
                    }}
                    placeholder="1.0"
                    className="w-full min-h-[40px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
                  />
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
      )}
    </div>
  );

  if (isDesktop) {
    return (
      <aside
        data-testid="slot-sheet-desktop"
        className="w-[400px] xl:w-[420px] shrink-0 h-full border-l border-white/[0.08] overflow-hidden"
      >
        {content}
      </aside>
    );
  }

  return (
    <div
      data-testid="slot-sheet-mobile"
      className={`fixed inset-x-0 bottom-0 z-40 rounded-t-2xl border-t border-white/[0.12] shadow-2xl overflow-hidden transition-[height] duration-200 ${
        snapExpanded ? "h-[92dvh]" : "h-[50dvh]"
      }`}
    >
      {content}
    </div>
  );
}

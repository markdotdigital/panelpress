import { useEffect, useMemo, useRef, useState } from "react";
import {
  Brush,
  Check,
  Dices,
  Film,
  Image as ImageIcon,
  Layers,
  Lock,
  MapPin,
  RefreshCw,
  SlidersHorizontal,
  Type,
  Users,
  X,
} from "lucide-react";
import type {
  CanvasMode,
  EngineEntry,
  EngineModelEntry,
  ProjectState,
  RenderProgressState,
  Slot,
} from "../types/api";
import { isQaPassed, isVlmAudited } from "../types/api";
import { fetchEngineModels, projectFileUrl } from "../api/client";
import {
  filterImageCheckpoints,
  isNonImageModelName,
  resolveEngineImageModel,
  shortModelLabel,
} from "../utils/slice3";

interface PanelQuickDrawerProps {
  open: boolean;
  slug: string;
  pageNumber: number;
  slot: Slot | null;
  project: ProjectState | null;
  engines: EngineEntry[];
  defaultImageEngineId: string | null;
  installedModels?: EngineModelEntry[];
  progress?: RenderProgressState;
  cacheBust: number;
  onClose: () => void;
  onSaveSlot: (pageNumber: number, slotId: string, patch: Partial<Slot>) => Promise<void>;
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
  onSelectTake?: (pageNumber: number, slotId: string, renderId: string) => Promise<void>;
  onSwitchMode: (mode: CanvasMode) => void;
  onOpenFullInspector: () => void;
}

export function resolveEngineMaxRefs(
  eng: EngineEntry | null | undefined,
  activeModelFile?: string | null
): number | null {
  if (!eng) return null;
  if (typeof eng.max_refs === "number" && eng.max_refs > 0) return eng.max_refs;
  if (eng.adapter === "gemini_image") return 14;
  if (eng.adapter === "openai_image") {
    return (eng.default_model || "").toLowerCase().includes("gpt-image") ? 16 : 4;
  }
  if (eng.adapter === "fal_ai") {
    return (eng.default_model || "").toLowerCase().includes("flux-2") ? 10 : 4;
  }
  const activeLow = (
    activeModelFile ||
    resolveEngineImageModel(eng) ||
    eng.default_model ||
    ""
  ).toLowerCase();
  if (eng.adapter === "tiiny_ai") {
    return activeLow.includes("qwen") && activeLow.includes("image") ? 3 : 1;
  }
  if (eng.adapter === "draw_things_grpc") {
    return activeLow.includes("qwen") || activeLow.includes("flux") || activeLow.includes("kontext")
      ? 3
      : 1;
  }
  if (eng.adapter === "comfyui") {
    return 3;
  }
  return null;
}

export function PanelQuickDrawer({
  open,
  slug,
  pageNumber,
  slot,
  project,
  engines,
  defaultImageEngineId,
  installedModels = [],
  progress,
  cacheBust,
  onClose,
  onSaveSlot,
  onRenderSlot,
  onSelectTake,
  onSwitchMode,
  onOpenFullInspector,
}: PanelQuickDrawerProps) {
  const [selectedRefs, setSelectedRefs] = useState<string[]>(() => [
    ...(slot?.reference_images ?? []),
  ]);
  const [selectedCastIds, setSelectedCastIds] = useState<string[]>(() => [
    ...(slot?.character_profile_ids ?? []),
  ]);
  const [selectedLocationId, setSelectedLocationId] = useState<string | null>(
    () => slot?.location_id ?? null
  );
  const [engineId, setEngineId] = useState<string>(
    () => slot?.engine_id || defaultImageEngineId || "blueprint-local"
  );
  const [modelOverride, setModelOverride] = useState<string>(() => slot?.model || "");
  const [busy, setBusy] = useState<null | "save" | "reroll" | "save_reroll" | "take">(null);
  const [lockConfirm, setLockConfirm] = useState<null | "reroll" | "save_reroll">(null);
  const [overrideModels, setOverrideModels] = useState<{
    engineId: string;
    models: EngineModelEntry[];
  } | null>(null);

  const initKeyRef = useRef<string>("");

  useEffect(() => {
    if (!open || !slot) {
      initKeyRef.current = "";
      return;
    }
    const nextKey = `${pageNumber}:${slot.slot_id}`;
    if (initKeyRef.current === nextKey) {
      return;
    }
    initKeyRef.current = nextKey;
    setSelectedRefs([...(slot.reference_images ?? [])]);
    setSelectedCastIds([...(slot.character_profile_ids ?? [])]);
    setSelectedLocationId(slot.location_id ?? null);
    setEngineId(slot.engine_id || defaultImageEngineId || "blueprint-local");
    setModelOverride(slot.model || "");
    setLockConfirm(null);
  }, [open, slot, pageNumber, defaultImageEngineId]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const imageEngines = useMemo(
    () => engines.filter((e) => e.enabled && (e.role === "image" || e.role === "both")),
    [engines]
  );

  const effectiveEngine = useMemo(
    () => imageEngines.find((e) => e.id === engineId) ?? null,
    [imageEngines, engineId]
  );

  const effectiveModelFile =
    modelOverride.trim() || resolveEngineImageModel(effectiveEngine, slot?.model) || null;
  const maxRefs = resolveEngineMaxRefs(effectiveEngine, effectiveModelFile);
  useEffect(() => {
    const baseEngineId = defaultImageEngineId || "blueprint-local";
    if (!open || !engineId || engineId === baseEngineId || engineId === "blueprint-local") {
      setOverrideModels(null);
      return;
    }
    let cancelled = false;
    fetchEngineModels(engineId, { includeCatalog: false, includeVideo: false })
      .then((res) => {
        if (!cancelled) {
          setOverrideModels({
            engineId,
            models: res.models ?? [],
          });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setOverrideModels(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, engineId, defaultImageEngineId]);

  const selectableModels = useMemo(() => {
    const baseEngineId = defaultImageEngineId || "blueprint-local";
    if (engineId === baseEngineId) {
      return filterImageCheckpoints(installedModels);
    }
    if (overrideModels && overrideModels.engineId === engineId) {
      return filterImageCheckpoints(overrideModels.models);
    }
    const probed = effectiveEngine?.last_probe?.models ?? [];
    return probed
      .filter((m) => m && m !== "blueprint-grid-v1" && !isNonImageModelName(m))
      .map((file) => ({
        file,
        name: shortModelLabel(file),
        installed: true,
        active: file === effectiveEngine?.last_probe?.active_model,
      }));
  }, [engineId, defaultImageEngineId, installedModels, overrideModels, effectiveEngine]);

  if (!open || !slot || !project) return null;

  const isLocked = Boolean(slot.locked || slot.approval_state === "approved");
  const castEntries = Object.values(project.cast ?? {});
  const locationEntries = Object.values(project.locations ?? {});

  const toggleCastSheetRef = (profileId: string, sheetPath: string) => {
    const exists = selectedRefs.includes(sheetPath);
    const nextRefs = exists
      ? selectedRefs.filter((p) => p !== sheetPath)
      : [...selectedRefs, sheetPath];
    setSelectedRefs(nextRefs);

    const member = project.cast?.[profileId];
    const allMemberSheets = new Set([
      ...(member?.sheet_paths ?? []),
      ...Object.values(member?.variant_sheets ?? {}).flat(),
    ]);
    const stillHasMember = nextRefs.some((p) => allMemberSheets.has(p));
    setSelectedCastIds((prev) => {
      const cleaned = prev.filter((id) => id !== profileId);
      return stillHasMember ? [...cleaned, profileId] : cleaned;
    });
  };

  const toggleLocationRef = (locId: string, platePath: string | null) => {
    if (selectedLocationId === locId) {
      setSelectedLocationId(null);
      if (platePath) {
        setSelectedRefs((prev) => prev.filter((p) => p !== platePath));
      }
      return;
    }
    const prevLoc = selectedLocationId ? project.locations?.[selectedLocationId] : null;
    const prevPlates = new Set(prevLoc?.sheet_paths ?? []);
    setSelectedLocationId(locId);
    setSelectedRefs((prev) => {
      const withoutOld = prev.filter((p) => !prevPlates.has(p));
      if (platePath && !withoutOld.includes(platePath)) {
        return [...withoutOld, platePath];
      }
      return withoutOld;
    });
  };

  const commitRefPatch = async () => {
    await onSaveSlot(pageNumber, slot.slot_id, {
      reference_images: selectedRefs,
      character_profile_ids: selectedCastIds,
      location_id: selectedLocationId,
      engine_id: engineId === defaultImageEngineId ? null : engineId,
      model: modelOverride.trim() || null,
    });
  };

  const handleOneClickReroll = async (saveRefsFirst: boolean, overrideLocked = false) => {
    if (isLocked && !overrideLocked) {
      setLockConfirm(saveRefsFirst ? "save_reroll" : "reroll");
      return;
    }
    setLockConfirm(null);
    setBusy(saveRefsFirst ? "save_reroll" : "reroll");
    try {
      const normalizedModel = modelOverride.trim() || null;
      const modelChanged = normalizedModel !== (slot.model ?? null);
      if (saveRefsFirst) {
        await commitRefPatch();
      } else if (modelChanged) {
        await onSaveSlot(pageNumber, slot.slot_id, { model: normalizedModel });
      }
      const freshSeed = Math.floor(Math.random() * 2147483640) + 1;
      await onRenderSlot(pageNumber, slot.slot_id, {
        engineId: engineId || null,
        seed: freshSeed,
        overrideLocked,
      });
    } finally {
      setBusy(null);
    }
  };

  const handleSaveRefsOnly = async () => {
    setBusy("save");
    try {
      await commitRefPatch();
    } finally {
      setBusy(null);
    }
  };

  return (
    <aside
      data-testid="panel-quick-drawer"
      aria-label={`Quick Redraw and Reference Swap for ${slot.slot_id.toUpperCase()}`}
      className="fixed inset-y-0 right-0 z-40 w-full max-w-sm bg-[#12141A]/98 backdrop-blur-md border-l border-white/[0.1] shadow-2xl flex flex-col overscroll-contain"
    >
      {/* Header */}
      <div className="px-3.5 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <span className="px-2 py-0.5 rounded bg-[#E5484D]/20 border border-[#E5484D]/50 text-[11px] font-mono font-bold text-[#E5484D]">
            P{pageNumber} · {slot.slot_id.toUpperCase()}
          </span>
          <h2 className="text-xs font-semibold text-[#E6E8EC] truncate">
            Quick Redraw &amp; Refs
          </h2>
          {isLocked && (
            <span className="px-1.5 py-0.5 rounded bg-[#E5484D] text-[9px] font-bold text-white flex items-center gap-0.5">
              <Lock className="w-2.5 h-2.5" />
              LOCKED
            </span>
          )}
        </div>
        <button
          type="button"
          data-testid="quick-drawer-close-btn"
          onClick={onClose}
          aria-label="Close Quick Reroll Drawer"
          className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-4 overscroll-contain">
        {/* Lock Guard Inline Confirm */}
        {lockConfirm && (
          <div
            data-testid="quick-drawer-lock-confirm"
            className="p-2.5 rounded-xl bg-[#E5484D]/15 border border-[#E5484D]/60 space-y-2 text-xs"
          >
            <p className="text-[#E6E8EC]">
              Panel {slot.slot_id.toUpperCase()} is Locked/Approved. Override lock to reroll?
            </p>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="quick-drawer-lock-confirm-btn"
                onClick={() => void handleOneClickReroll(lockConfirm === "save_reroll", true)}
                className="min-h-[40px] px-3 rounded-lg bg-[#E5484D] text-white font-semibold cursor-pointer"
              >
                Confirm Reroll
              </button>
              <button
                type="button"
                onClick={() => setLockConfirm(null)}
                className="min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-[#E6E8EC] cursor-pointer"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Primary One-Click Actions */}
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            data-testid="quick-reroll-btn"
            disabled={Boolean(busy) || Boolean(progress)}
            onClick={() => void handleOneClickReroll(false, false)}
            className="min-h-[44px] px-3 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-50 text-white text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Dices className="w-4 h-4" />
            <span>{busy === "reroll" || progress ? "Rerolling..." : "1-Click Reroll"}</span>
          </button>
          <button
            type="button"
            data-testid="quick-save-reroll-btn"
            disabled={Boolean(busy) || Boolean(progress)}
            onClick={() => void handleOneClickReroll(true, false)}
            className="min-h-[44px] px-3 rounded-xl bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 disabled:opacity-50 border border-[#00CEC9]/50 text-[#00CEC9] text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>{busy === "save_reroll" ? "Saving..." : "Save Refs & Reroll"}</span>
          </button>
        </div>

        {/* Mode Shortcuts */}
        <div className="grid grid-cols-3 gap-1.5">
          <button
            type="button"
            data-testid="quick-jump-letter-btn"
            onClick={() => {
              onSwitchMode("letter");
              onClose();
            }}
            className="min-h-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer"
          >
            <Type className="w-3.5 h-3.5 text-[#00CEC9]" />
            <span>Letter</span>
          </button>
          <button
            type="button"
            data-testid="quick-jump-mask-btn"
            onClick={() => {
              onSwitchMode("mask");
              onClose();
            }}
            className="min-h-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer"
          >
            <Brush className="w-3.5 h-3.5 text-[#E5484D]" />
            <span>Inpaint</span>
          </button>
          <button
            type="button"
            data-testid="quick-jump-inspector-btn"
            onClick={() => {
              onClose();
              onOpenFullInspector();
            }}
            className="min-h-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer"
          >
            <SlidersHorizontal className="w-3.5 h-3.5 text-[#8C93A3]" />
            <span>Full Panel</span>
          </button>
        </div>

        {/* Engine & Model Quick Override */}
        <section className="p-3 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-[#E5484D]" />
              Engine &amp; Model
            </span>
            {maxRefs !== null && (
              <span
                data-testid="quick-ref-budget-badge"
                className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${
                  selectedRefs.length > maxRefs
                    ? "bg-amber-500/20 border-amber-400/50 text-amber-200"
                    : "bg-[#12141A] border-white/[0.1] text-[#00CEC9]"
                }`}
              >
                {selectedRefs.length} / {maxRefs} refs
              </span>
            )}
          </div>
          <select
            data-testid="quick-engine-select"
            aria-label="Quick reroll image engine"
            value={engineId}
            onChange={(e) => {
              const nextEngine = e.target.value;
              setEngineId(nextEngine);
              setModelOverride("");
            }}
            className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
          >
            {imageEngines.map((eng) => (
              <option key={eng.id} value={eng.id}>
                {eng.name}
              </option>
            ))}
          </select>
          {selectableModels.length > 0 && engineId !== "blueprint-local" && (
            <select
              data-testid="quick-model-select"
              aria-label="Quick reroll image model"
              value={modelOverride}
              onChange={(e) => setModelOverride(e.target.value)}
              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
            >
              <option value="">Engine Default Model</option>
              {selectableModels.map((m) => (
                <option key={m.file} value={m.file}>
                  {m.name || shortModelLabel(m.file)}
                </option>
              ))}
            </select>
          )}
        </section>

        {/* Visual Reference-Swap Picker */}
        <section data-testid="quick-ref-picker" className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3] flex items-center gap-1.5">
              <Users className="w-3.5 h-3.5 text-[#E5484D]" />
              Character &amp; Location References ({selectedRefs.length})
            </h3>
            <button
              type="button"
              data-testid="quick-save-refs-btn"
              disabled={Boolean(busy)}
              onClick={() => void handleSaveRefsOnly()}
              className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[11px] font-medium text-[#E6E8EC] cursor-pointer"
            >
              {busy === "save" ? "Saving..." : "Save Refs"}
            </button>
          </div>

          {castEntries.length === 0 && locationEntries.length === 0 ? (
            <p className="text-[11px] text-[#8C93A3] bg-[#181B22] border border-white/[0.06] rounded-xl p-3">
              No character sheets or location references yet. Generate character sheets in Characters &amp; Looks to swap references here.
            </p>
          ) : (
            <div className="space-y-2.5">
              {castEntries.map((member) => {
                const allSheets = Array.from(
                  new Set([
                    ...(member.sheet_paths ?? []),
                    ...Object.values(member.variant_sheets ?? {}).flat(),
                  ])
                );
                if (allSheets.length === 0) return null;
                return (
                  <div
                    key={member.id}
                    className="p-2.5 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-1.5"
                  >
                    <div className="text-[11px] font-semibold text-[#E6E8EC] flex items-center justify-between">
                      <span>{member.name}</span>
                      <span className="text-[10px] font-mono text-[#8C93A3]">
                        {allSheets.length} sheet(s)
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {allSheets.map((sPath, idx) => {
                        const active = selectedRefs.includes(sPath);
                        return (
                          <button
                            key={sPath}
                            type="button"
                            data-testid={`quick-ref-cast-${member.id}-${idx}`}
                            aria-pressed={active}
                            onClick={() => toggleCastSheetRef(member.id, sPath)}
                            className={`relative aspect-square rounded-lg overflow-hidden border-2 transition-all cursor-pointer ${
                              active
                                ? "border-[#00CEC9] ring-2 ring-[#00CEC9]/35"
                                : "border-white/[0.08] opacity-75 hover:opacity-100"
                            }`}
                          >
                            <img
                              src={projectFileUrl(slug, sPath, cacheBust)}
                              alt={`${member.name} sheet ${idx + 1}`}
                              className="w-full h-full object-cover object-top"
                            />
                            {active && (
                              <span className="absolute top-1 right-1 w-5 h-5 rounded-full bg-[#00CEC9] text-[#0B0C0F] flex items-center justify-center shadow">
                                <Check className="w-3 h-3 stroke-[3]" />
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}

              {locationEntries.length > 0 && (
                <div className="p-2.5 rounded-xl bg-[#181B22] border border-white/[0.08] space-y-1.5">
                  <div className="text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1">
                    <MapPin className="w-3.5 h-3.5 text-amber-300" />
                    <span>Location Plates</span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {locationEntries.map((loc) => {
                      const plate = loc.sheet_paths?.[0] ?? null;
                      const active = selectedLocationId === loc.id;
                      return (
                        <button
                          key={loc.id}
                          type="button"
                          data-testid={`quick-ref-loc-${loc.id}`}
                          aria-pressed={active}
                          onClick={() => toggleLocationRef(loc.id, plate)}
                          className={`p-1.5 rounded-lg border text-left transition-colors cursor-pointer space-y-1 ${
                            active
                              ? "bg-amber-500/15 border-amber-400 text-[#E6E8EC]"
                              : "bg-[#12141A] border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC]"
                          }`}
                        >
                          {plate ? (
                            <img
                              src={projectFileUrl(slug, plate, cacheBust)}
                              alt={loc.name}
                              className="w-full h-16 object-cover rounded"
                            />
                          ) : (
                            <div className="w-full h-16 rounded bg-[#181B22] flex items-center justify-center">
                              <ImageIcon className="w-4 h-4 text-[#8C93A3]" />
                            </div>
                          )}
                          <div className="text-[10px] font-semibold truncate">{loc.name}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Take Filmstrip Switcher */}
        <section data-testid="quick-take-strip" className="space-y-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8C93A3] flex items-center gap-1.5">
            <Film className="w-3.5 h-3.5 text-[#00CEC9]" />
            Takes ({slot.renders.length})
          </h3>
          {slot.renders.length === 0 ? (
            <p className="text-[11px] text-[#8C93A3]">
              No renders yet. Tap 1-Click Reroll above to generate take #1.
            </p>
          ) : (
            <div className="grid grid-cols-3 gap-2">
              {slot.renders
                .slice()
                .reverse()
                .map((render, revIdx) => {
                  const takeNum = slot.renders.length - revIdx;
                  const isActive =
                    render.render_id === slot.active_render_id ||
                    (!slot.active_render_id && revIdx === 0);
                  const qa = render.qa_report;
                  const qaPass = isQaPassed(qa);
                  const vlm = isVlmAudited(qa);
                  return (
                    <button
                      key={render.render_id}
                      type="button"
                      data-testid={`quick-take-${render.render_id}`}
                      disabled={busy === "take" || !onSelectTake}
                      onClick={async () => {
                        if (!onSelectTake || isActive) return;
                        setBusy("take");
                        try {
                          await onSelectTake(pageNumber, slot.slot_id, render.render_id);
                        } finally {
                          setBusy(null);
                        }
                      }}
                      className={`relative rounded-lg overflow-hidden border-2 text-left cursor-pointer ${
                        isActive
                          ? "border-[#E5484D] ring-2 ring-[#E5484D]/35"
                          : "border-white/[0.1] hover:border-white/[0.3]"
                      }`}
                    >
                      <img
                        src={projectFileUrl(slug, render.image_path, cacheBust)}
                        alt={`Take ${takeNum}`}
                        className="w-full aspect-[3/4] object-cover"
                      />
                      <div className="absolute inset-x-0 bottom-0 px-1.5 py-1 bg-black/80 flex items-center justify-between text-[9px] font-mono">
                        <span className="text-white font-bold">#{takeNum}</span>
                        {qa && (
                          <span
                            className={
                              vlm
                                ? qaPass
                                  ? "text-emerald-300"
                                  : "text-[#E5484D]"
                                : "text-slate-300"
                            }
                          >
                            {qa.score}
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
}

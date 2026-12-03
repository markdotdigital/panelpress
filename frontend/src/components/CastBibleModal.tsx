import { useEffect, useState } from "react";
import { Plus, Save, Sparkles, Trash2, Users, X } from "lucide-react";
import type {
  CastMember,
  EngineEntry,
  EngineModelEntry,
  ProjectState,
} from "../types/api";
import { fetchEngineModels, projectFileUrl } from "../api/client";
import { filterCompatibleLoras, filterImageCheckpoints } from "../utils/slice3";

export interface CastSheetGenerationOpts {
  engineId?: string | null;
  model?: string | null;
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
  onGenerateMissingSheets?: (opts?: CastSheetGenerationOpts) => Promise<void>;
  onRemoveCastSheet: (profileId: string, imagePath: string) => Promise<void>;
}

function emptyCastDraft(): {
  id: string;
  name: string;
  canonical_hair_lock: string;
  default_wardrobe: string;
  accessories: string;
  negative_hair_bans: string;
} {
  return {
    id: "",
    name: "",
    canonical_hair_lock: "",
    default_wardrobe: "",
    accessories: "",
    negative_hair_bans: "",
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
  onGenerateMissingSheets,
  onRemoveCastSheet,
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
  const [selectedEngineId, setSelectedEngineId] = useState<string>("");
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [engineModels, setEngineModels] = useState<EngineModelEntry[]>([]);
  const [lightboxSheet, setLightboxSheet] = useState<{
    url: string;
    name: string;
    path: string;
  } | null>(null);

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
    if (open && !dirty) {
      setDraftCast(structuredClone(project.cast));
    }
  }, [open, project.cast, dirty]);

  useEffect(() => {
    if (open) {
      setError(null);
      setDraftCast(structuredClone(project.cast));
      setDirty(false);
    }
  }, [open, project.slug]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!open) return null;

  const members = Object.values(draftCast);
  const missingSheetCount = Object.values(project.cast).filter(
    (m) => (m.sheet_paths ?? []).length === 0
  ).length;
  const imageEngines = engines.filter(
    (e) => e.enabled && (e.role === "image" || e.role === "both")
  );
  const filteredModels = filterImageCheckpoints(engineModels);
  const activeProjectEngine = engines.find(
    (e) => e.id === project.default_image_engine_id
  );
  const compatibleCastLoras = filterCompatibleLoras(
    installedLoras,
    selectedModel || activeProjectEngine?.default_model || activeProjectEngine?.last_probe?.active_model
  );
  const sheetOpts: CastSheetGenerationOpts = {
    engineId: selectedEngineId || null,
    model: selectedModel || null,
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
      await onSaveCast(draftCast);
      setDirty(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save Cast Bible");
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
      setError(`Cast id '${rawId}' already exists.`);
      return;
    }
    const member: CastMember = {
      id: rawId,
      name: cleanName,
      canonical_hair_lock: newForm.canonical_hair_lock.trim(),
      default_wardrobe: newForm.default_wardrobe.trim(),
      accessories: newForm.accessories.trim(),
      negative_hair_bans: newForm.negative_hair_bans
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
      lora_name: null,
      lora_strength: 0.75,
      sheet_paths: [],
      variant_sheets: {},
    };
    const nextCast = { ...draftCast, [rawId]: member };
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
    const nextCast = { ...draftCast };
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
      aria-label="Cast Bible"
    >
      <div className="w-full sm:max-w-2xl bg-[#12141A] border border-white/[0.08] rounded-t-2xl sm:rounded-2xl shadow-2xl max-h-[90dvh] flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 flex-wrap shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Users className="w-4 h-4 text-[#E5484D] shrink-0" />
            <h2 className="text-sm font-semibold text-[#E6E8EC] truncate">
              Cast Bible ({members.length})
            </h2>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {onGenerateMissingSheets && missingSheetCount > 0 && (
              <button
                type="button"
                data-testid="cast-modal-gen-missing"
                disabled={batchBusy || Boolean(busyProfileId)}
                onClick={async () => {
                  setBatchBusy(true);
                  try {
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
              aria-label="Close Cast Bible"
              className="min-h-[38px] min-w-[38px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 overflow-y-auto space-y-3">
          {imageEngines.length > 0 && (
            <div className="p-2.5 rounded-xl bg-[#181B22] border border-white/[0.08] flex flex-wrap items-center gap-2">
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
                className="min-h-[34px] flex-1 min-w-[190px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
              >
                <option value="">
                  Auto (Dedicated Character Sheet model if available)
                </option>
                {imageEngines.map((eng) => (
                  <option key={eng.id} value={eng.id}>
                    {eng.name}
                    {eng.default_model ? ` · ${eng.default_model}` : ""}
                  </option>
                ))}
              </select>
              {selectedEngineId && (
                <select
                  aria-label="Sheet Model"
                  data-testid="cast-sheet-model-select"
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  className="min-h-[34px] flex-1 min-w-[180px] px-2 rounded-lg bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                >
                  <option value="">Auto / Engine Default</option>
                  {filteredModels.map((m) => (
                    <option key={m.file} value={m.file}>
                      {m.name || m.file}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}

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
              <div className="text-xs font-semibold text-[#E6E8EC]">Add Cast Profile</div>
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
              No cast profiles yet. Add one above or ask Director Chat to create the cast.
            </p>
          ) : (
            members.map((member) => {
              const liveMember = project.cast[member.id] ?? member;
              const sheets = liveMember.sheet_paths ?? [];
              const isBusy = busyProfileId === member.id || batchBusy;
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
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        data-testid={`cast-modal-gen-${member.id}`}
                        disabled={isBusy}
                        onClick={async () => {
                          setBusyProfileId(member.id);
                          try {
                            await onGenerateCastSheet(member.id, sheetOpts);
                          } finally {
                            setBusyProfileId(null);
                          }
                        }}
                        className="min-h-[34px] px-2.5 rounded-lg bg-[#12141A] hover:bg-[#1F232C] border border-[#E5484D]/45 text-[11px] font-semibold text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-45"
                      >
                        <Sparkles className="w-3 h-3 text-[#E5484D]" />
                        <span>{busyProfileId === member.id ? "Generating..." : "Gen Sheet"}</span>
                      </button>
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
                        Negative Bans
                      </label>
                      <input
                        type="text"
                        value={(member.negative_hair_bans ?? []).join(", ")}
                        onChange={(e) =>
                          updateMemberField(member.id, {
                            negative_hair_bans: e.target.value
                              .split(",")
                              .map((s) => s.trim())
                              .filter(Boolean),
                          })
                        }
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Identity / Hair Lock
                      </label>
                      <input
                        type="text"
                        value={member.canonical_hair_lock}
                        onChange={(e) =>
                          updateMemberField(member.id, { canonical_hair_lock: e.target.value })
                        }
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                        Default Wardrobe
                      </label>
                      <input
                        type="text"
                        value={member.default_wardrobe}
                        onChange={(e) =>
                          updateMemberField(member.id, { default_wardrobe: e.target.value })
                        }
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
                      />
                    </div>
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
                        className="w-full min-h-[36px] px-2 rounded bg-[#12141A] border border-white/[0.08] text-xs text-[#E6E8EC]"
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
                  </div>
                </div>
              );
            })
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
    </div>
  );
}

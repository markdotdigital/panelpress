import { useEffect, useId, useRef, useState } from "react";
import { Award, Check, Plus, Sparkles, Swords, Trash2, X } from "lucide-react";
import type {
  EngineModelEntry,
  ProjectState,
  ShootoutCandidateResult,
  ShootoutCandidateSpec,
  Slot,
  SlotShootoutResponse,
  StylePresetInfo,
} from "../types/api";
import {
  cancelBackgroundJob,
  fetchJobStatus,
  promoteShootoutWinner,
  runSlotShootout,
} from "../api/client";
import { filterImageCheckpoints } from "../utils/slice3";
import { DEFAULT_STYLE_PRESETS } from "./ProjectModal";

interface StyleShootoutModalProps {
  open: boolean;
  onClose: () => void;
  slug: string;
  pageNumber: number;
  slot: Slot;
  currentStylePreset?: string | null;
  stylePresets?: StylePresetInfo[];
  installedModels?: EngineModelEntry[];
  defaultEngineId?: string | null;
  onPromoted: (project: ProjectState, message: string) => void;
}

interface DraftCandidate {
  id: string;
  label: string;
  style_preset: string;
  model: string;
}

function makeDefaultCandidates(
  currentStyle: string | null | undefined,
  installedModels: EngineModelEntry[]
): DraftCandidate[] {
  const m1 = installedModels[0]?.file ?? "";
  const m2 = installedModels[1]?.file ?? m1;
  const s1 = currentStyle || "stained_glass_gothic";
  const s2 = s1 === "blueprint_cyber_manual" ? "stained_glass_gothic" : "blueprint_cyber_manual";
  return [
    { id: "cand_1", label: "Take A", style_preset: s1, model: m1 },
    { id: "cand_2", label: "Take B", style_preset: s2, model: m2 },
  ];
}

export function StyleShootoutModal({
  open,
  onClose,
  slug,
  pageNumber,
  slot,
  currentStylePreset = null,
  stylePresets,
  installedModels = [],
  defaultEngineId = null,
  onPromoted,
}: StyleShootoutModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const pollSeqRef = useRef(0);
  const presets = stylePresets && stylePresets.length > 0 ? stylePresets : DEFAULT_STYLE_PRESETS;
  const checkpointModels = filterImageCheckpoints(installedModels);

  const [candidates, setCandidates] = useState<DraftCandidate[]>(() =>
    makeDefaultCandidates(currentStylePreset, checkpointModels)
  );
  const [sharedSeedInput, setSharedSeedInput] = useState<string>("");
  const [running, setRunning] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [progressPct, setProgressPct] = useState<number | null>(null);
  const [stageText, setStageText] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SlotShootoutResponse | null>(null);
  const [resultCacheBust, setResultCacheBust] = useState<number>(0);
  const [promotingId, setPromotingId] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      pollSeqRef.current += 1;
      setRunning(false);
      setJobId(null);
    }
    return () => {
      pollSeqRef.current += 1;
    };
  }, [open, slot.slot_id]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open) {
      if (!dlg.open) {
        if (typeof dlg.showModal === "function") {
          dlg.showModal();
        } else {
          dlg.setAttribute("open", "");
        }
      }
    } else if (dlg.open) {
      dlg.close();
    }
  }, [open]);

  // Light-dismiss fallback for browsers without native `closedby="any"` (per Modern Web Guidance)
  useEffect(() => {
    if (!open) return;
    const dlg = dialogRef.current;
    if (!dlg || typeof HTMLDialogElement === "undefined") return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e) && dlg.open) {
        dlg.close();
      }
    };
    dlg.addEventListener("pointerdown", onDown);
    dlg.addEventListener("pointerup", onUp);
    return () => {
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, [open]);

  if (!open) return null;

  const updateCandidate = (id: string, patch: Partial<DraftCandidate>) => {
    setCandidates((prev) => prev.map((c) => (c.id === id ? { ...c, ...patch } : c)));
  };

  const addCandidate = () => {
    if (candidates.length >= 4) return;
    const idx = candidates.length;
    const presetPick = presets[idx % presets.length]?.id ?? "color_shonen";
    const modelPick = checkpointModels[idx % Math.max(1, checkpointModels.length)]?.file ?? "";
    setCandidates((prev) => [
      ...prev,
      {
        id: `cand_${Date.now()}_${idx}`,
        label: `Take ${String.fromCharCode(65 + idx)}`,
        style_preset: presetPick,
        model: modelPick,
      },
    ]);
  };

  const removeCandidate = (id: string) => {
    if (candidates.length <= 2) return;
    setCandidates((prev) => prev.filter((c) => c.id !== id));
  };

  const handleRunShootout = async () => {
    setRunning(true);
    setError(null);
    const mySeq = ++pollSeqRef.current;
    setResult(null);
    setProgressPct(0);
    setStageText("Launching A/B Style & Model Shootout...");
    try {
      const specs: ShootoutCandidateSpec[] = candidates.map((c) => ({
        label: c.label.trim() || undefined,
        style_preset: c.style_preset || null,
        model: c.model || null,
        engine_id: defaultEngineId || null,
      }));
      const parsedSeed = sharedSeedInput.trim() ? Number.parseInt(sharedSeedInput.trim(), 10) : null;
      const resp = await runSlotShootout(slug, slot.slot_id, {
        page_number: pageNumber,
        candidates: specs,
        shared_seed: Number.isFinite(parsedSeed) && (parsedSeed ?? -1) >= 0 ? parsedSeed : null,
        run_qa: true,
        override_locked: false,
        async_mode: true,
      });

      if (pollSeqRef.current !== mySeq) return;
      if (Array.isArray(resp.candidates)) {
        setResultCacheBust(Date.now());
        setResult(resp as SlotShootoutResponse);
        setProgressPct(100);
        setStageText("Shootout complete");
      } else if ((resp as unknown as { approval_needed?: boolean; reason?: string }).approval_needed) {
        setError(
          (resp as unknown as { reason?: string }).reason ||
            "Protected engine requires human approval before running A/B Shootout."
        );
      } else if (resp.job_id) {
        const jid = resp.job_id;
        setJobId(jid);
        while (pollSeqRef.current === mySeq) {
          const st = await fetchJobStatus<SlotShootoutResponse>(jid);
          if (pollSeqRef.current !== mySeq) break;
          if (typeof st.progress_pct === "number") {
            setProgressPct(st.progress_pct);
          }
          setStageText(st.detail || st.stage || "Rendering candidates...");
          if (st.status === "completed") {
            if (st.result) {
              setProgressPct(100);
              setResultCacheBust(Date.now());
              setResult(st.result);
            } else {
              setError("Shootout completed without candidate results.");
            }
            break;
          }
          if (st.status === "approval_needed" || st.approval_needed) {
            setError(
              st.error ||
                "Protected engine requires human approval in Engine Manager before running A/B Shootout."
            );
            break;
          }
          if (st.status === "cancelled") {
            setError("Shootout cancelled.");
            break;
          }
          if (st.status === "failed" || st.status !== "running") {
            throw new Error(st.error || `Shootout stopped (${st.status})`);
          }
          await new Promise((r) => window.setTimeout(r, 650));
        }
      }
    } catch (err) {
      if (pollSeqRef.current === mySeq) {
        setError(err instanceof Error ? err.message : "A/B Shootout failed");
      }
    } finally {
      if (pollSeqRef.current === mySeq) {
        setRunning(false);
        setJobId(null);
      }
    }
  };

  const handlePromote = async (
    cand: ShootoutCandidateResult,
    applyStyleToProject: boolean
  ) => {
    if (!cand.render_id) return;
    setPromotingId(`${cand.render_id}:${applyStyleToProject ? "style" : "take"}`);
    setError(null);
    try {
      const res = await promoteShootoutWinner(slug, slot.slot_id, {
        render_id: cand.render_id,
        page_number: pageNumber,
        apply_style_to_project: applyStyleToProject,
        pin_model_to_slot: Boolean(cand.model),
      });
      const summary = applyStyleToProject && res.applied_style_preset
        ? `Promoted ${cand.label} & applied style ${res.applied_style_preset}`
        : `Promoted ${cand.label} to active panel render`;
      onPromoted(res.project, summary);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to promote winner");
    } finally {
      setPromotingId(null);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-labelledby={titleId}
      data-testid="style-shootout-modal"
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = "";
        onClose();
      }}
      className="m-auto w-[min(96vw,980px)] max-h-[90vh] rounded-2xl bg-[#12141A] border border-white/[0.12] text-[#E6E8EC] p-0 shadow-2xl overflow-hidden"
    >
      <div className="flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-white/[0.08] bg-[#0F1117]">
          <div className="flex items-center gap-2 min-w-0">
            <Swords className="w-4 h-4 text-[#E5484D] shrink-0" aria-hidden="true" />
            <h1 id={titleId} className="text-sm font-semibold text-[#E6E8EC] truncate">
              A/B Style &amp; Model Shootout Lab · Page {pageNumber} {slot.slot_id.toUpperCase()}
            </h1>
          </div>
          <button
            type="button"
            data-testid="shootout-close-btn"
            aria-label="Close A/B Style Shootout Lab"
            onClick={() => onClose()}
            className="w-8 h-8 rounded-lg bg-[#181B22] hover:bg-[#222631] border border-white/[0.08] flex items-center justify-center text-[#A6ADBC] hover:text-[#E6E8EC] cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="p-4 overflow-y-auto space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#A6ADBC]">
            <span>
              Compare 2–4 styles or checkpoints side-by-side using the same panel prompt &amp; seed without changing project style until you promote a winner.
            </span>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 text-[11px]">
                <span className="text-[#8C93A3]">Shared Seed</span>
                <input
                  type="text"
                  inputMode="numeric"
                  data-testid="shootout-shared-seed"
                  placeholder="Random"
                  value={sharedSeedInput}
                  onChange={(e) => setSharedSeedInput(e.target.value)}
                  className="w-24 px-2 py-1 rounded bg-[#0B0C0F] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                />
              </label>
              {candidates.length < 4 && (
                <button
                  type="button"
                  data-testid="shootout-add-candidate"
                  disabled={running}
                  onClick={addCandidate}
                  className="min-h-[30px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#222631] border border-white/[0.08] text-[11px] font-medium text-[#E6E8EC] flex items-center gap-1 cursor-pointer disabled:opacity-45"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Add Take</span>
                </button>
              )}
            </div>
          </div>

          {/* Candidate Config Rows */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {candidates.map((cand, idx) => (
              <div
                key={cand.id}
                data-testid={`shootout-candidate-row-${idx}`}
                className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <input
                    type="text"
                    aria-label={`Candidate ${idx + 1} label`}
                    value={cand.label}
                    onChange={(e) => updateCandidate(cand.id, { label: e.target.value })}
                    className="flex-1 min-w-0 px-2 py-1 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs font-semibold text-[#E6E8EC]"
                  />
                  {candidates.length > 2 && (
                    <button
                      type="button"
                      aria-label={`Remove candidate ${idx + 1}`}
                      disabled={running}
                      onClick={() => removeCandidate(cand.id)}
                      className="p-1.5 rounded bg-[#0B0C0F] hover:bg-[#E5484D]/20 text-[#8C93A3] hover:text-[#E5484D] cursor-pointer disabled:opacity-45"
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  )}
                </div>
                <div className="grid grid-cols-1 gap-1.5">
                  <label className="text-[10px] text-[#8C93A3] space-y-0.5 block">
                    <span>Style Preset</span>
                    <select
                      data-testid={`shootout-style-select-${idx}`}
                      value={cand.style_preset}
                      onChange={(e) => updateCandidate(cand.id, { style_preset: e.target.value })}
                      className="w-full px-2 py-1.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      <option value="">Keep Current Slot Style</option>
                      {presets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="text-[10px] text-[#8C93A3] space-y-0.5 block">
                    <span>Checkpoint Model</span>
                    <select
                      data-testid={`shootout-model-select-${idx}`}
                      value={cand.model}
                      onChange={(e) => updateCandidate(cand.id, { model: e.target.value })}
                      className="w-full px-2 py-1.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[11px] text-[#E6E8EC]"
                    >
                      <option value="">Engine Default</option>
                      {checkpointModels.map((m) => (
                        <option key={m.file} value={m.file}>
                          {m.name} ({m.file})
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              </div>
            ))}
          </div>

          {/* Run / Cancel Row */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="shootout-run-btn"
              disabled={running}
              autoFocus
              onClick={() => void handleRunShootout()}
              className="flex-1 min-h-[40px] px-4 rounded-xl bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
            >
              <Sparkles className="w-4 h-4" aria-hidden="true" />
              <span>
                {running
                  ? `Running Shootout (${candidates.length} takes)...`
                  : `Run ${candidates.length}-Way A/B Shootout`}
              </span>
            </button>
            {running && jobId && (
              <button
                type="button"
                data-testid="shootout-cancel-btn"
                onClick={() => void cancelBackgroundJob(jobId)}
                className="min-h-[40px] px-3 rounded-xl bg-[#181B22] hover:bg-[#222631] border border-white/[0.12] text-xs font-medium text-[#E6E8EC] cursor-pointer"
              >
                Cancel
              </button>
            )}
          </div>

          {running && (
            <div className="space-y-1.5" role="status" aria-live="polite" data-testid="shootout-progress">
              <progress
                className="studio-progress w-full h-2.5"
                aria-label="A/B Shootout render progress"
                max={100}
                value={progressPct !== null && progressPct > 0 ? progressPct : undefined}
              />
              <div className="flex items-center justify-between text-[11px] text-[#A6ADBC]">
                <span>{stageText}</span>
                {progressPct !== null && <span className="font-mono">{Math.round(progressPct)}%</span>}
              </div>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 px-3 py-2 text-xs text-[#FFB3B6]"
            >
              {error}
            </div>
          )}

          {/* Side-by-side comparison grid */}
          {result && (
            <div className="space-y-2.5" data-testid="shootout-results-grid">
              <div className="flex items-center justify-between text-xs text-[#A6ADBC]">
                <span className="font-semibold text-[#E6E8EC]">
                  Shootout Results · Shared Seed <span className="font-mono">{result.shared_seed}</span>
                </span>
                <span className="font-mono text-[11px]">
                  {result.succeeded_count}/{result.candidate_count} rendered
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {result.candidates.map((cand) => {
                  const isRec =
                    Boolean(cand.render_id) &&
                    cand.render_id === result.recommended_winner_render_id;
                  return (
                    <div
                      key={`${cand.index}-${cand.render_id ?? "err"}`}
                      data-testid={`shootout-result-card-${cand.index}`}
                      className={`rounded-xl border overflow-hidden flex flex-col bg-[#0B0C0F] ${
                        isRec
                          ? "border-emerald-400/70 ring-1 ring-emerald-400/40"
                          : "border-white/[0.10]"
                      }`}
                    >
                      <div className="relative bg-black/60 aspect-[4/3] flex items-center justify-center overflow-hidden">
                        {cand.image_url ? (
                          <img
                            src={`${cand.image_url}?t=${resultCacheBust || 1}`}
                            alt={cand.label}
                            className="w-full h-full object-contain"
                          />
                        ) : (
                          <span className="text-xs text-[#E5484D] px-3 text-center">
                            {cand.error || "Render failed"}
                          </span>
                        )}
                        {isRec && (
                          <span className="absolute top-2 left-2 px-2 py-0.5 rounded-full bg-emerald-500/90 text-[#07150F] text-[10px] font-bold flex items-center gap-1">
                            <Award className="w-3 h-3" aria-hidden="true" />
                            <span>Recommended</span>
                          </span>
                        )}
                      </div>
                      <div className="p-3 space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-[#E6E8EC] truncate">
                              {cand.label}
                            </div>
                            <div className="text-[10px] font-mono text-[#8C93A3] truncate">
                              {cand.model || "default"} · {cand.latency_s.toFixed(1)}s
                            </div>
                          </div>
                          {typeof cand.qa_score === "number" && (
                            <span
                              className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                                cand.qa_passed !== false
                                  ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/40"
                                  : "bg-amber-500/20 text-amber-200 border border-amber-400/40"
                              }`}
                            >
                              QA {cand.qa_score}
                            </span>
                          )}
                        </div>
                        {cand.ocr_baked_text_detected && (
                          <div className="text-[10px] text-amber-300">
                            ⚠️ Tiiny OCR detected baked panel text
                          </div>
                        )}
                        {cand.ok && cand.render_id && (
                          <div className="flex flex-wrap gap-1.5 pt-1">
                            <button
                              type="button"
                              data-testid={`shootout-promote-btn-${cand.index}`}
                              disabled={promotingId !== null}
                              onClick={() => void handlePromote(cand, false)}
                              className="flex-1 min-h-[32px] px-2.5 rounded-lg bg-[#00CEC9]/20 hover:bg-[#00CEC9]/35 border border-[#00CEC9]/50 text-[11px] font-semibold text-[#E6E8EC] flex items-center justify-center gap-1 cursor-pointer disabled:opacity-45"
                            >
                              <Check className="w-3.5 h-3.5 text-[#00CEC9]" aria-hidden="true" />
                              <span>Promote Take</span>
                            </button>
                            {cand.style_preset && (
                              <button
                                type="button"
                                data-testid={`shootout-promote-style-btn-${cand.index}`}
                                disabled={promotingId !== null}
                                onClick={() => void handlePromote(cand, true)}
                                className="flex-1 min-h-[32px] px-2.5 rounded-lg bg-[#E5484D]/20 hover:bg-[#E5484D]/35 border border-[#E5484D]/55 text-[11px] font-semibold text-[#E6E8EC] cursor-pointer disabled:opacity-45"
                              >
                                Promote + Apply Style
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </dialog>
  );
}

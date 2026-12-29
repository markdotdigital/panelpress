import { useEffect, useId, useRef, useState } from "react";
import { Clapperboard, Eye, Sparkles, Wand2, X } from "lucide-react";
import type {
  KomaTemplateMeta,
  ProjectState,
  StoryboardPreviewPage,
  StylePresetInfo,
} from "../types/api";
import { buildStoryboard, listStylePresets } from "../api/client";
import { TemplateMiniPreview } from "./TemplateMiniPreview";

const SAMPLE_SCRIPT = `SCENE 1: Rooftop Meridian [pacing: anamorphic]
- Wide twilight skyline of brass spires and glowing fog | CAPTION: Midnight over Meridian Tower. [SFX: THUNDER]
- Detective Nora checks a luminous pocket astrolabe | NORA: "Three minutes before the eclipse."
- Shadowy courier leaps across the wet copper roof | COURIER (shout): "You're too late, Inspector!" [SFX: WHOOSH]
- Close-up of Nora's hand gripping the golden key | NORA (whisper): "Not while I hold the cipher."

SCENE 2: The Vault Clash [pacing: radial]
- Vault doors blast open in a halo of gilded dust [SFX: KABOOM]
- Nora dives behind a marble pillar as sparks fly | NORA: "Hold the perimeter!"
- Courier draws a glowing chrono-blade | COURIER: "Hand over the compass!" [SFX: SHING]
- Gears lock across the cathedral ceiling [SFX: CLANK]
- Extreme close-up center impact as key and blade collide in white lightning [SFX: ZZZT]`;

interface StoryboardWizardModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  templates: Record<string, KomaTemplateMeta>;
  stylePresets?: StylePresetInfo[];
  onProjectUpdated: (project: ProjectState) => void;
}

export function StoryboardWizardModal({
  open,
  onClose,
  project,
  templates,
  stylePresets: providedPresets,
  onProjectUpdated,
}: StoryboardWizardModalProps) {
  const [loadedPresets, setLoadedPresets] = useState<StylePresetInfo[]>(providedPresets ?? []);
  const stylePresets = providedPresets && providedPresets.length > 0 ? providedPresets : loadedPresets;

  useEffect(() => {
    if (!open || (providedPresets && providedPresets.length > 0) || loadedPresets.length > 0) return;
    let alive = true;
    void listStylePresets()
      .then((res) => {
        if (alive && Array.isArray(res.presets)) setLoadedPresets(res.presets);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [open, providedPresets, loadedPresets.length]);
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const scriptInputId = useId();
  const styleSelectId = useId();
  const replaceEmptyId = useId();
  const scriptHelpId = useId();

  const [scriptText, setScriptText] = useState(SAMPLE_SCRIPT);
  const [selectedStyle, setSelectedStyle] = useState<string>(project.style_preset ?? "");
  const [replaceEmpty, setReplaceEmpty] = useState(true);
  const [previewPages, setPreviewPages] = useState<StoryboardPreviewPage[]>([]);
  const [busyPreview, setBusyPreview] = useState(false);
  const [busyBuild, setBusyBuild] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    setSelectedStyle(project.style_preset ?? "");
  }, [project.slug, project.style_preset]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === "function") {
        dialog.showModal();
      } else {
        dialog.setAttribute("open", "");
      }
    } else if (!open && dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
      }
    }
  }, [open]);

  const handlePreview = async () => {
    if (!scriptText.trim()) {
      setErrorMsg("Enter at least one scene and beat line to preview your storyboard.");
      return;
    }
    setBusyPreview(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await buildStoryboard(project.slug, {
        script_text: scriptText,
        style_preset: selectedStyle || null,
        replace_existing_empty: replaceEmpty,
        dry_run: true,
      });
      setPreviewPages(res.pages ?? []);
      setStatusMsg(
        `Planned ${res.pages_storyboarded} page${res.pages_storyboarded === 1 ? "" : "s"} with pacing-matched Koma-Wari layouts.`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to preview storyboard");
    } finally {
      setBusyPreview(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!scriptText.trim()) {
      setErrorMsg("Enter at least one scene and beat line before scaffolding pages.");
      return;
    }
    setBusyBuild(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await buildStoryboard(project.slug, {
        script_text: scriptText,
        style_preset: selectedStyle || null,
        replace_existing_empty: replaceEmpty,
        dry_run: false,
      });
      if (res.project) {
        onProjectUpdated(res.project);
      }
      setStatusMsg(`Built ${res.pages_storyboarded} storyboard page(s)!`);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to scaffold storyboard");
    } finally {
      setBusyBuild(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid="storyboard-wizard-modal"
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) {
          onClose();
        }
      }}
      className="m-auto w-[min(920px,calc(100vw-24px))] max-h-[calc(100dvh-32px)] overflow-y-auto rounded-2xl bg-[#12141A] text-[#E6E8EC] border border-white/[0.12] shadow-2xl p-0"
    >
      <header className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 sticky top-0 bg-[#12141A] z-10">
        <div className="flex items-center gap-2 min-w-0">
          <Clapperboard className="w-4 h-4 text-[#00CEC9] shrink-0" aria-hidden="true" />
          <h1 id={titleId} className="text-sm font-semibold truncate">
            Script-to-Storyboard Wizard
          </h1>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close Storyboard Wizard"
          className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
        >
          <X className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      <form onSubmit={(e) => void handleSubmit(e)} className="p-4 space-y-4">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor={scriptInputId} className="text-xs font-semibold text-[#E6E8EC]">
                Scene &amp; Beat Script <span aria-hidden="true">*</span>
              </label>
              <button
                type="button"
                data-testid="storyboard-load-sample-btn"
                onClick={() => {
                  setScriptText(SAMPLE_SCRIPT);
                  setErrorMsg(null);
                }}
                className="min-h-[30px] px-2 rounded-md bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] text-[#00CEC9] flex items-center gap-1 cursor-pointer"
              >
                <Sparkles className="w-3 h-3" aria-hidden="true" />
                <span>Load Sample</span>
              </button>
            </div>
            <textarea
              id={scriptInputId}
              name="script_text"
              data-testid="storyboard-script-textarea"
              autoFocus
              required
              rows={13}
              aria-describedby={scriptHelpId}
              aria-invalid={errorMsg ? "true" : undefined}
              value={scriptText}
              onChange={(e) => {
                setScriptText(e.target.value);
                if (errorMsg) setErrorMsg(null);
              }}
              className="w-full rounded-xl bg-[#0B0C0F] border border-white/[0.12] px-3 py-2.5 text-xs font-mono text-[#E6E8EC] leading-relaxed resize-y focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00CEC9]"
            />
            <p id={scriptHelpId} className="text-[11px] text-[#8C93A3] leading-snug">
              Use <code className="text-[#C5CBD8]">SCENE 1: Title [pacing: action|anamorphic|radial|flashback|quiet]</code>{" "}
              and one beat per line with <code className="text-[#C5CBD8]">| SPEAKER (whisper|shout): &quot;Line&quot;</code>,{" "}
              <code className="text-[#C5CBD8]">| CAPTION: ...</code>, or <code className="text-[#C5CBD8]">[SFX: WHOOSH]</code>.
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              <div className="space-y-1">
                <label htmlFor={styleSelectId} className="block text-xs font-medium text-[#C5CBD8]">
                  Style Preset (optional)
                </label>
                <select
                  id={styleSelectId}
                  name="style_preset"
                  data-testid="storyboard-style-select"
                  value={selectedStyle}
                  onChange={(e) => setSelectedStyle(e.target.value)}
                  className="w-full min-h-[40px] rounded-lg bg-[#181B22] border border-white/[0.1] px-2.5 text-xs text-[#E6E8EC]"
                >
                  <option value="">Keep current project style</option>
                  {stylePresets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end pb-1">
                <label htmlFor={replaceEmptyId} className="flex items-center gap-2 text-xs text-[#C5CBD8] cursor-pointer">
                  <input
                    id={replaceEmptyId}
                    name="replace_existing_empty"
                    type="checkbox"
                    checked={replaceEmpty}
                    onChange={(e) => setReplaceEmpty(e.target.checked)}
                    className="h-4 w-4 accent-[#00CEC9] cursor-pointer"
                  />
                  <span>Reuse empty Page 1</span>
                </label>
              </div>
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold text-[#E6E8EC]">Live Koma-Wari Layout Preview</h2>
              <button
                type="button"
                data-testid="storyboard-preview-btn"
                disabled={busyPreview}
                onClick={() => void handlePreview()}
                className="min-h-[34px] px-3 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/40 text-xs font-medium text-[#00CEC9] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{busyPreview ? "Parsing..." : "Preview Layouts"}</span>
              </button>
            </div>

            {previewPages.length === 0 ? (
              <div className="rounded-xl border border-dashed border-white/[0.12] bg-[#0B0C0F]/60 p-6 text-center space-y-1.5">
                <p className="text-xs text-[#A6ADBC]">
                  Click <strong>Preview Layouts</strong> to inspect auto-selected Koma-Wari templates before writing pages.
                </p>
                <p className="text-[11px] text-[#8C93A3]">
                  Supports all 32 templates including Anamorphic 4-Tier, Radial Impact 5-Panel, Golden Spiral, and Kinetic Shatter.
                </p>
              </div>
            ) : (
              <div
                data-testid="storyboard-preview-grid"
                className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 max-h-[340px] overflow-y-auto pr-1"
              >
                {previewPages.map((pg) => {
                  const tplMeta = templates[pg.template_id];
                  return (
                    <div
                      key={`${pg.page_number}-${pg.template_id}`}
                      data-testid={`storyboard-preview-page-${pg.page_number}`}
                      className="rounded-xl bg-[#181B22] border border-white/[0.08] p-2.5 flex gap-2.5"
                    >
                      <div className="w-16 shrink-0">
                        {tplMeta ? (
                          <TemplateMiniPreview meta={tplMeta} templateId={pg.template_id} active />
                        ) : (
                          <div className="aspect-[1280/1816] rounded bg-[#0B0C0F] border border-white/10" />
                        )}
                      </div>
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="text-[11px] font-semibold text-[#E6E8EC] truncate">
                          Page {pg.page_number}: {pg.scene_header}
                        </div>
                        <div className="text-[10px] font-mono text-[#00CEC9] truncate">
                          {pg.template_id}
                        </div>
                        <div className="text-[10px] text-[#8C93A3]">
                          {pg.slot_count} beat{pg.slot_count === 1 ? "" : "s"}
                          {pg.template_slot_capacity ? ` / ${pg.template_slot_capacity} slots` : ""}
                        </div>
                        {pg.beats && pg.beats.length > 0 && (
                          <ul className="space-y-0.5 pt-0.5">
                            {pg.beats.slice(0, 3).map((b, bIdx) => {
                              const firstBal = b.balloons?.[0];
                              const linePreview = b.dialogue
                                ? `${b.speaker || "Hero"}: "${b.dialogue}"`
                                : firstBal?.text
                                  ? `${firstBal.speaker || b.speaker || "Hero"}: "${firstBal.text}"`
                                  : b.description;
                              return (
                                <li key={bIdx} className="text-[10px] text-[#A6ADBC] truncate">
                                  {bIdx + 1}. {linePreview}
                                </li>
                              );
                            })}
                          </ul>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {errorMsg && (
          <div
            role="alert"
            data-testid="storyboard-error"
            className="rounded-xl bg-[#E5484D]/15 border border-[#E5484D]/45 px-3 py-2 text-xs text-rose-200"
          >
            {errorMsg}
          </div>
        )}
        {statusMsg && !errorMsg && (
          <div
            role="status"
            aria-live="polite"
            data-testid="storyboard-status"
            className="rounded-xl bg-emerald-500/15 border border-emerald-400/40 px-3 py-2 text-xs text-emerald-200"
          >
            {statusMsg}
          </div>
        )}

        <footer className="pt-2 border-t border-white/[0.08] flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="min-h-[40px] px-3.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs font-medium text-[#C5CBD8] cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="submit"
            data-testid="storyboard-build-submit-btn"
            disabled={busyBuild}
            className="min-h-[40px] px-4 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            <Wand2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{busyBuild ? "Scaffolding Pages..." : "Build Storyboard Pages"}</span>
          </button>
        </footer>
      </form>
    </dialog>
  );
}

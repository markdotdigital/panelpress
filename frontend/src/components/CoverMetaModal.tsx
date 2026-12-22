import { useEffect, useState } from "react";
import { Plus, Trash2, X } from "lucide-react";
import type { CoverMeta, DossierField } from "../types/api";

interface CoverMetaModalProps {
  open: boolean;
  coverRole: "front" | "back" | null;
  coverMeta: CoverMeta | null;
  projectTitle: string;
  projectIssue: string;
  onClose: () => void;
  onSave: (meta: Partial<CoverMeta>) => Promise<void>;
}

const DEFAULT_META: CoverMeta = {
  cover_title: "",
  cover_subtitle: "",
  issue_badge: "ISSUE #01",
  tagline: "",
  credits: "PANELPRESS STUDIO  •  B5 TANKOBON EDITION",
  synopsis: "",
  dossier_subject: "ARCHIVE DOSSIER // PRODUCTION FILE",
  dossier_fields: [
    { label: "EDITION", value: "B5 TANKOBON PRINT MASTER" },
    { label: "FORMAT", value: "300 DPI FULL COLOR" },
  ],
  colophon: "PANELPRESS TANKOBON PRESS  •  300 DPI PRINT EDITION",
  barcode_code: "978-4-08-882026-1",
  accent_color: "#E5484D",
  hide_inset: false,
};

export function CoverMetaModal({
  open,
  coverRole,
  coverMeta,
  projectTitle,
  projectIssue,
  onClose,
  onSave,
}: CoverMetaModalProps) {
  const [form, setForm] = useState<CoverMeta>(DEFAULT_META);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setForm({
        ...DEFAULT_META,
        cover_title: projectTitle,
        issue_badge: projectIssue,
        ...(coverMeta ?? {}),
        dossier_fields:
          coverMeta?.dossier_fields?.length
            ? coverMeta.dossier_fields
            : DEFAULT_META.dossier_fields,
      });
      setError(null);
    }
  }, [open, coverMeta, projectTitle, projectIssue]);

  if (!open) return null;

  const updateField = <K extends keyof CoverMeta>(key: K, val: CoverMeta[K]) => {
    setForm((prev) => ({ ...prev, [key]: val }));
  };

  const updateDossierRow = (idx: number, patch: Partial<DossierField>) => {
    setForm((prev) => ({
      ...prev,
      dossier_fields: prev.dossier_fields.map((row, i) =>
        i === idx ? { ...row, ...patch } : row
      ),
    }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await onSave(form);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save cover metadata");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-end sm:items-center justify-center p-0 sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Cover Metadata"
    >
      <div className="w-full sm:max-w-lg bg-[#12141A] border border-white/[0.08] rounded-t-2xl sm:rounded-2xl max-h-[90dvh] flex flex-col overflow-hidden">
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
          <h2 className="text-sm font-semibold text-[#E6E8EC]">
            {coverRole === "back" ? "Back Cover Blurb & Credits" : "Front Cover Title & Credits"}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close cover metadata"
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-4 overflow-y-auto space-y-3">
          {error && (
            <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}

          {coverRole !== "back" ? (
            <>
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Cover Title</label>
                <input
                  type="text"
                  value={form.cover_title}
                  onChange={(e) => updateField("cover_title", e.target.value)}
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                />
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Subtitle</label>
                  <input
                    type="text"
                    value={form.cover_subtitle}
                    onChange={(e) => updateField("cover_subtitle", e.target.value)}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Issue Badge</label>
                  <input
                    type="text"
                    value={form.issue_badge}
                    onChange={(e) => updateField("issue_badge", e.target.value)}
                    className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                  />
                </div>
              </div>
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Tagline</label>
                <input
                  type="text"
                  value={form.tagline}
                  onChange={(e) => updateField("tagline", e.target.value)}
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Credits</label>
                <input
                  type="text"
                  value={form.credits}
                  onChange={(e) => updateField("credits", e.target.value)}
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                />
              </div>
            </>
          ) : (
            <>
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Back Cover Header</label>
                <input
                  type="text"
                  value={form.dossier_subject}
                  onChange={(e) => updateField("dossier_subject", e.target.value)}
                  className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-sm text-[#E6E8EC]"
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#8C93A3] mb-1">Synopsis</label>
                <textarea
                  rows={3}
                  value={form.synopsis}
                  onChange={(e) => updateField("synopsis", e.target.value)}
                  className="w-full p-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                />
              </div>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] text-[#8C93A3]">Info Rows (max 6)</span>
                  {form.dossier_fields.length < 6 && (
                    <button
                      type="button"
                      onClick={() =>
                        updateField("dossier_fields", [
                          ...form.dossier_fields,
                          { label: "FIELD", value: "--" },
                        ])
                      }
                      className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1 cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Add</span>
                    </button>
                  )}
                </div>
                {form.dossier_fields.map((row, idx) => (
                  <div key={idx} className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={row.label}
                      onChange={(e) => updateDossierRow(idx, { label: e.target.value })}
                      className="w-1/3 min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                    />
                    <input
                      type="text"
                      value={row.value}
                      onChange={(e) => updateDossierRow(idx, { value: e.target.value })}
                      className="flex-1 min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        updateField(
                          "dossier_fields",
                          form.dossier_fields.filter((_, i) => i !== idx)
                        )
                      }
                      aria-label="Remove dossier field"
                      className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg bg-[#181B22] border border-white/[0.08] text-[#8C93A3] hover:text-[#E5484D] cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Colophon</label>
                  <input
                    type="text"
                    value={form.colophon}
                    onChange={(e) => updateField("colophon", e.target.value)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#8C93A3] mb-1">Barcode</label>
                  <input
                    type="text"
                    value={form.barcode_code}
                    onChange={(e) => updateField("barcode_code", e.target.value)}
                    className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
                  />
                </div>
              </div>
            </>
          )}

          <div className="grid grid-cols-2 gap-2.5 items-center">
            <div>
              <label className="block text-[11px] text-[#8C93A3] mb-1">Accent Hex</label>
              <input
                type="text"
                value={form.accent_color}
                onChange={(e) => updateField("accent_color", e.target.value)}
                className="w-full min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs font-mono text-[#E6E8EC]"
              />
            </div>
            <label className="min-h-[40px] mt-4 flex items-center gap-2 px-3 rounded-lg bg-[#181B22] border border-white/[0.08] cursor-pointer">
              <input
                type="checkbox"
                checked={form.hide_inset}
                onChange={(e) => updateField("hide_inset", e.target.checked)}
                className="accent-[#E5484D] w-4 h-4"
              />
              <span className="text-xs text-[#E6E8EC]">Hide Inset</span>
            </label>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full min-h-[44px] rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-sm font-semibold cursor-pointer disabled:opacity-50"
          >
            {busy ? "Saving..." : "Save Cover Metadata"}
          </button>
        </form>
      </div>
    </div>
  );
}

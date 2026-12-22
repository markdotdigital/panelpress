import { useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Download,
  FlaskConical,
  Plus,
  Save,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type {
  ProjectState,
  WorldbookCategory,
  WorldbookEntry,
} from "../types/api";
import {
  previewWorldbookTriggers,
  type WorldbookPreviewResponse,
} from "../api/client";

const CATEGORY_OPTIONS: Array<{ value: WorldbookCategory; label: string }> = [
  { value: "world_rule", label: "World Rule" },
  { value: "faction", label: "Faction" },
  { value: "location", label: "Location" },
  { value: "relationship", label: "Relationship" },
  { value: "prop", label: "Prop / Item" },
  { value: "tone", label: "Tone & Style" },
];

const CATEGORY_LABELS: Record<WorldbookCategory, string> = Object.fromEntries(
  CATEGORY_OPTIONS.map((o) => [o.value, o.label])
) as Record<WorldbookCategory, string>;

export interface WorldbookModalProps {
  open: boolean;
  onClose: () => void;
  project: ProjectState;
  activePageNumber: number;
  onSaveWorldbook: (
    entries: WorldbookEntry[],
    maxChars: number
  ) => Promise<void>;
}

function makeEmptyEntry(): WorldbookEntry {
  const rand = Math.random().toString(36).slice(2, 10);
  return {
    id: `wb_${rand}`,
    title: "",
    category: "world_rule",
    keywords: [],
    always_on: false,
    enabled: true,
    priority: 50,
    content: "",
  };
}

function sanitizeImportedEntries(raw: unknown): WorldbookEntry[] {
  const list = Array.isArray(raw)
    ? raw
    : raw && typeof raw === "object" && Array.isArray((raw as { entries?: unknown }).entries)
      ? (raw as { entries: unknown[] }).entries
      : null;
  if (!list) {
    throw new Error("Expected a JSON array of worldbook entries (or { entries: [...] }).");
  }
  const allowedCats = new Set<string>(CATEGORY_OPTIONS.map((c) => c.value));
  const out: WorldbookEntry[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < list.length && out.length < 60; i++) {
    const item = list[i];
    if (!item || typeof item !== "object") continue;
    const obj = item as Record<string, unknown>;
    const title = String(obj.title ?? "").trim().slice(0, 120);
    if (!title) continue;
    let id = String(obj.id ?? "").trim().replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
    if (!id || seen.has(id)) {
      id = `wb_imp_${i}_${Math.random().toString(36).slice(2, 7)}`;
    }
    seen.add(id);
    const rawCat = String(obj.category ?? "world_rule").trim().toLowerCase();
    const category = (allowedCats.has(rawCat) ? rawCat : "world_rule") as WorldbookCategory;
    const keywords = Array.isArray(obj.keywords)
      ? obj.keywords.map((k) => String(k ?? "").trim()).filter(Boolean).slice(0, 30)
      : typeof obj.keywords === "string"
        ? obj.keywords.split(",").map((k) => k.trim()).filter(Boolean).slice(0, 30)
        : [];
    const priorityNum = Number(obj.priority);
    const priority = Number.isFinite(priorityNum)
      ? Math.max(0, Math.min(100, Math.round(priorityNum)))
      : 50;
    out.push({
      id,
      title,
      category,
      keywords,
      always_on: Boolean(obj.always_on),
      enabled: obj.enabled === undefined ? true : Boolean(obj.enabled),
      priority,
      content: String(obj.content ?? "").trim().slice(0, 1500),
    });
  }
  return out;
}

export function WorldbookModal({
  open,
  onClose,
  project,
  activePageNumber,
  onSaveWorldbook,
}: WorldbookModalProps) {
  const [entries, setEntries] = useState<WorldbookEntry[]>(() =>
    structuredClone(project.worldbook ?? [])
  );
  const [maxChars, setMaxChars] = useState<number>(
    project.worldbook_max_chars ?? 3000
  );
  const [editingId, setEditingId] = useState<string | null>(null);
  const [keywordDrafts, setKeywordDrafts] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [testPrompt, setTestPrompt] = useState("");
  const [preview, setPreview] = useState<WorldbookPreviewResponse | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setEntries(structuredClone(project.worldbook ?? []));
    setMaxChars(project.worldbook_max_chars ?? 3000);
    setKeywordDrafts({});
    setError(null);
    setInfo(null);
    setPreview(null);
  }, [open, project.slug, project.worldbook, project.worldbook_max_chars]);

  const totalEnabledChars = useMemo(() => {
    return entries.reduce((sum, e) => {
      if (!e.enabled) return sum;
      return sum + e.title.length + e.content.length;
    }, 0);
  }, [entries]);

  const budgetPct = Math.min(100, Math.round((totalEnabledChars / Math.max(500, maxChars)) * 100));
  const matchedIdsSet = useMemo(
    () => new Set(preview?.matched_ids ?? []),
    [preview]
  );

  if (!open) return null;

  const updateEntry = (id: string, patch: Partial<WorldbookEntry>) => {
    setEntries((prev) => prev.map((e) => (e.id === id ? { ...e, ...patch } : e)));
  };

  const handleAddEntry = () => {
    const fresh = makeEmptyEntry();
    setEntries((prev) => [...prev, fresh]);
    setEditingId(fresh.id);
    setKeywordDrafts((prev) => ({ ...prev, [fresh.id]: "" }));
  };

  const handleDeleteEntry = (id: string) => {
    setEntries((prev) => prev.filter((e) => e.id !== id));
    if (editingId === id) setEditingId(null);
  };

  const handleSave = async () => {
    setError(null);
    setInfo(null);
    const cleaned = entries.map((e) => {
      const kwDraft = keywordDrafts[e.id];
      const nextKeywords =
        kwDraft !== undefined
          ? kwDraft
              .split(",")
              .map((k) => k.trim())
              .filter(Boolean)
          : e.keywords;
      return {
        ...e,
        title: e.title.trim(),
        keywords: nextKeywords,
        content: e.content.trim(),
      };
    });
    if (cleaned.some((e) => !e.title)) {
      setError("Every Worldbook entry needs a title.");
      return;
    }
    setSaving(true);
    try {
      await onSaveWorldbook(cleaned, maxChars);
      setInfo(`Saved ${cleaned.length} Worldbook entr${cleaned.length === 1 ? "y" : "ies"}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save Worldbook");
    } finally {
      setSaving(false);
    }
  };

  const handleTestTriggers = async () => {
    setError(null);
    setPreviewBusy(true);
    try {
      const res = await previewWorldbookTriggers(project.slug, {
        prompt: testPrompt,
        page_number: activePageNumber,
        thread_id: project.active_thread_id ?? null,
      });
      setPreview(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to test Worldbook triggers");
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleExportJson = () => {
    const payload = JSON.stringify(
      {
        format: "panelpress_worldbook_v1",
        worldbook_max_chars: maxChars,
        entries,
      },
      null,
      2
    );
    const blob = new Blob([payload], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${project.slug}-worldbook.json`;
    a.click();
    URL.revokeObjectURL(url);
    setInfo("Exported Worldbook JSON.");
  };

  const handleImportFile = async (file: File) => {
    setError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      const imported = sanitizeImportedEntries(parsed);
      if (imported.length === 0) {
        setError("No valid Worldbook entries found in JSON file.");
        return;
      }
      setEntries((prev) => {
        const byTitle = new Map(prev.map((e) => [e.title.toLowerCase(), e]));
        for (const item of imported) {
          byTitle.set(item.title.toLowerCase(), item);
        }
        return Array.from(byTitle.values()).slice(0, 60);
      });
      if (
        parsed &&
        typeof parsed === "object" &&
        typeof (parsed as { worldbook_max_chars?: unknown }).worldbook_max_chars === "number"
      ) {
        const mc = (parsed as { worldbook_max_chars: number }).worldbook_max_chars;
        setMaxChars(Math.max(500, Math.min(12000, Math.round(mc))));
      }
      setInfo(`Imported ${imported.length} entr${imported.length === 1 ? "y" : "ies"} — click Save Worldbook to persist.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid JSON file.");
    }
  };

  return (
    <div
      data-testid="worldbook-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label="Worldbook Lore & Rules"
    >
      <div className="w-full max-w-3xl max-h-[90vh] flex flex-col rounded-2xl bg-[#12141A] border border-white/[0.12] shadow-2xl overflow-hidden text-[#E6E8EC]">
        {/* Header */}
        <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0 flex-wrap">
          <div className="flex items-center gap-2 min-w-0">
            <BookOpen className="w-4 h-4 text-[#00CEC9] shrink-0" />
            <h2 className="text-sm font-semibold tracking-wide">
              Worldbook ({entries.length})
            </h2>
            <span className="text-[11px] text-[#8C93A3] hidden sm:inline">
              Modular lore &amp; rules — injected only when relevant
            </span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleImportFile(f);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              data-testid="worldbook-import-btn"
              onClick={() => fileInputRef.current?.click()}
              className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] inline-flex items-center gap-1 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5 text-[#8C93A3]" />
              <span>Import</span>
            </button>
            <button
              type="button"
              data-testid="worldbook-export-btn"
              onClick={handleExportJson}
              className="min-h-[34px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[11px] inline-flex items-center gap-1 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 text-[#8C93A3]" />
              <span>Export</span>
            </button>
            <button
              type="button"
              data-testid="worldbook-close-btn"
              aria-label="Close Worldbook"
              onClick={onClose}
              className="min-h-[34px] min-w-[34px] flex items-center justify-center rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Budget + Test Triggers Bar */}
        <div className="px-4 py-2.5 border-b border-white/[0.06] bg-[#0B0C0F]/60 space-y-2 shrink-0">
          <div className="flex items-center justify-between gap-3 flex-wrap text-[11px]">
            <div className="flex items-center gap-2 min-w-0 flex-1">
              <span className="text-[#8C93A3] shrink-0">Budget:</span>
              <div className="flex-1 max-w-[200px] h-2 rounded-full bg-[#181B22] overflow-hidden border border-white/[0.06]">
                <div
                  className={`h-full transition-all ${
                    totalEnabledChars > maxChars ? "bg-amber-400" : "bg-[#00CEC9]"
                  }`}
                  style={{ width: `${budgetPct}%` }}
                />
              </div>
              <span data-testid="worldbook-budget-label" className="font-mono text-[#E6E8EC]">
                {totalEnabledChars} / {maxChars} chars
              </span>
            </div>
            <label className="flex items-center gap-1.5 text-[#8C93A3]">
              <span>Max chars</span>
              <input
                type="number"
                data-testid="worldbook-max-chars-input"
                min={500}
                max={12000}
                step={250}
                value={maxChars}
                onChange={(e) => {
                  const n = Number(e.target.value);
                  if (Number.isFinite(n)) setMaxChars(Math.max(500, Math.min(12000, Math.round(n))));
                }}
                className="w-20 min-h-[30px] px-2 rounded bg-[#181B22] border border-white/[0.08] font-mono text-[11px] text-[#E6E8EC]"
              />
            </label>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap">
            <input
              type="text"
              data-testid="worldbook-test-prompt-input"
              value={testPrompt}
              onChange={(e) => setTestPrompt(e.target.value)}
              placeholder={`Optional sample message to test against Page ${activePageNumber}...`}
              className="flex-1 min-w-[200px] min-h-[34px] px-2.5 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC]"
            />
            <button
              type="button"
              data-testid="worldbook-test-triggers-btn"
              disabled={previewBusy}
              onClick={() => void handleTestTriggers()}
              className="min-h-[34px] px-3 rounded-lg bg-[#00CEC9]/15 hover:bg-[#00CEC9]/25 border border-[#00CEC9]/45 text-[11px] font-medium text-[#00CEC9] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <FlaskConical className="w-3.5 h-3.5" />
              <span>{previewBusy ? "Testing..." : "Test Triggers"}</span>
            </button>
          </div>

          {preview && (
            <div
              data-testid="worldbook-preview-result"
              className="px-2.5 py-1.5 rounded-lg bg-[#181B22] border border-[#00CEC9]/35 text-[11px] text-[#E6E8EC] flex items-center justify-between gap-2 flex-wrap"
            >
              <span>
                Triggered (saved state):{" "}
                <strong>{preview.matched_ids.length}</strong> entr
                {preview.matched_ids.length === 1 ? "y" : "ies"}
              </span>
              <span className="font-mono text-[#00CEC9]">
                {preview.used_chars} / {preview.max_chars} chars
              </span>
            </div>
          )}
        </div>

        {/* Entries List */}
        <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-2.5">
          {error && (
            <div className="p-2.5 rounded-lg bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}
          {info && (
            <div className="p-2.5 rounded-lg bg-emerald-500/12 border border-emerald-400/40 text-xs text-emerald-200">
              {info}
            </div>
          )}

          {entries.length === 0 ? (
            <div className="p-6 rounded-xl bg-[#181B22]/60 border border-white/[0.06] text-center space-y-2">
              <p className="text-xs text-[#E6E8EC] font-medium">No Worldbook entries yet</p>
              <p className="text-[11px] text-[#8C93A3]">
                Add world rules, factions, props, or relationship dynamics. Only matching entries are sent to Director Chat each turn.
              </p>
            </div>
          ) : (
            entries.map((entry) => {
              const isExpanded = editingId === entry.id || !entry.title;
              const isMatched = matchedIdsSet.has(entry.id);
              const kwValue =
                keywordDrafts[entry.id] !== undefined
                  ? keywordDrafts[entry.id]
                  : entry.keywords.join(", ");

              return (
                <div
                  key={entry.id}
                  data-testid={`worldbook-entry-${entry.id}`}
                  className={`rounded-xl border transition-colors ${
                    isMatched
                      ? "bg-[#00CEC9]/8 border-[#00CEC9]/50"
                      : "bg-[#181B22] border-white/[0.08]"
                  }`}
                >
                  <div className="px-3 py-2 flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2 min-w-0 flex-1">
                      <input
                        type="checkbox"
                        aria-label={`Enable ${entry.title || "entry"}`}
                        checked={entry.enabled}
                        onChange={(e) => updateEntry(entry.id, { enabled: e.target.checked })}
                        className="accent-[#00CEC9] cursor-pointer"
                      />
                      <button
                        type="button"
                        onClick={() => setEditingId(isExpanded ? null : entry.id)}
                        className="text-left text-xs font-semibold text-[#E6E8EC] truncate hover:text-[#00CEC9] cursor-pointer"
                      >
                        {entry.title || "(Untitled entry)"}
                      </button>
                      <span className="px-1.5 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.08] text-[10px] text-[#8C93A3] shrink-0">
                        {CATEGORY_LABELS[entry.category]}
                      </span>
                      {entry.always_on ? (
                        <span className="px-1.5 py-0.5 rounded bg-sky-500/20 border border-sky-400/45 text-[10px] font-medium text-sky-200 shrink-0">
                          Always On
                        </span>
                      ) : (
                        <span className="text-[10px] font-mono text-[#8C93A3] truncate">
                          {entry.keywords.length > 0
                            ? entry.keywords.slice(0, 4).join(", ")
                            : "no keywords"}
                        </span>
                      )}
                      {isMatched && (
                        <span className="px-1.5 py-0.5 rounded bg-[#00CEC9]/20 text-[10px] font-mono text-[#00CEC9] shrink-0">
                          FIRED
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span className="text-[10px] font-mono text-[#8C93A3]">
                        P{entry.priority}
                      </span>
                      <button
                        type="button"
                        onClick={() => setEditingId(isExpanded ? null : entry.id)}
                        className="px-2 py-1 rounded bg-[#12141A] border border-white/[0.08] text-[10px] text-[#E6E8EC] cursor-pointer"
                      >
                        {isExpanded ? "Done" : "Edit"}
                      </button>
                      <button
                        type="button"
                        aria-label={`Delete ${entry.title || "entry"}`}
                        onClick={() => handleDeleteEntry(entry.id)}
                        className="p-1.5 rounded bg-[#E5484D]/15 hover:bg-[#E5484D]/25 text-[#E5484D] cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {isExpanded && (
                    <div className="px-3 pb-3 pt-2 border-t border-white/[0.06] space-y-2">
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                        <div className="sm:col-span-2">
                          <label className="block text-[10px] text-[#8C93A3] mb-0.5">Title</label>
                          <input
                            type="text"
                            value={entry.title}
                            onChange={(e) => updateEntry(entry.id, { title: e.target.value })}
                            placeholder="e.g. Chronometer Guild Law"
                            className="w-full min-h-[34px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                          />
                        </div>
                        <div>
                          <label className="block text-[10px] text-[#8C93A3] mb-0.5">Category</label>
                          <select
                            value={entry.category}
                            onChange={(e) =>
                              updateEntry(entry.id, {
                                category: e.target.value as WorldbookCategory,
                              })
                            }
                            className="w-full min-h-[34px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC]"
                          >
                            {CATEGORY_OPTIONS.map((opt) => (
                              <option key={opt.value} value={opt.value}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 items-end">
                        <div className="sm:col-span-2">
                          <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                            Trigger Keywords (comma-separated)
                          </label>
                          <input
                            type="text"
                            disabled={entry.always_on}
                            value={kwValue}
                            onChange={(e) => {
                              const raw = e.target.value;
                              setKeywordDrafts((prev) => ({ ...prev, [entry.id]: raw }));
                              updateEntry(entry.id, {
                                keywords: raw
                                  .split(",")
                                  .map((k) => k.trim())
                                  .filter(Boolean),
                              });
                            }}
                            placeholder="chronometer, stolen watch, guild tax"
                            className="w-full min-h-[34px] px-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] disabled:opacity-45"
                          />
                        </div>
                        <div className="flex items-center gap-3">
                          <label className="flex items-center gap-1.5 text-[11px] text-[#E6E8EC] cursor-pointer">
                            <input
                              type="checkbox"
                              checked={entry.always_on}
                              onChange={(e) =>
                                updateEntry(entry.id, { always_on: e.target.checked })
                              }
                              className="accent-sky-400 cursor-pointer"
                            />
                            <span>Always On</span>
                          </label>
                          <label className="flex items-center gap-1 text-[10px] text-[#8C93A3]">
                            <span>Pri</span>
                            <input
                              type="number"
                              min={0}
                              max={100}
                              value={entry.priority}
                              onChange={(e) => {
                                const n = Number(e.target.value);
                                if (Number.isFinite(n)) {
                                  updateEntry(entry.id, {
                                    priority: Math.max(0, Math.min(100, Math.round(n))),
                                  });
                                }
                              }}
                              className="w-14 min-h-[34px] px-1.5 rounded bg-[#0B0C0F] border border-white/[0.08] font-mono text-xs text-[#E6E8EC]"
                            />
                          </label>
                        </div>
                      </div>

                      <div>
                        <div className="flex items-center justify-between text-[10px] text-[#8C93A3] mb-0.5">
                          <span>Lore / Rule Content (Director Chat only)</span>
                          <span className="font-mono">{entry.content.length} / 1500</span>
                        </div>
                        <textarea
                          rows={3}
                          maxLength={1500}
                          value={entry.content}
                          onChange={(e) => updateEntry(entry.id, { content: e.target.value })}
                          placeholder="Explain the rule, faction motive, secret, or tone constraint concisely..."
                          className="w-full p-2 rounded bg-[#0B0C0F] border border-white/[0.08] text-xs text-[#E6E8EC] resize-y"
                        />
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Footer */}
        <div className="px-4 py-3 border-t border-white/[0.08] bg-[#0B0C0F]/70 flex items-center justify-between gap-2 shrink-0 flex-wrap">
          <button
            type="button"
            data-testid="worldbook-add-btn"
            onClick={handleAddEntry}
            className="min-h-[36px] px-3 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-xs font-medium text-[#E6E8EC] inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5 text-[#00CEC9]" />
            <span>Add Entry</span>
          </button>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="min-h-[36px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#8C93A3] hover:text-[#E6E8EC] cursor-pointer"
            >
              Close
            </button>
            <button
              type="button"
              data-testid="worldbook-save-btn"
              disabled={saving}
              onClick={() => void handleSave()}
              className="min-h-[36px] px-4 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? "Saving..." : "Save Worldbook"}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

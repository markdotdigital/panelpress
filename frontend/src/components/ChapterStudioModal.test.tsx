import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as apiClient from "../api/client";
import { CanvasToolbar } from "./CanvasToolbar";
import { ChapterStudioModal } from "./ChapterStudioModal";
import type {
  ChapterProductionJob,
  ProjectState,
  ScriptLintReport,
} from "../types/api";

// ---------------- Minimal Node DOM Shim for ChapterStudioModal Interaction Tests ----------------

class MiniEvent {
  type: string;
  bubbles: boolean;
  cancelable: boolean;
  defaultPrevented = false;
  target: unknown = null;
  currentTarget: unknown = null;
  private stopProp = false;

  constructor(type: string, init: Record<string, unknown> = {}) {
    this.type = type;
    this.bubbles = Boolean(init.bubbles);
    this.cancelable = Boolean(init.cancelable);
    Object.assign(this, init);
  }

  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }
  stopPropagation() {
    this.stopProp = true;
  }
  stopImmediatePropagation() {
    this.stopProp = true;
  }
  get isPropagationStopped() {
    return this.stopProp;
  }
}

type Listener = (ev: MiniEvent) => void;

class MiniNode {
  nodeType: number;
  nodeName: string;
  ownerDocument: MiniDocument | null = null;
  parentNode: MiniNode | null = null;
  childNodes: MiniNode[] = [];
  private listeners = new Map<string, Listener[]>();

  constructor(nodeType: number, nodeName: string) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
  }

  get firstChild(): MiniNode | null {
    return this.childNodes[0] ?? null;
  }
  get lastChild(): MiniNode | null {
    return this.childNodes[this.childNodes.length - 1] ?? null;
  }
  get nextSibling(): MiniNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
  }
  get previousSibling(): MiniNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx > 0 ? (this.parentNode.childNodes[idx - 1] ?? null) : null;
  }
  get children(): MiniElement[] {
    return this.childNodes.filter((c): c is MiniElement => c instanceof MiniElement);
  }

  appendChild<T extends MiniNode>(child: T): T {
    return this.insertBefore(child, null);
  }

  insertBefore<T extends MiniNode>(child: T, ref: MiniNode | null): T {
    if (child.nodeType === 11) {
      const items = [...child.childNodes];
      for (const item of items) {
        this.insertBefore(item, ref);
      }
      return child;
    }
    if (child.parentNode) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    child.ownerDocument = this.ownerDocument;
    if (ref) {
      const idx = this.childNodes.indexOf(ref);
      if (idx >= 0) {
        this.childNodes.splice(idx, 0, child);
        return child;
      }
    }
    this.childNodes.push(child);
    return child;
  }

  removeChild<T extends MiniNode>(child: T): T {
    const idx = this.childNodes.indexOf(child);
    if (idx >= 0) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  contains(other: MiniNode | null): boolean {
    let cur: MiniNode | null = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  addEventListener(type: string, fn: Listener) {
    const list = this.listeners.get(type) ?? [];
    if (!list.includes(fn)) {
      list.push(fn);
      this.listeners.set(type, list);
    }
  }

  removeEventListener(type: string, fn: Listener) {
    const list = this.listeners.get(type);
    if (!list) return;
    this.listeners.set(
      type,
      list.filter((item) => item !== fn)
    );
  }

  dispatchEvent(ev: MiniEvent): boolean {
    if (!ev.target) ev.target = this;
    let cur: MiniNode | null = this;
    while (cur) {
      ev.currentTarget = cur;
      const list = [...(cur.listeners.get(ev.type) ?? [])];
      for (const fn of list) {
        fn.call(cur, ev);
      }
      if (!ev.bubbles || ev.isPropagationStopped) break;
      cur = cur.parentNode;
    }
    return !ev.defaultPrevented;
  }

  get textContent(): string {
    return this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(val: string) {
    this.childNodes = [];
    if (val) {
      const txt = new MiniText(val);
      txt.ownerDocument = this.ownerDocument;
      txt.parentNode = this;
      this.childNodes.push(txt);
    }
  }
}

class MiniText extends MiniNode {
  private _data: string;
  constructor(data: string) {
    super(3, "#text");
    this._data = data;
  }
  get data() {
    return this._data;
  }
  set data(v: string) {
    this._data = String(v);
  }
  get nodeValue() {
    return this._data;
  }
  set nodeValue(v: string) {
    this._data = String(v);
  }
  override get textContent() {
    return this._data;
  }
  override set textContent(v: string) {
    this._data = String(v);
  }
}

class MiniComment extends MiniNode {
  data: string;
  constructor(data: string) {
    super(8, "#comment");
    this.data = data;
  }
}

class MiniFragment extends MiniNode {
  constructor() {
    super(11, "#document-fragment");
  }
}

class MiniElement extends MiniNode {
  tagName: string;
  namespaceURI: string;
  attributes = new Map<string, string>();
  style: Record<string, string> = {};
  disabled = false;
  protected _type = "";
  _value = "";
  _checked = false;

  constructor(tagName: string, namespaceURI = "http://www.w3.org/1999/xhtml") {
    super(1, tagName.toUpperCase());
    this.tagName = tagName.toUpperCase();
    this.namespaceURI = namespaceURI;
  }

  get type(): string {
    return this.attributes.get("type") ?? this._type;
  }
  set type(v: string) {
    const s = String(v);
    this._type = s;
    this.attributes.set("type", s);
  }
  get className(): string {
    return this.attributes.get("class") ?? "";
  }
  set className(v: string) {
    this.attributes.set("class", v);
  }
  get options(): MiniElement[] {
    return this.querySelectorAll("option");
  }

  setAttribute(name: string, val: string) {
    const s = String(val);
    this.attributes.set(name, s);
    if (name === "value") this._value = s;
    if (name === "checked") this._checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "type") this._type = s;
  }
  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }
  hasAttribute(name: string): boolean {
    return this.attributes.has(name);
  }
  removeAttribute(name: string) {
    this.attributes.delete(name);
    if (name === "checked") this._checked = false;
    if (name === "disabled") this.disabled = false;
  }

  focus() {}
  blur() {}
  attachEvent() {}
  detachEvent() {}

  click() {
    if (this.disabled) return;
    const clickEv = new MiniEvent("click", { bubbles: true, cancelable: true });
    this.dispatchEvent(clickEv);
    if (!clickEv.defaultPrevented && this.tagName === "BUTTON" && this.type === "submit") {
      let cur: MiniNode | null = this.parentNode;
      while (cur) {
        if (cur instanceof MiniElement && cur.tagName === "FORM") {
          cur.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
          break;
        }
        cur = cur.parentNode;
      }
    }
  }

  querySelectorAll(selector: string): MiniElement[] {
    const results: MiniElement[] = [];
    const visit = (node: MiniNode) => {
      for (const child of node.childNodes) {
        if (child instanceof MiniElement) {
          if (matchesSelector(child, selector)) {
            results.push(child);
          }
          visit(child);
        }
      }
    };
    visit(this);
    return results;
  }

  querySelector(selector: string): MiniElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

class MiniHTMLInputElement extends MiniElement {
  get value(): string {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
  get checked(): boolean {
    return this._checked;
  }
  set checked(v: boolean) {
    this._checked = Boolean(v);
  }
}

class MiniHTMLSelectElement extends MiniElement {
  get value(): string {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
}

class MiniHTMLTextAreaElement extends MiniElement {
  get value(): string {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
}

class MiniHTMLIFrameElement extends MiniElement {}

function matchesSelector(el: MiniElement, selector: string): boolean {
  const attrMatch = selector.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (attrMatch) {
    const [, attr, expected] = attrMatch;
    const actual = el.getAttribute(attr);
    return expected === undefined ? actual !== null : actual === expected;
  }
  return el.tagName.toLowerCase() === selector.toLowerCase();
}

class MiniDocument extends MiniNode {
  documentElement: MiniElement;
  head: MiniElement;
  body: MiniElement;
  defaultView: unknown = null;
  activeElement: MiniElement | null = null;
  visibilityState = "visible";

  constructor() {
    super(9, "#document");
    this.ownerDocument = this;
    this.documentElement = new MiniElement("html");
    this.head = new MiniElement("head");
    this.body = new MiniElement("body");
    this.documentElement.ownerDocument = this;
    this.head.ownerDocument = this;
    this.body.ownerDocument = this;
    this.documentElement.appendChild(this.head);
    this.documentElement.appendChild(this.body);
    this.appendChild(this.documentElement);
  }

  createElement(tag: string): MiniElement {
    const lower = tag.toLowerCase();
    let el: MiniElement;
    if (lower === "input") el = new MiniHTMLInputElement(tag);
    else if (lower === "select") el = new MiniHTMLSelectElement(tag);
    else if (lower === "textarea") el = new MiniHTMLTextAreaElement(tag);
    else if (lower === "iframe") el = new MiniHTMLIFrameElement(tag);
    else el = new MiniElement(tag);
    el.ownerDocument = this;
    return el;
  }
  createElementNS(ns: string, tag: string): MiniElement {
    const el = new MiniElement(tag, ns);
    el.ownerDocument = this;
    return el;
  }
  createTextNode(text: string): MiniText {
    const node = new MiniText(text);
    node.ownerDocument = this;
    return node;
  }
  createComment(text: string): MiniComment {
    const node = new MiniComment(text);
    node.ownerDocument = this;
    return node;
  }
  createDocumentFragment(): MiniFragment {
    const frag = new MiniFragment();
    frag.ownerDocument = this;
    return frag;
  }
  querySelector(selector: string) {
    return this.body.querySelector(selector);
  }
  querySelectorAll(selector: string) {
    return this.body.querySelectorAll(selector);
  }
}

async function setupDom(): Promise<{
  doc: MiniDocument;
  root: Root;
  cleanup: () => Promise<void>;
}> {
  const doc = new MiniDocument();
  const container = doc.createElement("div");
  doc.body.appendChild(container);
  const fakeWindow = {
    document: doc,
    Node: MiniNode,
    Element: MiniElement,
    HTMLElement: MiniElement,
    HTMLInputElement: MiniHTMLInputElement,
    HTMLSelectElement: MiniHTMLSelectElement,
    HTMLTextAreaElement: MiniHTMLTextAreaElement,
    HTMLIFrameElement: MiniHTMLIFrameElement,
    SVGElement: MiniElement,
    Event: MiniEvent,
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };
  doc.defaultView = fakeWindow;
  Object.assign(globalThis, {
    IS_REACT_ACT_ENVIRONMENT: true,
    window: fakeWindow,
    document: doc,
    Node: MiniNode,
    Element: MiniElement,
    HTMLElement: MiniElement,
    HTMLInputElement: MiniHTMLInputElement,
    HTMLSelectElement: MiniHTMLSelectElement,
    HTMLTextAreaElement: MiniHTMLTextAreaElement,
    HTMLIFrameElement: MiniHTMLIFrameElement,
    SVGElement: MiniElement,
    Event: MiniEvent,
  });
  const root = createRoot(container as unknown as HTMLElement);
  return {
    doc,
    root,
    cleanup: async () => {
      await act(async () => {
        root.unmount();
      });
    },
  };
}

function setSelectValue(selectEl: MiniElement, value: string) {
  const desc = Object.getOwnPropertyDescriptor(MiniHTMLSelectElement.prototype, "value");
  desc?.set?.call(selectEl, value);
  selectEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
}

function setInputValue(inputEl: MiniElement, value: string) {
  inputEl.dispatchEvent(new MiniEvent("focusin", { bubbles: true }));
  const desc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "value");
  desc?.set?.call(inputEl, value);
  inputEl.dispatchEvent(new MiniEvent("input", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("keyup", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("focusout", { bubbles: true }));
}

function setCheckboxChecked(inputEl: MiniElement, checked: boolean) {
  const desc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "checked");
  desc?.set?.call(inputEl, checked);
  inputEl.dispatchEvent(new MiniEvent("click", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
}

// ---------------- Fixtures ----------------

function makeChapterProject(): ProjectState {
  return {
    schema_version: 1,
    slug: "neon-ch1",
    title: "Neon Meridian",
    subtitle: "Chapter 1",
    issue_badge: "CH #01",
    synopsis: "A cyber-noir courier run across 8 pages.",
    autonomy_level: 5,
    default_image_engine_id: "blueprint-local",
    default_writer_engine_id: "tiiny-writer",
    render_mode: "color",
    reading_direction: "ltr",
    series_chapter_number: 1,
    cast: {},
    locations: {
      canal_dock: {
        id: "canal_dock",
        name: "Canal Nine Dock",
        visual_description: "Wet concrete seawall with holographic koi banners",
        lighting_mood: "cyan and magenta neon rain",
        art_style: "35mm cyberpunk film still",
        sheet_paths: ["locations/canal_dock_plate_1.png"],
        notes: "",
      },
    },
    chapter_outline: [
      {
        scene_id: "sc_1",
        act: 1,
        title: "Rain on Canal Nine",
        page_start: 2,
        page_end: 3,
        location_id: "canal_dock",
        character_ids: ["vex"],
        dramatic_goal: "Deliver the encrypted drive intact",
        pacing_mode: "decompressed",
        beat_summary: "",
      },
    ],
    continuity: {
      current_time_of_day: "02:15 AM",
      weather: "heavy rain",
      active_location_id: "canal_dock",
      character_states: { vex: "soaked coat, holding glass drive" },
      plot_facts: ["Tracer detected inside drive"],
      last_updated_page: 2,
    },
    pages: [
      {
        page_number: 1,
        template_id: "front_cover_hero",
        scene_header: "COVER",
        cover_meta: null,
        composite_path: null,
        slots: {},
        snapshots: [],
      },
      {
        page_number: 2,
        template_id: "establishing_5panel",
        scene_header: "CANAL NINE",
        cover_meta: null,
        composite_path: null,
        slots: {},
        snapshots: [],
      },
    ],
    chat_history: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:00:00Z",
  };
}

function makePausedApprovalJob(): ChapterProductionJob {
  return {
    job_id: "chjob_abc123",
    slug: "neon-ch1",
    status: "paused_approval",
    stage: "render_pages",
    routing_mode: "hybrid",
    engine_id: null,
    run_qa: true,
    max_autofix_per_slot: 1,
    run_audio: true,
    export_pdf: true,
    force_rerender: false,
    page_start: null,
    page_end: null,
    total_steps: 24,
    completed_steps: 10,
    current_page: 3,
    current_slot_id: "s2",
    current_model: "flux_3_klein_q8p.ckpt",
    current_message: "Waiting for human engine approval",
    completed_slots: ["p1_s1", "p2_s1"],
    qa_audited_slots: [],
    qa_autofixed_slots: [],
    qa_warnings: [],
    paused_reason: "Approval lease expired",
    paused_engine_id: "mac-drawthings",
    error: null,
    started_at: "2026-12-12T00:00:00Z",
    updated_at: "2026-12-12T00:10:00Z",
    finished_at: null,
  };
}

function makePausedGreenlightJob(): ChapterProductionJob {
  return {
    ...makePausedApprovalJob(),
    status: "paused_greenlight",
    stage: "greenlight_checkpoint",
    greenlight_checkpoint: true,
    greenlight_approved: false,
    cast_sheet_model: "qwen_image_2.1_q8p.ckpt",
    pipeline_mode: "overlapped",
    pipelined_qa_count: 3,
    hot_vram_autofix_count: 1,
    pipelined_tts_count: 4,
    lint_warnings: ["sfx_per_page_cap: trimmed extra SFX on page 2"],
    page_critic_reports: {
      1: {
        passed: true,
        score: 96,
        mode: "deterministic_local",
        vlm_model: null,
        balloon_face_ok: true,
        tail_starburst_bounds_ok: true,
        reading_order_ok: true,
        sfx_spelling_ok: true,
        cross_panel_consistency_ok: true,
        issues: [],
        notes: "Page 1 cover balanced",
      },
    },
    paused_reason: "Greenlight Checkpoint: review cast sheets, location plates, and Page 1.",
    paused_engine_id: null,
  };
}

let activeCleanup: (() => Promise<void>) | null = null;

afterEach(async () => {
  vi.restoreAllMocks();
  if (activeCleanup) {
    await activeCleanup();
    activeCleanup = null;
  }
});

describe("ChapterStudioModal & Toolbar Chapter Controls", () => {
  it("renders ChapterStudioModal production progress and paused_approval banner", () => {
    const html = renderToStaticMarkup(
      <ChapterStudioModal
        open={true}
        onClose={vi.fn()}
        project={makeChapterProject()}
        engines={[]}
        chapterJob={makePausedApprovalJob()}
        cacheBust={123}
        onChapterJobChange={vi.fn()}
        onProjectUpdated={vi.fn()}
        onOpenEngineApproval={vi.fn()}
        onToast={vi.fn()}
      />
    );
    expect(html).toContain("PanelPress Chapters");
    expect(html).toContain("paused_approval");
    expect(html).toContain("10 / 24 (42%)");
    expect(html).toContain("Approval lease expired");
    expect(html).toContain("Resume Checkpoint");
    expect(html).toContain("Outline &amp; Continuity (1)");
    expect(html).toContain("Location Bible (1)");
  });

  it("renders Chapters button badge on CanvasToolbar when chapter job needs approval", () => {
    const html = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        pdfPath={null}
        continuityPath={null}
        pdfUrl=""
        continuityUrl=""
        onComposite={vi.fn()}
        onBlueprintPage={vi.fn()}
        onRenderPage={vi.fn()}
        onExportPdf={vi.fn()}
        onExportContinuity={vi.fn()}
        onOpenCoverMeta={vi.fn()}
        onOpenChapterStudio={vi.fn()}
        chapterJob={makePausedApprovalJob()}
      />
    );
    expect(html).toContain("Chapters");
    expect(html).toContain("APPROVAL");
  });

  it("renders R1/R2/R3/R4/R7 controls, greenlight banner, telemetry counters, and critic summary", () => {
    const html = renderToStaticMarkup(
      <ChapterStudioModal
        open={true}
        onClose={vi.fn()}
        project={makeChapterProject()}
        engines={[]}
        chapterJob={makePausedGreenlightJob()}
        cacheBust={123}
        onChapterJobChange={vi.fn()}
        onProjectUpdated={vi.fn()}
        onProjectCloned={vi.fn()}
        onToast={vi.fn()}
      />
    );

    expect(html).toContain('data-testid="chapter-cast-sheet-model-select"');
    expect(html).toContain("qwen_image_2.1_q8p.ckpt");
    expect(html).toContain('data-testid="chapter-greenlight-toggle"');
    expect(html).toContain('data-testid="chapter-pipeline-mode-select"');
    expect(html).toContain('data-testid="chapter-lint-btn"');
    expect(html).toContain('data-testid="start-next-chapter-btn"');

    // Greenlight checkpoint banner + button (and no Resume Checkpoint button while awaiting greenlight)
    expect(html).toContain('data-testid="chapter-greenlight-banner"');
    expect(html).toContain('data-testid="approve-greenlight-btn"');
    expect(html).toContain("Approve Greenlight &amp; Continue");
    expect(html).not.toContain('data-testid="chapter-resume-btn"');

    // Telemetry counters + lint warnings + page critic report summary
    expect(html).toContain("Pipelined QA: 3");
    expect(html).toContain("Hot-VRAM Autofix: 1");
    expect(html).toContain("Pipelined TTS: 4");
    expect(html).toContain('data-testid="chapter-lint-warnings"');
    expect(html).toContain("sfx_per_page_cap: trimmed extra SFX on page 2");
    expect(html).toContain('data-testid="chapter-page-critic-summary"');
    expect(html).toContain("P1: PASS (96/100)");
  });

  it("forwards qwen_image_2.1_q8p.ckpt, greenlight_checkpoint, pipeline_mode, and lint flags to startChapterProduction", async () => {
    const { doc, root, cleanup } = await setupDom();
    activeCleanup = cleanup;

    const returnedJob: ChapterProductionJob = {
      ...makePausedApprovalJob(),
      status: "running",
      stage: "cast_sheets",
      cast_sheet_model: "qwen_image_2.1_q8p.ckpt",
      greenlight_checkpoint: true,
      pipeline_mode: "sequential",
    };
    const startSpy = vi
      .spyOn(apiClient, "startChapterProduction")
      .mockResolvedValue(returnedJob);
    const onChapterJobChange = vi.fn();
    const onToast = vi.fn();

    await act(async () => {
      root.render(
        <ChapterStudioModal
          open={true}
          onClose={vi.fn()}
          project={makeChapterProject()}
          engines={[]}
          chapterJob={null}
          cacheBust={1}
          onChapterJobChange={onChapterJobChange}
          onProjectUpdated={vi.fn()}
          onToast={onToast}
        />
      );
    });

    await act(async () => {
      const modelSelect = doc.querySelector('[data-testid="chapter-cast-sheet-model-select"]')!;
      setSelectValue(modelSelect, "qwen_image_2.1_q8p.ckpt");

      const greenlightToggle = doc.querySelector('[data-testid="chapter-greenlight-toggle"]')!;
      setCheckboxChecked(greenlightToggle, true);

      const pipelineSelect = doc.querySelector('[data-testid="chapter-pipeline-mode-select"]')!;
      setSelectValue(pipelineSelect, "sequential");

      const strictToggle = doc.querySelector('[data-testid="chapter-strict-lint-toggle"]')!;
      setCheckboxChecked(strictToggle, true);
    });

    await act(async () => {
      doc.querySelector('[data-testid="chapter-start-btn"]')!.click();
    });

    expect(startSpy).toHaveBeenCalledTimes(1);
    expect(startSpy).toHaveBeenCalledWith(
      "neon-ch1",
      expect.objectContaining({
        cast_sheet_model: "qwen_image_2.1_q8p.ckpt",
        greenlight_checkpoint: true,
        pipeline_mode: "sequential",
        auto_clean_script: true,
        strict_lint: true,
      })
    );
    expect(onChapterJobChange).toHaveBeenCalledWith(returnedJob);
  });

  it("calls approveChapterGreenlight when Approve Greenlight & Continue is clicked", async () => {
    const { doc, root, cleanup } = await setupDom();
    activeCleanup = cleanup;

    const resumedJob: ChapterProductionJob = {
      ...makePausedGreenlightJob(),
      status: "running",
      stage: "render_pages",
      greenlight_approved: true,
    };
    const approveSpy = vi
      .spyOn(apiClient, "approveChapterGreenlight")
      .mockResolvedValue({ ok: true, job: resumedJob });
    const onChapterJobChange = vi.fn();

    await act(async () => {
      root.render(
        <ChapterStudioModal
          open={true}
          onClose={vi.fn()}
          project={makeChapterProject()}
          engines={[]}
          chapterJob={makePausedGreenlightJob()}
          cacheBust={1}
          onChapterJobChange={onChapterJobChange}
          onProjectUpdated={vi.fn()}
          onToast={vi.fn()}
        />
      );
    });

    await act(async () => {
      doc.querySelector('[data-testid="approve-greenlight-btn"]')!.click();
    });

    expect(approveSpy).toHaveBeenCalledTimes(1);
    expect(approveSpy).toHaveBeenCalledWith("neon-ch1");
    expect(onChapterJobChange).toHaveBeenCalledWith(resumedJob);
  });

  it("calls lintProjectScript and displays ScriptLintReport when Lint Script is clicked", async () => {
    const { doc, root, cleanup } = await setupDom();
    activeCleanup = cleanup;

    const project = makeChapterProject();
    const report: ScriptLintReport = {
      passed: true,
      auto_cleaned_count: 1,
      blocking_count: 0,
      warning_count: 1,
      issues: [
        {
          code: "non_ascii_leak",
          severity: "cleaned",
          location: "p2_s1.chunks[0]",
          message: "Normalized smart punctuation",
          auto_cleaned: true,
          before: "Rain — neon",
          after: "Rain - neon",
        },
        {
          code: "visual_metaphor_hazard",
          severity: "warning",
          location: "p2_s1.chunks[1]",
          message: "Literal idiom detected",
          auto_cleaned: false,
          before: null,
          after: null,
        },
      ],
    };
    const lintSpy = vi
      .spyOn(apiClient, "lintProjectScript")
      .mockResolvedValue({ ok: true, report, project });
    const onProjectUpdated = vi.fn();

    await act(async () => {
      root.render(
        <ChapterStudioModal
          open={true}
          onClose={vi.fn()}
          project={project}
          engines={[]}
          chapterJob={null}
          cacheBust={1}
          onChapterJobChange={vi.fn()}
          onProjectUpdated={onProjectUpdated}
          onToast={vi.fn()}
        />
      );
    });

    await act(async () => {
      doc.querySelector('[data-testid="chapter-lint-btn"]')!.click();
    });

    expect(lintSpy).toHaveBeenCalledTimes(1);
    expect(lintSpy).toHaveBeenCalledWith("neon-ch1", {
      auto_clean: true,
      strict: false,
    });
    expect(onProjectUpdated).toHaveBeenCalledWith(project);

    const reportBox = doc.querySelector('[data-testid="chapter-script-lint-report"]');
    expect(reportBox).not.toBeNull();
    expect(reportBox!.textContent).toContain("Lint: PASSED");
    expect(reportBox!.textContent).toContain("Normalized smart punctuation");
    expect(reportBox!.textContent).toContain("Literal idiom detected");
  });

  it("calls cloneNextChapter and invokes onProjectCloned when Start Next Chapter is submitted", async () => {
    const { doc, root, cleanup } = await setupDom();
    activeCleanup = cleanup;

    const sourceProject = makeChapterProject();
    const clonedProject: ProjectState = {
      ...sourceProject,
      slug: "neon-ch2",
      title: "Neon Meridian Ch 2",
      issue_badge: "CH #02",
      parent_project_slug: "neon-ch1",
      series_chapter_number: 2,
    };
    const cloneSpy = vi.spyOn(apiClient, "cloneNextChapter").mockResolvedValue({
      ok: true,
      source_slug: "neon-ch1",
      project: clonedProject,
    });
    const onProjectCloned = vi.fn();

    await act(async () => {
      root.render(
        <ChapterStudioModal
          open={true}
          onClose={vi.fn()}
          project={sourceProject}
          engines={[]}
          chapterJob={null}
          cacheBust={1}
          onChapterJobChange={vi.fn()}
          onProjectUpdated={vi.fn()}
          onProjectCloned={onProjectCloned}
          onToast={vi.fn()}
        />
      );
    });

    await act(async () => {
      setInputValue(
        doc.querySelector('[data-testid="next-chapter-title-input"]')!,
        "Neon Meridian Ch 2"
      );
      setInputValue(
        doc.querySelector('[data-testid="next-chapter-slug-input"]')!,
        "neon-ch2"
      );
      setInputValue(
        doc.querySelector('[data-testid="next-chapter-pages-input"]')!,
        "6"
      );
    });

    await act(async () => {
      doc.querySelector('[data-testid="start-next-chapter-btn"]')!.click();
    });

    expect(cloneSpy).toHaveBeenCalledTimes(1);
    expect(cloneSpy).toHaveBeenCalledWith("neon-ch1", {
      title: "Neon Meridian Ch 2",
      new_slug: "neon-ch2",
      page_count: 6,
      include_covers: false,
      carry_character_states: true,
    });
    expect(onProjectCloned).toHaveBeenCalledTimes(1);
    expect(onProjectCloned).toHaveBeenCalledWith(clonedProject);
  });
});

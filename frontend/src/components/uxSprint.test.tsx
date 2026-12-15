import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "../api/client";
import { App } from "../App";
import { DEFAULT_BUNDLED_FONTS, cssFontFamilyFor } from "../utils/fonts";
import { B5Canvas } from "./B5Canvas";
import { CastBibleModal } from "./CastBibleModal";
import { ProjectModal, STYLE_STARTER_CARDS } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import { TelemetryDrawer } from "./TelemetryDrawer";
import { TopBar } from "./TopBar";
import type { EngineEntry, KomaTemplateMeta, Page, ProjectState, Slot } from "../types/api";

const TEMPLATE_META: KomaTemplateMeta = {
  description: "Single hero panel",
  is_cover: false,
  cover_role: null,
  slot_count: 1,
  inset_slots: [],
  slots: [
    {
      slot_id: "s1",
      role: "hero",
      is_inset: false,
      bbox: [24, 68, 1256, 1790],
      polygon: [],
      native_size: [1024, 1024],
    },
  ],
};

function makeSlotWithTwoTakes(): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["heroine", "trenchcoat", "rain", "street"],
    negative_prompt: "",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    loras: [],
    crop_center: [0.5, 0.35],
    approval_state: "draft",
    locked: false,
    active_render_id: "r2",
    renders: [
      {
        render_id: "r1",
        image_path: "panels/r1.png",
        crop_512_path: "crops/r1.png",
        width: 1024,
        height: 1024,
        seed: 101,
        engine_id: "dt-local",
        model: "flux1",
        sampler: "DPM++ 2M",
        steps: 20,
        cfg_scale: 4.5,
        is_inpaint: false,
        qa_report: {
          passed: false,
          score: 62,
          vlm_mode: "vision_critic",
          vlm_model: "qwen-vl",
          vlm_warning: null,
          finger_anatomy_ok: false,
          facial_coherence_ok: true,
          prompt_adherence_ok: true,
          identity_match_ok: true,
          width: 1024,
          height: 1024,
          latent_aligned_64px: true,
          mean_luma: 120,
          std_luma: 40,
          edge_energy: 18,
          face_bbox: [0.3, 0.25, 0.7, 0.55],
          eye_band_bbox: [0.34, 0.3, 0.66, 0.38],
          all_face_bboxes: [],
          all_eye_band_bboxes: [],
          tail_target: null,
          face_detection_method: "vlm",
          face_confidence: 0.9,
          recommended_crop_center: [0.5, 0.35],
          defects: ["extra finger"],
          reroll_recommended: true,
          notes: "Try take 2",
        },
        created_at: "2026-12-02T00:00:00Z",
      },
      {
        render_id: "r2",
        image_path: "panels/r2.png",
        crop_512_path: "crops/r2.png",
        width: 1024,
        height: 1024,
        seed: 118,
        engine_id: "dt-local",
        model: "flux1",
        sampler: "DPM++ 2M",
        steps: 20,
        cfg_scale: 4.5,
        is_inpaint: false,
        qa_report: {
          passed: true,
          score: 91,
          vlm_mode: "vision_critic",
          vlm_model: "qwen-vl",
          vlm_warning: null,
          finger_anatomy_ok: true,
          facial_coherence_ok: true,
          prompt_adherence_ok: true,
          identity_match_ok: true,
          width: 1024,
          height: 1024,
          latent_aligned_64px: true,
          mean_luma: 120,
          std_luma: 40,
          edge_energy: 18,
          face_bbox: [0.3, 0.25, 0.7, 0.55],
          eye_band_bbox: [0.34, 0.3, 0.66, 0.38],
          all_face_bboxes: [],
          all_eye_band_bboxes: [],
          tail_target: null,
          face_detection_method: "vlm",
          face_confidence: 0.92,
          recommended_crop_center: [0.5, 0.35],
          defects: [],
          reroll_recommended: false,
          notes: "Looks clean",
        },
        created_at: "2026-12-02T00:01:00Z",
      },
    ],
    balloons: [
      {
        id: "b1",
        speaker: "Kai",
        text: "Watch out!",
        position: "auto",
        coords: [0.3, 0.26, 0.65, 0.44],
        tail_target: null,
        lock_coords: true,
      },
    ],
    captions: [],
    sfx: [
      {
        id: "x1",
        text: "ZAP!",
        position: "top_right",
        coords: null,
        color: "#fd79a8",
        outline_color: "#111",
      },
    ],
    seed: 118,
    engine_id: "dt-local",
    model: "flux1",
    sampler: "DPM++ 2M",
    steps: 20,
    cfg_scale: 4.5,
    clip_skip: 2,
    shift: 1.0,
  };
}

function makeProject(slot: Slot): ProjectState {
  const page: Page = {
    page_number: 1,
    template_id: "escalation_hero_insets",
    scene_header: "Act 1",
    cover_meta: null,
    composite_path: null,
    snapshots: [],
    slots: { s1: slot },
  };
  return {
    schema_version: 1,
    slug: "sprint-demo",
    title: "Sprint Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "dt-local",
    default_writer_engine_id: null,
    cast: {},
    pages: [page],
    director_notes: "",
    telemetry_enabled: true,
    dialogue_font: "comic_relief",
    sfx_font: "creepster",
    title_font: "walter_turncoat",
    chat_history: [],
    chat_threads: [],
    active_thread_id: null,
    action_plans: [],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-02T00:00:00Z",
    updated_at: "2026-12-02T00:00:00Z",
  };
}

const ENGINES: EngineEntry[] = [
  {
    id: "dt-local",
    name: "Draw Things",
    role: "image",
    adapter: "draw_things_grpc",
    enabled: true,
    endpoint: "127.0.0.1:7859",
    secret_env: null,
    api_key_env: null,
    default_model: "flux1",
    npu_cap_pct: 100,
    device_limits: null,
    guard_policy: null,
    extra: {},
    approval: null,
    last_probe: {
      engine_id: "dt-local",
      adapter: "draw_things_grpc",
      online: true,
      status: "online",
      url: null,
      protocol: "grpc",
      active_model: "flux1",
      models: ["flux1"],
      vlm_models: [],
      loaded_models: ["flux1"],
      inventory: {},
      samplers: [],
      headroom: null,
      npu_used: null,
      npu_cap: null,
      npu_headroom: null,
      shared_secret_missing: false,
      wedged: false,
      error: null,
      details: {},
      probed_at: "2026-12-02T00:00:00Z",
    },
  },
];

describe("UX & 14-font sprint static + helper tests", () => {
  it("lists all 14 bundled fonts and builds CSS font-family strings", () => {
    expect(DEFAULT_BUNDLED_FONTS).toHaveLength(14);
    expect(cssFontFamilyFor("creepster", DEFAULT_BUNDLED_FONTS, "sans-serif")).toBe(
      '"PanelPressFont_creepster", sans-serif'
    );
  });

  it("renders SlotSheet take history strip with all takes and badges", () => {
    const slot = makeSlotWithTwoTakes();
    const project = makeProject(slot);
    const html = renderToStaticMarkup(
      <SlotSheet
        slug={project.slug}
        pageNumber={1}
        slot={slot}
        slotRole="hero"
        engines={ENGINES}
        defaultImageEngineId="dt-local"
        progress={undefined}
        cacheBust={1}
        isDesktop={true}
        project={project}
        onClose={() => {}}
        onSaveSlot={async () => {}}
        onToggleLock={async () => {}}
        onRenderSlot={async () => {}}
        onRecenterCrop={async () => {}}
        onSelectTake={async () => {}}
      />
    );
    expect(html).toContain('data-testid="slot-takes-strip"');
    expect(html).toContain("Takes (2)");
    expect(html).toContain('data-testid="slot-take-r1"');
    expect(html).toContain('data-testid="slot-take-r2"');
    expect(html).toContain("ACTIVE");
    expect(html).toContain("seed 101");
    expect(html).toContain("seed 118");
  });

  it("renders B5Canvas Auto-Avoid Faces button in Letter mode", () => {
    const slot = makeSlotWithTwoTakes();
    const page: Page = {
      page_number: 1,
      template_id: "escalation_hero_insets",
      scene_header: "Act 1",
      cover_meta: null,
      composite_path: null,
      snapshots: [],
      slots: { s1: slot },
    };
    const html = renderToStaticMarkup(
      <B5Canvas
        slug="sprint-demo"
        page={page}
        templateMeta={TEMPLATE_META}
        mode="letter"
        activeSlotId="s1"
        renderProgress={{}}
        engines={ENGINES}
        defaultImageEngineId="dt-local"
        cacheBust={1}
        dialogueFontFamily={cssFontFamilyFor("comic_relief", DEFAULT_BUNDLED_FONTS)}
        sfxFontFamily={cssFontFamilyFor("creepster", DEFAULT_BUNDLED_FONTS)}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );
    expect(html).toContain('data-testid="letter-auto-avoid-btn"');
    expect(html).toContain("Auto-Avoid Faces");
  });

  it("renders TopBar Logs button, TelemetryDrawer, and ProjectModal typography selectors", () => {
    const project = makeProject(makeSlotWithTwoTakes());
    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={project}
        studioView="canvas"
        onChangeView={() => {}}
        dotStatus="online"
        onOpenProjects={() => {}}
        onOpenEngines={() => {}}
        onOpenActivity={() => {}}
      />
    );
    expect(topBarHtml).toContain('data-testid="activity-log-btn"');

    const drawerHtml = renderToStaticMarkup(
      <TelemetryDrawer
        open={true}
        onClose={() => {}}
        activeProject={project}
        onToggleProjectTelemetry={async () => {}}
      />
    );
    expect(drawerHtml).toContain('data-testid="telemetry-drawer"');
    expect(drawerHtml).toContain('data-testid="telemetry-scope-project"');
    expect(drawerHtml).toContain('data-testid="telemetry-scope-all"');
    expect(drawerHtml).toContain('data-testid="telemetry-clear-btn"');

    const modalHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[]}
        activeProject={null}
        templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
        engines={ENGINES}
        fonts={DEFAULT_BUNDLED_FONTS}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(modalHtml).toContain('data-testid="new-project-dialogue-font"');
    expect(modalHtml).toContain('data-testid="new-project-sfx-font"');
    expect(modalHtml).toContain('data-testid="new-project-title-font"');
    expect(modalHtml).toContain("Creepster");
  });
});

// ---------------- Minimal DOM Shim for M4B-3 Stateful Component Tests ----------------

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

type MiniListener = (ev: MiniEvent) => void;

class MiniNode {
  nodeType: number;
  nodeName: string;
  ownerDocument: MiniDocument | null = null;
  parentNode: MiniNode | null = null;
  childNodes: MiniNode[] = [];
  private listeners = new Map<string, MiniListener[]>();

  constructor(nodeType: number, nodeName: string) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
  }
  get firstChild() {
    return this.childNodes[0] ?? null;
  }
  get lastChild() {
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
      for (const item of [...child.childNodes]) {
        this.insertBefore(item, ref);
      }
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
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
  addEventListener(type: string, fn: MiniListener) {
    const list = this.listeners.get(type) ?? [];
    if (!list.includes(fn)) {
      list.push(fn);
      this.listeners.set(type, list);
    }
  }
  removeEventListener(type: string, fn: MiniListener) {
    const list = this.listeners.get(type);
    if (!list) return;
    this.listeners.set(type, list.filter((x) => x !== fn));
  }
  dispatchEvent(ev: MiniEvent): boolean {
    if (!ev.target) ev.target = this;
    let cur: MiniNode | null = this;
    while (cur) {
      ev.currentTarget = cur;
      for (const fn of [...(cur.listeners.get(ev.type) ?? [])]) {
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
  constructor(public data: string) {
    super(8, "#comment");
  }
}

class MiniFragment extends MiniNode {
  constructor() {
    super(11, "#document-fragment");
  }
}

function matchesSelector(el: MiniElement, selector: string): boolean {
  const attrMatch = selector.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (attrMatch) {
    const [, attr, expected] = attrMatch;
    const actual = el.getAttribute(attr);
    return expected === undefined ? actual !== null : actual === expected;
  }
  if (selector.startsWith("#")) return el.id === selector.slice(1);
  return el.tagName.toLowerCase() === selector.toLowerCase();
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
  get id() {
    return this.attributes.get("id") ?? "";
  }
  set id(v: string) {
    this.attributes.set("id", v);
  }
  get className() {
    return this.attributes.get("class") ?? "";
  }
  set className(v: string) {
    this.attributes.set("class", v);
  }
  get type() {
    return this._type;
  }
  set type(v: string) {
    this._type = String(v);
  }
  setAttribute(name: string, val: string) {
    const s = String(val);
    this.attributes.set(name, s);
    if (name === "value") this._value = s;
    if (name === "checked") this._checked = true;
    if (name === "disabled") this.disabled = true;
    if (name === "type") this.type = s;
  }
  getAttribute(name: string) {
    return this.attributes.get(name) ?? null;
  }
  hasAttribute(name: string) {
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
  scrollIntoView() {}
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 };
  }
  get options(): MiniElement[] {
    return this.querySelectorAll("option");
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent(new MiniEvent("click", { bubbles: true, cancelable: true }));
    if (this.tagName === "BUTTON" && (this.getAttribute("type") || "submit") === "submit") {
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
    const out: MiniElement[] = [];
    const visit = (n: MiniNode) => {
      for (const c of n.childNodes) {
        if (c instanceof MiniElement) {
          if (matchesSelector(c, selector)) out.push(c);
          visit(c);
        }
      }
    };
    visit(this);
    return out;
  }
  querySelector(selector: string) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

class MiniHTMLInputElement extends MiniElement {
  override get type() {
    return this.attributes.get("type") ?? this._type;
  }
  override set type(v: string) {
    const s = String(v);
    this._type = s;
    this.attributes.set("type", s);
  }
  get value() {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
  get checked() {
    return this._checked;
  }
  set checked(v: boolean) {
    this._checked = Boolean(v);
  }
}

class MiniHTMLSelectElement extends MiniElement {
  get value() {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
}

class MiniHTMLTextAreaElement extends MiniElement {
  get value() {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v);
  }
}

class MiniDocument extends MiniNode {
  documentElement: MiniElement;
  head: MiniElement;
  body: MiniElement;
  defaultView: unknown = null;
  activeElement: MiniElement | null = null;
  visibilityState = "visible";
  title = "";
  oninput: unknown = null;
  onchange: unknown = null;
  onsubmit: unknown = null;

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
  createElement(tag: string) {
    const lower = tag.toLowerCase();
    const el =
      lower === "input"
        ? new MiniHTMLInputElement(tag)
        : lower === "select"
        ? new MiniHTMLSelectElement(tag)
        : lower === "textarea"
        ? new MiniHTMLTextAreaElement(tag)
        : new MiniElement(tag);
    el.ownerDocument = this;
    return el;
  }
  createElementNS(ns: string, tag: string) {
    const el = new MiniElement(tag, ns);
    el.ownerDocument = this;
    return el;
  }
  createTextNode(text: string) {
    const n = new MiniText(text);
    n.ownerDocument = this;
    return n;
  }
  createComment(text: string) {
    const n = new MiniComment(text);
    n.ownerDocument = this;
    return n;
  }
  createDocumentFragment() {
    const n = new MiniFragment();
    n.ownerDocument = this;
    return n;
  }
  getElementById(id: string) {
    return this.body.querySelector(`#${id}`);
  }
}

interface MockEsInstance {
  url: string;
  readyState: number;
  emit: (eventName: string, payload: Record<string, unknown>, lastEventId?: string) => void;
  close: () => void;
}

function setupMiniDom(): {
  doc: MiniDocument;
  root: Root;
  eventSources: MockEsInstance[];
  cleanup: () => Promise<void>;
} {
  const doc = new MiniDocument();
  const container = doc.createElement("div");
  doc.body.appendChild(container);
  const storage = new Map<string, string>();
  const eventSources: MockEsInstance[] = [];

  class MockEventSource {
    static CLOSED = 2;
    readyState = 1;
    private listeners = new Map<string, Array<(ev: unknown) => void>>();
    constructor(public url: string) {
      eventSources.push(this);
    }
    addEventListener(type: string, fn: (ev: unknown) => void) {
      const list = this.listeners.get(type) ?? [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    removeEventListener(type: string, fn: (ev: unknown) => void) {
      const list = this.listeners.get(type);
      if (!list) return;
      this.listeners.set(
        type,
        list.filter((item) => item !== fn)
      );
    }
    emit(eventName: string, payload: Record<string, unknown>, lastEventId = "") {
      const ev = {
        type: eventName,
        data: JSON.stringify(payload),
        lastEventId,
      };
      for (const fn of this.listeners.get(eventName) ?? []) {
        fn(ev);
      }
    }
    close() {
      this.readyState = 2;
    }
  }
  class MockResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  const fakeWindow = {
    innerWidth: 1280,
    innerHeight: 800,
    document: doc,
    location: { pathname: "/", search: "" },
    history: {
      pushState: () => {},
      replaceState: () => {},
    },
    localStorage: {
      getItem: (k: string) => storage.get(k) ?? null,
      setItem: (k: string, v: string) => storage.set(k, v),
      removeItem: (k: string) => storage.delete(k),
    },
    addEventListener: () => {},
    removeEventListener: () => {},
    HTMLIFrameElement: MiniElement,
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    setInterval: globalThis.setInterval.bind(globalThis),
    clearInterval: globalThis.clearInterval.bind(globalThis),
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
    HTMLIFrameElement: MiniElement,
    SVGElement: MiniElement,
    Event: MiniEvent,
    EventSource: MockEventSource,
    ResizeObserver: MockResizeObserver,
  });

  const root = createRoot(container as unknown as HTMLElement);
  return {
    doc,
    root,
    eventSources,
    cleanup: async () => {
      await act(async () => {
        root.unmount();
      });
    },
  };
}

function setInputValue(el: MiniElement, value: string) {
  el.dispatchEvent(new MiniEvent("focusin", { bubbles: true }));
  const proto =
    el instanceof MiniHTMLTextAreaElement
      ? MiniHTMLTextAreaElement.prototype
      : el instanceof MiniHTMLSelectElement
      ? MiniHTMLSelectElement.prototype
      : MiniHTMLInputElement.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, "value");
  desc?.set?.call(el, value);
  el.dispatchEvent(new MiniEvent("input", { bubbles: true }));
  el.dispatchEvent(new MiniEvent("keyup", { bubbles: true }));
  el.dispatchEvent(new MiniEvent("change", { bubbles: true }));
  el.dispatchEvent(new MiniEvent("focusout", { bubbles: true }));
}

function setCheckboxChecked(el: MiniElement, checked: boolean) {
  const desc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "checked");
  desc?.set?.call(el, checked);
  el.dispatchEvent(new MiniEvent("click", { bubbles: true }));
  el.dispatchEvent(new MiniEvent("change", { bubbles: true }));
}

describe("M4B-3 Genre Chrome, Cast Traits, Qwen 2.1, Chapter Clone & Page Critic", () => {
  const cleanups: Array<() => Promise<void>> = [];

  afterEach(async () => {
    vi.restoreAllMocks();
    while (cleanups.length > 0) {
      const fn = cleanups.pop();
      if (fn) await fn();
    }
  });

  it("renders all 7 genre style presets, page_chrome, tone_harmonization, and preserves 4 starter cards", () => {
    expect(STYLE_STARTER_CARDS).toHaveLength(4);
    const project = makeProject(makeSlotWithTwoTakes());
    const newTabHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[]}
        activeProject={null}
        templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
        engines={ENGINES}
        fonts={DEFAULT_BUNDLED_FONTS}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(newTabHtml).toContain('data-testid="new-project-style-preset"');
    for (const presetId of [
      "color_shonen",
      "bw_noir_manga",
      "cyberpunk_hyperreal",
      "vice_sunset_gta",
      "horror_occult",
      "whimsical_fantasy",
      "slice_of_life_indie",
    ]) {
      expect(newTabHtml).toContain(`value="${presetId}"`);
    }
    expect(newTabHtml).toContain('data-testid="new-project-tone-harmonization"');
    expect(newTabHtml).toContain('data-testid="new-project-chrome-accent"');
    expect(newTabHtml).toContain('data-testid="new-project-chrome-border-style"');
    expect(newTabHtml).toContain('data-testid="new-project-chrome-border-width"');

    const switchTabHtml = renderToStaticMarkup(
      <ProjectModal
        open={true}
        onClose={() => {}}
        projects={[
          {
            slug: project.slug,
            title: project.title,
            subtitle: project.subtitle,
            issue_badge: project.issue_badge,
            page_count: 1,
            autonomy_level: 2,
            updated_at: project.updated_at,
            created_at: project.created_at,
          },
        ]}
        activeProject={project}
        templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
        engines={ENGINES}
        fonts={DEFAULT_BUNDLED_FONTS}
        onSelectProject={() => {}}
        onCreateProject={async () => {}}
        onPatchProject={async () => {}}
      />
    );
    expect(switchTabHtml).toContain('data-testid="project-next-chapter-card"');
    expect(switchTabHtml).toContain('data-testid="project-clone-next-chapter-btn"');
    expect(switchTabHtml).toContain("Start Chapter 2 / Next Chapter");
  });

  it("submits selected genre style_preset & page_chrome and clones Chapter 2 via cloneNextChapter", async () => {
    const dom = setupMiniDom();
    cleanups.push(dom.cleanup);

    const onCreateProject = vi.fn(async () => {});
    const onProjectCloned = vi.fn();
    const project = makeProject(makeSlotWithTwoTakes());
    const ch2Project: ProjectState = {
      ...project,
      slug: "sprint-demo-ch2",
      title: "Sprint Demo Ch. 2",
      issue_badge: "ISSUE #02",
      parent_project_slug: "sprint-demo",
      series_chapter_number: 2,
    };
    const cloneSpy = vi.spyOn(api, "cloneNextChapter").mockResolvedValue({
      ok: true,
      source_slug: "sprint-demo",
      project: ch2Project,
    });
    vi.spyOn(api, "listStylePresets").mockRejectedValue(new Error("offline"));

    await act(async () => {
      dom.root.render(
        <ProjectModal
          open={true}
          onClose={() => {}}
          projects={[]}
          activeProject={null}
          templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
          engines={ENGINES}
          fonts={DEFAULT_BUNDLED_FONTS}
          onSelectProject={() => {}}
          onCreateProject={onCreateProject}
          onPatchProject={async () => {}}
        />
      );
    });

    const presetSelect = dom.doc.body.querySelector('[data-testid="new-project-style-preset"]');
    const titleInput = dom.doc.body.querySelector('[data-testid="new-project-title"]');
    const submitBtn = dom.doc.body.querySelector('[data-testid="create-project-submit"]');
    expect(presetSelect).not.toBeNull();
    expect(titleInput).not.toBeNull();
    expect(submitBtn).not.toBeNull();

    await act(async () => {
      setInputValue(presetSelect!, "horror_occult");
      setInputValue(titleInput!, "Haunted Dock");
    });
    await act(async () => {
      submitBtn!.click();
    });

    expect(onCreateProject).toHaveBeenCalledTimes(1);
    const createdPayload = (onCreateProject.mock.calls as unknown[][])[0][0] as Record<
      string,
      unknown
    >;
    expect(createdPayload.style_preset).toBe("horror_occult");
    expect(createdPayload.tone_harmonization).toBe(true);
    expect(createdPayload.dialogue_font).toBe("patrick_hand");
    expect(createdPayload.sfx_font).toBe("creepster");
    expect(createdPayload.page_chrome).toMatchObject({
      header_accent_color: "#C0392B",
      border_style: "rough_heavy",
      border_width: 6,
    });

    await act(async () => {
      dom.root.render(
        <ProjectModal
          open={true}
          onClose={() => {}}
          projects={[
            {
              slug: project.slug,
              title: project.title,
              subtitle: project.subtitle,
              issue_badge: project.issue_badge,
              page_count: 1,
              autonomy_level: 2,
              updated_at: project.updated_at,
              created_at: project.created_at,
            },
          ]}
          activeProject={project}
          templates={{ escalation_hero_insets: TEMPLATE_META } as Record<any, any>}
          engines={ENGINES}
          fonts={DEFAULT_BUNDLED_FONTS}
          onSelectProject={() => {}}
          onCreateProject={onCreateProject}
          onPatchProject={async () => {}}
          onProjectCloned={onProjectCloned}
        />
      );
    });

    const cloneBtn = dom.doc.body.querySelector('[data-testid="project-clone-next-chapter-btn"]');
    expect(cloneBtn).not.toBeNull();
    await act(async () => {
      cloneBtn!.click();
    });
    expect(cloneSpy).toHaveBeenCalledWith("sprint-demo", {
      carry_character_states: true,
    });
    expect(onProjectCloned).toHaveBeenCalledWith(ch2Project);
  });

  it("renders and updates CastBibleModal palette_locks, trait_checklist, qwen_image_2.1_q8p.ckpt toggle, and location ambient_mood", async () => {
    const base = makeProject(makeSlotWithTwoTakes());
    const projectWithCastAndLoc: ProjectState = {
      ...base,
      cast: {
        hero: {
          id: "hero",
          name: "Kai",
          canonical_hair_lock: "spiky black hair with crimson streak",
          palette_locks: ["crimson hair streak", "navy trenchcoat"],
          negative_hair_bans: ["blonde hair"],
          default_wardrobe: "navy trenchcoat",
          accessories: "brass compass",
          lora_name: null,
          lora_strength: 0.75,
          sheet_paths: ["cast/hero_sheet.png"],
          variant_sheets: {},
          latest_sheet_qa: {
            passed: false,
            score: 64,
            vlm_mode: "vision_critic",
            vlm_model: "qwen-vl",
            layout_ok: true,
            studio_background_ok: true,
            full_body_ok: true,
            trait_adherence_ok: false,
            hair_lock_ok: true,
            palette_lock_ok: false,
            artifact_blotch_free_ok: true,
            trait_checklist: {
              hair_color_streak_ok: true,
              costume_palette_ok: false,
              artifact_blotches_free_ok: true,
            },
            view_consistency_ok: true,
            art_quality_ok: true,
            width: 832,
            height: 1216,
            studio_bg_cv_ok: true,
            defects: ["costume_palette_mismatch"],
            reroll_recommended: true,
            notes: "Jacket should be navy.",
            sheet_path: "cast/hero_sheet.png",
          },
        },
      },
      locations: {
        canal_dock: {
          id: "canal_dock",
          name: "Canal Dock",
          visual_description: "Wet concrete pier",
          lighting_mood: "cyan neon rain",
          ambient_mood: "rainy neon dock",
          art_style: "",
          sheet_paths: [],
          notes: "",
        },
      },
    };

    const ssrHtml = renderToStaticMarkup(
      <CastBibleModal
        open={true}
        onClose={() => {}}
        project={projectWithCastAndLoc}
        engines={ENGINES}
        cacheBust={1}
        onSaveCast={async () => {}}
        onGenerateCastSheet={async () => {}}
        onRemoveCastSheet={async () => {}}
      />
    );
    expect(ssrHtml).toContain('data-testid="cast-palette-locks-hero"');
    expect(ssrHtml).toContain("crimson hair streak, navy trenchcoat");
    expect(ssrHtml).toContain('data-testid="cast-sheet-trait-checklist-hero"');
    expect(ssrHtml).toContain("hair_color_streak_ok: OK");
    expect(ssrHtml).toContain("costume_palette_ok: FAIL");
    expect(ssrHtml).toContain("artifact_blotches_free_ok: OK");
    expect(ssrHtml).toContain('data-testid="cast-use-qwen-charsheet-toggle"');
    expect(ssrHtml).toContain("qwen_image_2.1_q8p.ckpt");
    expect(ssrHtml).toContain('data-testid="cast-location-ambient-canal_dock"');
    expect(ssrHtml).toContain("rainy neon dock");

    const dom = setupMiniDom();
    cleanups.push(dom.cleanup);
    const onSaveCast = vi.fn(async () => {});
    const onGenerateCastSheet = vi.fn(async () => {});
    const onProjectUpdated = vi.fn();
    const upsertLocSpy = vi.spyOn(api, "upsertLocation").mockResolvedValue({
      ...projectWithCastAndLoc,
      locations: {
        canal_dock: {
          ...projectWithCastAndLoc.locations!.canal_dock,
          ambient_mood: "foghorn harbor rain",
        },
      },
    });

    await act(async () => {
      dom.root.render(
        <CastBibleModal
          open={true}
          onClose={() => {}}
          project={projectWithCastAndLoc}
          engines={ENGINES}
          cacheBust={1}
          onSaveCast={onSaveCast}
          onGenerateCastSheet={onGenerateCastSheet}
          onRemoveCastSheet={async () => {}}
          onProjectUpdated={onProjectUpdated}
        />
      );
    });

    const qwenCheckbox = dom.doc.body.querySelector('[data-testid="cast-use-qwen-charsheet-toggle"]');
    const paletteTextarea = dom.doc.body.querySelector('[data-testid="cast-palette-locks-hero"]');
    const genBtn = dom.doc.body.querySelector('[data-testid="cast-modal-gen-hero"]');
    expect(qwenCheckbox).not.toBeNull();
    expect(paletteTextarea).not.toBeNull();
    expect(genBtn).not.toBeNull();

    await act(async () => {
      setCheckboxChecked(qwenCheckbox!, true);
      setInputValue(paletteTextarea!, "crimson hair streak, charcoal jacket");
    });
    await act(async () => {
      genBtn!.click();
    });

    expect(onSaveCast).toHaveBeenCalledTimes(1);
    const savedCast = (onSaveCast.mock.calls as unknown[][])[0][0] as Record<
      string,
      { palette_locks?: string[] }
    >;
    expect(savedCast.hero.palette_locks).toEqual(["crimson hair streak", "charcoal jacket"]);
    expect(onGenerateCastSheet).toHaveBeenCalledWith(
      "hero",
      expect.objectContaining({ useQwenCharsheet: true })
    );

    const ambientInput = dom.doc.body.querySelector(
      '[data-testid="cast-location-ambient-canal_dock"]'
    );
    const ambientSaveBtn = dom.doc.body.querySelector(
      '[data-testid="cast-location-ambient-save-canal_dock"]'
    );
    expect(ambientInput).not.toBeNull();
    expect(ambientSaveBtn).not.toBeNull();
    await act(async () => {
      setInputValue(ambientInput!, "foghorn harbor rain");
    });
    await act(async () => {
      ambientSaveBtn!.click();
    });
    expect(upsertLocSpy).toHaveBeenCalledWith(
      "sprint-demo",
      expect.objectContaining({
        id: "canal_dock",
        ambient_mood: "foghorn harbor rain",
      })
    );
    expect(onProjectUpdated).toHaveBeenCalledTimes(1);
  });

  it("wires page.critic_report badge, Run Page Critic action, and cloneNextChapter switching in App", async () => {
    const dom = setupMiniDom();
    cleanups.push(dom.cleanup);

    const ch1 = makeProject(makeSlotWithTwoTakes());
    ch1.pages[0].composite_path = "pages/page_001.png";
    ch1.pages[0].critic_report = {
      passed: false,
      score: 68,
      mode: "deterministic_local",
      vlm_model: null,
      balloon_face_ok: false,
      tail_starburst_bounds_ok: true,
      reading_order_ok: true,
      sfx_spelling_ok: true,
      cross_panel_consistency_ok: true,
      issues: [
        {
          code: "balloon_face_collision",
          severity: "error",
          slot_id: "s1",
          message: "Speech balloon overlaps face",
          details: {},
        },
      ],
      notes: "Adjust balloon position.",
    };
    const ch2: ProjectState = {
      ...ch1,
      slug: "sprint-demo-ch2",
      title: "Sprint Demo Chapter 2",
      issue_badge: "ISSUE #02",
      parent_project_slug: "sprint-demo",
      series_chapter_number: 2,
    };

    vi.spyOn(api, "fetchHealth").mockResolvedValue({
      ok: true,
      version: "1.0",
      schema_version: 1,
      dot_status: "online",
      engines: [],
      koma_templates: { escalation_hero_insets: TEMPLATE_META } as Record<any, any>,
      template_aliases: {},
    });
    vi.spyOn(api, "fetchEngines").mockResolvedValue(ENGINES);
    vi.spyOn(api, "listProjects").mockResolvedValue([
      {
        slug: ch1.slug,
        title: ch1.title,
        subtitle: ch1.subtitle,
        issue_badge: ch1.issue_badge,
        page_count: 1,
        autonomy_level: 2,
        updated_at: ch1.updated_at,
        created_at: ch1.created_at,
      },
    ]);
    const getProjectSpy = vi.spyOn(api, "getProject").mockResolvedValue(ch1);
    vi.spyOn(api, "fetchFonts").mockResolvedValue({
      ok: true,
      fonts: DEFAULT_BUNDLED_FONTS,
      defaults: {
        dialogue_font: "comic_neue",
        sfx_font: "luckiest_guy",
        title_font: "bangers",
      },
    });
    vi.spyOn(api, "fetchChapterStatus").mockResolvedValue(null);
    vi.spyOn(api, "fetchEngineModels").mockResolvedValue({
      ok: true,
      engine_id: "dt-local",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      active_model: "flux1",
      default_model: "flux1",
      node_agent_configured: false,
      installed_count: 0,
      catalog_count: 0,
      models: [],
      active_downloads: [],
    });
    const criticSpy = vi.spyOn(api, "runPageCritic").mockResolvedValue({
      ok: true,
      page_number: 1,
      critic_report: {
        passed: true,
        score: 96,
        mode: "vlm_hybrid",
        vlm_model: "qwen-vl",
        balloon_face_ok: true,
        tail_starburst_bounds_ok: true,
        reading_order_ok: true,
        sfx_spelling_ok: true,
        cross_panel_consistency_ok: true,
        issues: [],
        notes: "Spread looks clean.",
      },
    });
    vi.spyOn(api, "cloneNextChapter").mockResolvedValue({
      ok: true,
      source_slug: "sprint-demo",
      project: ch2,
    });
    vi.spyOn(api, "listStylePresets").mockRejectedValue(new Error("offline"));

    await act(async () => {
      dom.root.render(<App />);
    });
    await act(async () => {
      await Promise.resolve();
    });

    const badge = dom.doc.body.querySelector('[data-testid="page-critic-badge"]');
    expect(badge).not.toBeNull();
    expect(badge!.textContent).toContain("ISSUES");
    expect(badge!.textContent).toContain("68/100");
    expect(badge!.textContent).toContain("1 issue");

    // Live SSE "page.critic_completed" updates page.critic_report immediately
    getProjectSpy.mockRejectedValueOnce(new Error("transient"));
    const activeEs = dom.eventSources[dom.eventSources.length - 1];
    expect(activeEs).toBeDefined();
    await act(async () => {
      activeEs.emit(
        "page.critic_completed",
        {
          project_slug: "sprint-demo",
          page_number: 1,
          report: {
            passed: true,
            score: 89,
            mode: "deterministic_local",
            vlm_model: null,
            balloon_face_ok: true,
            tail_starburst_bounds_ok: true,
            reading_order_ok: true,
            sfx_spelling_ok: true,
            cross_panel_consistency_ok: true,
            issues: [],
            notes: "Updated via SSE.",
          },
        },
        "critic_ev_1"
      );
    });
    expect(dom.doc.body.querySelector('[data-testid="page-critic-badge"]')!.textContent).toContain(
      "PASS · 89/100 (0 issues)"
    );

    const runCriticBtn = dom.doc.body.querySelector('[data-testid="run-page-critic-btn"]');
    expect(runCriticBtn).not.toBeNull();
    await act(async () => {
      runCriticBtn!.click();
    });
    expect(criticSpy).toHaveBeenCalledWith("sprint-demo", 1, { use_vlm: true });
    expect(dom.doc.body.querySelector('[data-testid="page-critic-badge"]')!.textContent).toContain(
      "PASS · 96/100 (0 issues)"
    );

    const projSelector = dom.doc.body.querySelector('[data-testid="project-selector-btn"]');
    expect(projSelector).not.toBeNull();
    await act(async () => {
      projSelector!.click();
    });
    const cloneBtn = dom.doc.body.querySelector('[data-testid="project-clone-next-chapter-btn"]');
    expect(cloneBtn).not.toBeNull();
    await act(async () => {
      cloneBtn!.click();
    });
    await act(async () => {
      await Promise.resolve();
    });
    expect(dom.doc.body.querySelector('[data-testid="project-selector-btn"]')!.textContent).toContain(
      "Sprint Demo Chapter 2"
    );
  });
});

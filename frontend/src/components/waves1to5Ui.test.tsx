import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "../api/client";
import type {
  ActionPlan,
  CastMember,
  EngineEntry,
  Page,
  ProjectState,
  Slot,
  VlmQaReport,
} from "../types/api";
import { CastBibleModal } from "./CastBibleModal";
import { CanvasToolbar } from "./CanvasToolbar";
import { DirectorChatPane } from "./DirectorChatPane";
import { SlotSheet } from "./SlotSheet";

// ---------------- Minimal Node DOM Shim for Stateful React Testing ----------------

class MiniEvent {
  type: string;
  bubbles: boolean;
  cancelable: boolean;
  defaultPrevented = false;
  target: unknown = null;
  currentTarget: unknown = null;
  clientX = 0;
  clientY = 0;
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

function matchesSelector(el: MiniElement, selector: string): boolean {
  const tagAttrMatch = selector.match(/^([a-zA-Z0-9_-]+)\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (tagAttrMatch) {
    const [, tag, attr, expected] = tagAttrMatch;
    if (el.tagName.toLowerCase() !== tag.toLowerCase()) return false;
    const actual = el.getAttribute(attr);
    return expected === undefined ? actual !== null : actual === expected;
  }
  const attrMatch = selector.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
  if (attrMatch) {
    const [, attr, expected] = attrMatch;
    const actual = el.getAttribute(attr);
    return expected === undefined ? actual !== null : actual === expected;
  }
  if (selector.startsWith("#")) {
    return el.id === selector.slice(1);
  }
  return el.tagName.toLowerCase() === selector.toLowerCase();
}

class MiniElement extends MiniNode {
  tagName: string;
  namespaceURI: string;
  attributes = new Map<string, string>();
  style: Record<string, string> = {};
  disabled = false;
  scrollTop = 0;
  scrollHeight = 0;
  clientHeight = 0;
  protected _type = "";
  _value = "";
  _checked = false;

  get type(): string {
    return this._type;
  }
  set type(v: string) {
    this._type = String(v);
  }

  constructor(tagName: string, namespaceURI = "http://www.w3.org/1999/xhtml") {
    super(1, tagName.toUpperCase());
    this.tagName = tagName.toUpperCase();
    this.namespaceURI = namespaceURI;
  }

  get id(): string {
    return this.attributes.get("id") ?? "";
  }
  set id(v: string) {
    this.attributes.set("id", v);
  }
  get className(): string {
    return this.attributes.get("class") ?? "";
  }
  set className(v: string) {
    this.attributes.set("class", v);
  }
  get htmlFor(): string {
    return this.attributes.get("for") ?? "";
  }
  set htmlFor(v: string) {
    this.attributes.set("for", v);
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
    if (name === "type") this.type = s;
  }
  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }
  hasAttribute(name: string): boolean {
    return this.attributes.has(name);
  }
  getAttributeNames(): string[] {
    return [...this.attributes.keys()];
  }
  removeAttribute(name: string) {
    this.attributes.delete(name);
    if (name === "checked") this._checked = false;
    if (name === "disabled") this.disabled = false;
  }

  setPointerCapture() {}
  releasePointerCapture() {}
  attachEvent() {}
  detachEvent() {}
  scrollIntoView() {}
  focus() {}
  blur() {}

  click() {
    if (this.disabled) return;
    this.dispatchEvent(new MiniEvent("click", { bubbles: true, cancelable: true }));
  }

  getBoundingClientRect() {
    return { left: 100, top: 50, right: 500, bottom: 350, width: 400, height: 300 };
  }

  set innerHTML(html: string) {
    if (!html) {
      this.childNodes = [];
    }
  }
  get innerHTML(): string {
    return "";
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
  override get type(): string {
    return this.attributes.get("type") ?? this._type;
  }
  override set type(v: string) {
    const s = String(v);
    this._type = s;
    this.attributes.set("type", s);
  }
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

class MockResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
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
  addEventListener() {}
  removeEventListener() {}
}

function setInputValue(inputEl: MiniElement, value: string) {
  inputEl.dispatchEvent(new MiniEvent("focusin", { bubbles: true }));
  const protoDesc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "value");
  protoDesc?.set?.call(inputEl, value);
  inputEl.dispatchEvent(new MiniEvent("input", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("keyup", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("focusout", { bubbles: true }));
}

function setSelectValue(el: MiniElement, value: string) {
  const protoDesc = Object.getOwnPropertyDescriptor(MiniHTMLSelectElement.prototype, "value");
  protoDesc?.set?.call(el, value);
  el.dispatchEvent(new MiniEvent("change", { bubbles: true }));
}

// ---------------- Clean-Room SFW Fixtures ----------------

function makeQaReport(overrides: Partial<VlmQaReport> = {}): VlmQaReport {
  return {
    passed: true,
    score: 90,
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
    mean_luma: 125.0,
    std_luma: 40.0,
    edge_energy: 18.0,
    face_bbox: null,
    eye_band_bbox: null,
    all_face_bboxes: [],
    all_eye_band_bboxes: [],
    tail_target: null,
    face_detection_method: null,
    face_confidence: null,
    recommended_crop_center: [0.5, 0.4],
    defects: [],
    reroll_recommended: false,
    notes: "Clean render.",
    ...overrides,
  };
}

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["Kael courier", "cobalt messenger jacket", "holding brass compass", "lantern alley"],
    negative_prompt: "extra fingers",
    character_profile_ids: ["kael"],
    character_states: {},
    reference_images: [],
    lora_name: null,
    lora_strength: 0.75,
    crop_center: [0.5, 0.4],
    approval_state: "draft",
    locked: false,
    active_render_id: "ren_1",
    renders: [
      {
        render_id: "ren_1",
        image_path: "renders/p1_s1_r1.png",
        crop_512_path: "renders/p1_s1_r1_512.png",
        width: 1024,
        height: 1024,
        seed: 4242,
        engine_id: "local-image",
        model: "nova_anime_xl.ckpt",
        sampler: "DPM++ 2M",
        steps: 24,
        cfg_scale: 5.5,
        is_inpaint: false,
        qa_report: makeQaReport(),
        resolved_cast_ids: ["kael"],
        reference_images_used: ["cast/kael_portrait.png"],
        compiled_prompt: "Kael courier, cobalt messenger jacket, lantern alley",
        compiled_negative_prompt: "extra fingers, blurry",
        used_reference_labels: ["Kael (portrait)"],
        cast_wardrobe_override_mode: { kael: "canonical" },
        created_at: "2026-12-10T00:00:00Z",
      },
    ],
    balloons: [
      {
        id: "bal_1",
        speaker: "Kael",
        text: "The clocktower signal just lit up!",
        style: "speech",
        position: "auto",
        coords: null,
        lock_coords: false,
        tail_target: null,
      },
    ],
    captions: [],
    sfx: [],
    seed: 4242,
    engine_id: "local-image",
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
    ...overrides,
  };
}

function makeCastMember(overrides: Partial<CastMember> = {}): CastMember {
  return {
    id: "kael",
    name: "Kael",
    canonical_hair_lock: "short tousled copper hair, amber eyes",
    default_wardrobe: "cobalt messenger jacket, satchel",
    accessories: "brass compass",
    negative_hair_bans: [],
    art_style: "1980s cel",
    sheet_layout: "portrait",
    sheet_pose: "a_pose",
    sheet_notes: "",
    lora_name: null,
    lora_strength: 0.75,
    sheet_paths: ["cast/kael_portrait.png"],
    variant_sheets: {},
    sheet_generation_count: 1,
    sheet_engine_id: "local-image",
    sheet_model: "nova_anime_xl.ckpt",
    wardrobe_states: {},
    ...overrides,
  };
}

function makeProject(overrides: Partial<ProjectState> = {}): ProjectState {
  const slot1 = makeSlot();
  const slot2 = makeSlot({
    slot_id: "s2",
    panel_id: "p1_s2",
    active_render_id: null,
    renders: [],
    balloons: [],
  });
  const page1: Page = {
    page_number: 1,
    template_id: "establishing_5panel",
    scene_header: "Clocktower Square",
    cover_meta: null,
    composite_path: null,
    slots: { s1: slot1, s2: slot2 },
    snapshots: [],
  };
  return {
    schema_version: 1,
    slug: "clocktower-chronicles",
    title: "Clocktower Chronicles",
    subtitle: "",
    issue_badge: "ISSUE #1",
    synopsis: "",
    style_preset: "cel_noir",
    director_notes: "",
    writing_pacing: "co_write",
    autonomy_level: 3,
    default_image_engine_id: "local-image",
    default_writer_engine_id: "local-writer",
    cast_sheet_engine_id: "local-image",
    cast_sheet_model: "nova_anime_xl.ckpt",
    cast: {
      kael: makeCastMember(),
    },
    locations: {},
    pages: [page1],
    chat_history: [],
    chat_threads: [],
    active_thread_id: "thr_main",
    action_plans: [],
    pdf_path: null,
    continuity_sheet_path: null,
    telemetry_enabled: false,
    created_at: "2026-12-10T00:00:00Z",
    updated_at: "2026-12-10T00:00:00Z",
    ...overrides,
  };
}

function makeProbeResult(
  engineId: string,
  adapter: EngineEntry["adapter"],
  activeModel: string | null = null
): EngineEntry["last_probe"] {
  return {
    engine_id: engineId,
    adapter,
    status: "online",
    online: true,
    url: null,
    protocol: null,
    active_model: activeModel,
    models: activeModel ? [activeModel] : [],
    vlm_models: [],
    loaded_models: [],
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
    probed_at: "2026-12-10T00:00:00Z",
  };
}

const SAMPLE_ENGINES: EngineEntry[] = [
  {
    id: "local-image",
    name: "Local Draw Engine",
    role: "image",
    adapter: "draw_things_grpc",
    enabled: true,
    endpoint: "127.0.0.1:7859",
    secret_env: null,
    api_key_env: null,
    default_model: "nova_anime_xl.ckpt",
    npu_cap_pct: 80,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: makeProbeResult("local-image", "draw_things_grpc", "nova_anime_xl.ckpt"),
    approval: null,
  },
  {
    id: "alt-image",
    name: "Secondary Image Engine",
    role: "image",
    adapter: "comfyui",
    enabled: true,
    endpoint: "127.0.0.1:8188",
    secret_env: null,
    api_key_env: null,
    default_model: "flux_dev_fp8.safetensors",
    npu_cap_pct: 80,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: makeProbeResult("alt-image", "comfyui", "flux_dev_fp8.safetensors"),
    approval: null,
  },
  {
    id: "local-writer",
    name: "Local Writer",
    role: "writer",
    adapter: "mlx_local",
    enabled: true,
    endpoint: null,
    secret_env: null,
    api_key_env: null,
    default_model: "qwen-writer-7b",
    npu_cap_pct: 80,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: makeProbeResult("local-writer", "mlx_local", "qwen-writer-7b"),
    approval: null,
  },
];

// ---------------- DOM Test Harness ----------------

interface Harness {
  root: Root;
  container: MiniElement;
  cleanup: () => Promise<void>;
}

const activeCleanups: Array<() => Promise<void>> = [];

async function setupDom(): Promise<Harness> {
  const doc = new MiniDocument();
  const container = doc.createElement("div");
  doc.body.appendChild(container);

  const prevGlobals = {
    document: (globalThis as Record<string, unknown>).document,
    window: (globalThis as Record<string, unknown>).window,
    Element: (globalThis as Record<string, unknown>).Element,
    HTMLElement: (globalThis as Record<string, unknown>).HTMLElement,
    HTMLInputElement: (globalThis as Record<string, unknown>).HTMLInputElement,
    HTMLSelectElement: (globalThis as Record<string, unknown>).HTMLSelectElement,
    HTMLTextAreaElement: (globalThis as Record<string, unknown>).HTMLTextAreaElement,
    HTMLIFrameElement: (globalThis as Record<string, unknown>).HTMLIFrameElement,
    SVGElement: (globalThis as Record<string, unknown>).SVGElement,
    Event: (globalThis as Record<string, unknown>).Event,
    ResizeObserver: (globalThis as Record<string, unknown>).ResizeObserver,
    Node: (globalThis as Record<string, unknown>).Node,
    IS_REACT_ACT_ENVIRONMENT: (globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT,
  };

  const winObj: Record<string, unknown> = {
    document: doc,
    location: { pathname: "/", search: "" },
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
    setInterval: globalThis.setInterval.bind(globalThis),
    clearInterval: globalThis.clearInterval.bind(globalThis),
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  doc.defaultView = winObj;

  Object.assign(globalThis, {
    document: doc,
    window: winObj,
    Element: MiniElement,
    HTMLElement: MiniElement,
    HTMLInputElement: MiniHTMLInputElement,
    HTMLSelectElement: MiniHTMLSelectElement,
    HTMLTextAreaElement: MiniHTMLTextAreaElement,
    HTMLIFrameElement: MiniHTMLIFrameElement,
    SVGElement: MiniElement,
    Event: MiniEvent,
    ResizeObserver: MockResizeObserver,
    Node: MiniNode,
    IS_REACT_ACT_ENVIRONMENT: true,
  });

  const root = createRoot(container as unknown as HTMLElement);
  const cleanup = async () => {
    await act(async () => {
      root.unmount();
    });
    for (const [k, v] of Object.entries(prevGlobals)) {
      if (v === undefined) {
        delete (globalThis as Record<string, unknown>)[k];
      } else {
        (globalThis as Record<string, unknown>)[k] = v;
      }
    }
  };
  activeCleanups.push(cleanup);
  return { root, container, cleanup };
}

afterEach(async () => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  while (activeCleanups.length > 0) {
    const fn = activeCleanups.pop();
    if (fn) await fn();
  }
});

// ---------------- Wave 1–4 UI Tests ----------------

describe("Waves 1-4 UI coverage", () => {
  it("Wave 1 SlotSheet: shows pre-render reference strip, missing/turnaround warnings, and collapsible Last Render Receipt", async () => {
    const harness = await setupDom();
    const project = makeProject({
      cast: {
        kael: makeCastMember(),
        mina: makeCastMember({
          id: "mina",
          name: "Mina",
          sheet_paths: ["cast/mina_turnaround_sheet.png"],
          latest_sheet_qa: {
            passed: true,
            score: 88,
            vlm_mode: "vision_critic",
            vlm_model: "qwen-vl",
            effective_layout: "turnaround",
            layout_ok: true,
            studio_background_ok: true,
            full_body_ok: true,
            trait_adherence_ok: true,
            view_consistency_ok: true,
            art_quality_ok: true,
            width: 1344,
            height: 768,
            studio_bg_cv_ok: true,
            defects: [],
            reroll_recommended: false,
            notes: "3-view sheet",
          },
        }),
        bram: makeCastMember({
          id: "bram",
          name: "Bram",
          sheet_paths: [],
        }),
      },
    });
    const slot = makeSlot({
      character_profile_ids: ["kael", "mina", "bram"],
      renders: [
        {
          ...makeSlot().renders[0],
          resolved_cast_ids: ["kael", "mina"],
          reference_images_used: [
            "cast/kael_portrait.png",
            "cast/mina_turnaround_sheet.png",
          ],
          used_reference_labels: ["Kael", "Mina (turnaround)"],
          compiled_prompt: "Kael and Mina on clocktower parapet",
          compiled_negative_prompt: "extra limbs, watermark",
          cast_wardrobe_override_mode: { kael: "canonical", mina: "state:raincoat" },
        },
      ],
    });

    await act(async () => {
      harness.root.render(
        <SlotSheet
          slug={project.slug}
          pageNumber={1}
          slot={slot}
          slotRole="Establishing Beat"
          engines={SAMPLE_ENGINES}
          defaultImageEngineId="local-image"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          project={project}
          onClose={vi.fn()}
          onSaveSlot={vi.fn(async () => {})}
          onToggleLock={vi.fn(async () => {})}
          onRenderSlot={vi.fn(async () => {})}
          onRecenterCrop={vi.fn(async () => {})}
        />
      );
    });

    // Pre-render strip & warnings
    const strip = harness.container.querySelector('[data-testid="slot-prerefs-strip"]');
    expect(strip).not.toBeNull();
    expect(strip!.textContent).toContain("Next Render References (3)");
    expect(strip!.textContent).toContain("Cast: Kael, Mina, Bram");

    const warning = harness.container.querySelector('[data-testid="slot-prerefs-warning"]');
    expect(warning).not.toBeNull();
    expect(warning!.textContent).toContain("Turnaround composite fallback");
    expect(warning!.textContent).toContain("Missing sheet for Bram.");

    // Collapsible Last Render Receipt starts collapsed
    const receipt = harness.container.querySelector('[data-testid="slot-render-receipt"]');
    const toggle = harness.container.querySelector('[data-testid="slot-render-receipt-toggle"]');
    expect(receipt).not.toBeNull();
    expect(toggle).not.toBeNull();
    expect(toggle!.getAttribute("aria-expanded")).toBe("false");
    expect(toggle!.textContent).toContain("(2 cast · 2 ref)");
    expect(harness.container.querySelector('[data-testid="slot-render-receipt-body"]')).toBeNull();

    // Expand Last Render Receipt and verify receipt fields
    await act(async () => {
      toggle!.click();
    });
    expect(toggle!.getAttribute("aria-expanded")).toBe("true");
    const body = harness.container.querySelector('[data-testid="slot-render-receipt-body"]');
    expect(body).not.toBeNull();
    expect(body!.textContent).toContain("Kael (kael) · canonical");
    expect(body!.textContent).toContain("Mina (mina) · state:raincoat");
    expect(body!.textContent).toContain("cast/kael_portrait.png");
    expect(body!.textContent).toContain("cast/mina_turnaround_sheet.png");
    expect(body!.textContent).toContain("Kael and Mina on clocktower parapet");
    expect(body!.textContent).toContain("extra limbs, watermark");
    expect(body!.querySelector('[data-testid="slot-receipt-copy-prompt"]')).not.toBeNull();
    expect(body!.querySelector('[data-testid="slot-receipt-copy-negative"]')).not.toBeNull();
  });

  it("Wave 2 CastBibleModal: displays style consistency banner, rerolls mismatched sheets, and manages wardrobe states", async () => {
    const harness = await setupDom();
    vi.spyOn(api, "fetchEngineModels").mockResolvedValue({
      ok: true,
      engine_id: "local-image",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      active_model: "nova_anime_xl.ckpt",
      default_model: "nova_anime_xl.ckpt",
      node_agent_configured: false,
      installed_count: 1,
      catalog_count: 1,
      active_downloads: [],
      models: [
        {
          file: "nova_anime_xl.ckpt",
          name: "Nova Anime XL",
          family: "sdxl",
          asset_kind: "checkpoint",
          media_type: "image",
          installed: true,
          loaded: true,
          source: "installed",
        },
      ],
    });

    const project = makeProject({
      cast_sheet_engine_id: "local-image",
      cast_sheet_model: "nova_anime_xl.ckpt",
      cast: {
        kael: makeCastMember({
          id: "kael",
          name: "Kael",
          sheet_engine_id: "local-image",
          sheet_model: "nova_anime_xl.ckpt",
          wardrobe_states: {
            raincoat: {
              id: "raincoat",
              label: "Storm Trench",
              wardrobe: "yellow oilskin raincoat",
              accessories: "storm lantern",
              sheet_notes: "",
              sheet_paths: ["cast/kael_raincoat.png"],
              latest_sheet_qa: null,
            },
          },
        }),
        mina: makeCastMember({
          id: "mina",
          name: "Mina",
          sheet_paths: ["cast/mina_portrait.png"],
          sheet_engine_id: "alt-image",
          sheet_model: "flux_dev_fp8.safetensors",
          wardrobe_states: {},
        }),
      },
    });

    let currentProject = project;
    const onGenerateCastSheet = vi.fn(async () => {});
    const renderCastModal = () => {
      harness.root.render(
        <CastBibleModal
          open={true}
          onClose={vi.fn()}
          project={currentProject}
          engines={SAMPLE_ENGINES}
          cacheBust={1}
          onSaveCast={onSaveCast}
          onGenerateCastSheet={onGenerateCastSheet}
          onRemoveCastSheet={vi.fn(async () => {})}
        />
      );
    };
    const onSaveCast = vi.fn(async (nextCast: Record<string, CastMember>) => {
      currentProject = { ...currentProject, cast: nextCast };
      renderCastModal();
    });

    await act(async () => {
      renderCastModal();
    });

    // Style consistency banner & 1-click Re-roll Mismatched Sheets (targets only Mina)
    const banner = harness.container.querySelector('[data-testid="cast-style-consistency-banner"]');
    expect(banner).not.toBeNull();
    expect(banner!.textContent).toContain("Style: cel_noir");
    expect(banner!.textContent).toContain("1 character sheet(s) use a different engine/model (Mina)");

    const rerollBtn = harness.container.querySelector(
      '[data-testid="cast-reroll-mismatched-btn"]'
    )!;
    expect(rerollBtn.textContent).toContain("Re-roll Mismatched Sheets");
    await act(async () => {
      rerollBtn.click();
    });
    expect(onGenerateCastSheet).toHaveBeenCalledTimes(1);
    expect(onGenerateCastSheet).toHaveBeenCalledWith(
      "mina",
      expect.objectContaining({
        engineId: "local-image",
        model: "nova_anime_xl.ckpt",
      })
    );

    // Wardrobe states CRUD: add a new look state on Mina and generate look sheet
    const minaStates = harness.container.querySelector('[data-testid="cast-wardrobe-states-mina"]')!;
    expect(minaStates.textContent).toContain("Outfits / Looks (0)");
    await act(async () => {
      harness.container.querySelector('[data-testid="cast-add-state-btn-mina"]')!.click();
    });

    await act(async () => {
      setInputValue(
        harness.container.querySelector('[data-testid="cast-new-state-label-mina"]')!,
        "Gala Coat"
      );
      setInputValue(
        harness.container.querySelector('[data-testid="cast-new-state-id-mina"]')!,
        "gala_coat"
      );
      setInputValue(
        harness.container.querySelector('[data-testid="cast-new-state-wardrobe-mina"]')!,
        "emerald velvet evening coat"
      );
    });

    await act(async () => {
      harness.container.querySelector('[data-testid="cast-save-new-state-mina"]')!.click();
    });

    expect(
      harness.container.querySelector('[data-testid="cast-wardrobe-state-mina-gala_coat"]')
    ).not.toBeNull();
    expect(minaStates.textContent).toContain("Outfits / Looks (1)");

    // Generate Look Sheet auto-saves dirty cast and calls onGenerateCastSheet with stateId
    await act(async () => {
      harness.container
        .querySelector('[data-testid="cast-gen-state-sheet-mina-gala_coat"]')!
        .click();
    });
    expect(onSaveCast).toHaveBeenCalledTimes(1);
    expect(onGenerateCastSheet).toHaveBeenCalledWith(
      "mina",
      expect.objectContaining({ stateId: "gala_coat" })
    );

    // Delete look state removes it from draft
    await act(async () => {
      harness.container.querySelector('[data-testid="cast-delete-state-mina-gala_coat"]')!.click();
    });
    expect(
      harness.container.querySelector('[data-testid="cast-wardrobe-state-mina-gala_coat"]')
    ).toBeNull();
  });

  it("Wave 2 SlotSheet: renders per-slot outfit/look selector, updates pre-render refs, and saves character_states", async () => {
    const harness = await setupDom();
    const project = makeProject({
      cast: {
        kael: makeCastMember({
          wardrobe_states: {
            raincoat: {
              id: "raincoat",
              label: "Storm Trench",
              wardrobe: "yellow oilskin raincoat",
              accessories: "lantern",
              sheet_notes: "",
              sheet_paths: ["cast/kael_raincoat.png"],
              latest_sheet_qa: null,
            },
          },
        }),
      },
    });
    const slot = makeSlot({ character_profile_ids: ["kael"], character_states: {} });
    const onSaveSlot = vi.fn(async () => {});

    await act(async () => {
      harness.root.render(
        <SlotSheet
          slug={project.slug}
          pageNumber={1}
          slot={slot}
          slotRole="Establishing"
          engines={SAMPLE_ENGINES}
          defaultImageEngineId="local-image"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          project={project}
          onClose={vi.fn()}
          onSaveSlot={onSaveSlot}
          onToggleLock={vi.fn(async () => {})}
          onRenderSlot={vi.fn(async () => {})}
          onRecenterCrop={vi.fn(async () => {})}
        />
      );
    });

    const stateSelect = harness.container.querySelector('[data-testid="slot-cast-state-kael"]');
    expect(stateSelect).not.toBeNull();
    expect(stateSelect!.textContent).toContain("Default Look");
    expect(stateSelect!.textContent).toContain("Storm Trench");

    await act(async () => {
      setSelectValue(stateSelect!, "raincoat");
    });

    const strip = harness.container.querySelector('[data-testid="slot-prerefs-strip"]')!;
    expect(strip.textContent).toContain("Kael (raincoat)");

    await act(async () => {
      harness.container.querySelector('[data-testid="slot-save-btn"]')!.click();
    });
    expect(onSaveSlot).toHaveBeenCalledWith(
      1,
      "s1",
      expect.objectContaining({
        character_states: { kael: "raincoat" },
      })
    );
  });

  it("Wave 3 SlotSheet: displays honest CV-only QA badges and supports balloon style, position, and Preview Stage tap-to-aim tail_target", async () => {
    const harness = await setupDom();
    const project = makeProject();

    // Part A: Passing local CV check (no VLM run) -> CV CHECK ONLY + muted "— Not run"
    const cvPassSlot = makeSlot({
      renders: [
        {
          ...makeSlot().renders[0],
          qa_report: makeQaReport({
            passed: true,
            score: 92,
            vlm_mode: "deterministic_local",
            vlm_model: null,
            notes: "Deterministic local check only.",
          }),
        },
      ],
    });

    const onSaveSlot = vi.fn(async () => {});
    const renderWithSlot = async (slotToRender: Slot) => {
      await act(async () => {
        harness.root.render(
          <SlotSheet
            slug={project.slug}
            pageNumber={1}
            slot={slotToRender}
            slotRole="Dialogue"
            engines={SAMPLE_ENGINES}
            defaultImageEngineId="local-image"
            progress={undefined}
            cacheBust={1}
            isDesktop={true}
            project={project}
            onClose={vi.fn()}
            onSaveSlot={onSaveSlot}
            onToggleLock={vi.fn(async () => {})}
            onRenderSlot={vi.fn(async () => {})}
            onRecenterCrop={vi.fn(async () => {})}
          />
        );
      });
    };

    await renderWithSlot(cvPassSlot);
    const passReport = harness.container.querySelector('[data-testid="slot-qa-report"]')!;
    expect(passReport.textContent).toContain("CV CHECK ONLY");
    expect(passReport.textContent).toContain("92/100");
    expect(passReport.textContent).toContain("Local check only (AI visual check not run)");
    expect(passReport.textContent).toContain("— Not run");
    expect(passReport.textContent).not.toContain("PASS");
    expect(passReport.textContent).not.toContain("OK");

    // Part B: Failing CV check (clone detected) -> CV FAIL
    const cvFailSlot = makeSlot({
      renders: [
        {
          ...makeSlot().renders[0],
          qa_report: makeQaReport({
            passed: false,
            score: 48,
            vlm_mode: "deterministic_local",
            vlm_model: null,
            facial_coherence_ok: false,
            defects: ["unexpected_extra_faces_cv"],
            reroll_recommended: true,
          }),
        },
      ],
    });
    await renderWithSlot(cvFailSlot);
    const failReport = harness.container.querySelector('[data-testid="slot-qa-report"]')!;
    expect(failReport.textContent).toContain("CV FAIL");
    expect(failReport.textContent).toContain("48/100");
    expect(failReport.textContent).toContain("Redraw Suggested");
    expect(failReport.textContent).toContain("— Not run");

    // Part C: Balloon style, position, and inline Preview Stage tap-to-aim tail_target + reset
    const styleSel = harness.container.querySelector('[data-testid="balloon-style-0"]')!;
    const posSel = harness.container.querySelector('[data-testid="balloon-position-0"]')!;
    const aimBtn = harness.container.querySelector('[data-testid="balloon-aim-tail-0"]')!;
    const resetBtn = harness.container.querySelector('[data-testid="balloon-reset-tail-0"]')!;

    expect(resetBtn.disabled).toBe(true); // initially null -> disabled
    await act(async () => {
      setSelectValue(styleSel, "shout");
      setSelectValue(posSel, "top_right");
      aimBtn.click();
    });

    expect(harness.container.querySelector('[data-testid="slot-aim-tail-banner"]')).not.toBeNull();
    expect(aimBtn.textContent).toContain("Tap Preview");

    // Preview stage rect is { left: 100, top: 50, width: 400, height: 300 }.
    // Tapping at clientX=300, clientY=200 => [(300-100)/400, (200-50)/300] = [0.5, 0.5]
    const previewStage = harness.container.querySelector('[data-testid="slot-preview-stage"]')!;
    await act(async () => {
      previewStage.dispatchEvent(
        new MiniEvent("click", { bubbles: true, cancelable: true, clientX: 300, clientY: 200 })
      );
    });

    expect(harness.container.querySelector('[data-testid="slot-aim-tail-banner"]')).toBeNull();
    expect(harness.container.textContent).toContain("Tail: [0.50, 0.50]");
    expect(resetBtn.disabled).toBe(false);

    // Save persists style, position, and aimed tail_target
    await act(async () => {
      harness.container.querySelector('[data-testid="slot-save-btn"]')!.click();
    });
    expect(onSaveSlot).toHaveBeenCalledWith(
      1,
      "s1",
      expect.objectContaining({
        balloons: [
          expect.objectContaining({
            style: "shout",
            position: "top_right",
            tail_target: [0.5, 0.5],
          }),
        ],
      })
    );

    // Reset clears tail_target back to null ("Tail: Auto")
    await act(async () => {
      resetBtn.click();
    });
    expect(harness.container.textContent).toContain("Tail: Auto");
    expect(resetBtn.disabled).toBe(true);
  });

  it("Wave 4 DirectorChatPane: enforces sendingRef lock, live elapsed timer, Co-Write toggle, AUTO-APPLIED badge, and Vision Context pill", async () => {
    vi.useFakeTimers();
    const harness = await setupDom();

    const autoAppliedPlan: ActionPlan = {
      plan_id: "plan_auto_l4",
      summary: "Updated Kael's dialogue and rendered P1 S1",
      autonomy_level: 4,
      requires_approval: false,
      approval_reasons: [],
      status: "applied",
      created_at: "2026-12-10T00:00:00Z",
      actions: [
        {
          action_id: "act_1",
          kind: "edit_text_prompt",
          target_page: 1,
          target_slot_id: "s1",
          summary: "Update balloon",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          diff_preview: {},
          tool_name: "update_panel_slot",
          tool_args: {},
        },
      ],
    };
    const manualAppliedPlan: ActionPlan = {
      ...autoAppliedPlan,
      plan_id: "plan_manual_l2",
      autonomy_level: 2,
      requires_approval: true,
      summary: "Manual L2 edit applied",
    };

    const project = makeProject({
      autonomy_level: 3,
      writing_pacing: "co_write",
      action_plans: [manualAppliedPlan, autoAppliedPlan],
    });

    let resolveChat!: () => void;
    const onSendChat = vi.fn(
      () =>
        new Promise<void>((res) => {
          resolveChat = res;
        })
    );
    const onChangeWritingPacing = vi.fn(async () => {});
    const onToggleAttachActiveSlotImage = vi.fn();

    const renderPane = async (opts: {
      activeSlotId?: string | null;
      attachActiveSlotImage?: boolean;
      streamActive?: boolean;
    }) => {
      await act(async () => {
        harness.root.render(
          <DirectorChatPane
            project={project}
            engines={SAMPLE_ENGINES}
            activePageNumber={1}
            activeSlotId={opts.activeSlotId ?? "s1"}
            attachActiveSlotImage={opts.attachActiveSlotImage ?? true}
            onToggleAttachActiveSlotImage={onToggleAttachActiveSlotImage}
            lastPlanPreview={null}
            showrunnerStream={{
              active: opts.streamActive ?? false,
              currentStep: 1,
              thoughts: [],
              tokens: "",
              toolCalls: [],
              latestPlan: null,
              autoApplied: false,
            }}
            onChangeAutonomy={vi.fn(async () => {})}
            onChangeWriterEngine={vi.fn(async () => {})}
            onChangeWritingPacing={onChangeWritingPacing}
            onSendChat={onSendChat}
          />
        );
      });
    };

    await renderPane({ activeSlotId: "s1", attachActiveSlotImage: true, streamActive: false });

    // 1. AUTO-APPLIED vs APPLIED badges on ActionPlanCard
    const badges = harness.container.querySelectorAll(
      '[data-testid="action-plan-auto-applied-badge"]'
    );
    expect(badges.map((b) => b.textContent)).toEqual(["APPLIED", "AUTO-APPLIED"]);

    // 2. Writing Pacing Toggle (Co-Write default -> Full Issue)
    const coWriteBtn = harness.container.querySelector('[data-testid="writing-pacing-co-write"]')!;
    const fullIssueBtn = harness.container.querySelector(
      '[data-testid="writing-pacing-full-issue"]'
    )!;
    expect(coWriteBtn.getAttribute("aria-pressed")).toBe("true");
    expect(fullIssueBtn.getAttribute("aria-pressed")).toBe("false");

    await act(async () => {
      fullIssueBtn.click();
    });
    expect(onChangeWritingPacing).toHaveBeenCalledWith("full_issue");
    expect(fullIssueBtn.getAttribute("aria-pressed")).toBe("true");

    // 3. Vision Context Pill (attached -> toggle off -> unrendered slot)
    const visionPill = harness.container.querySelector(
      '[data-testid="director-vision-context-pill"]'
    )!;
    expect(visionPill.getAttribute("aria-pressed")).toBe("true");
    expect(visionPill.textContent).toContain("Seeing P1 · S1 image");
    await act(async () => {
      visionPill.click();
    });
    expect(onToggleAttachActiveSlotImage).toHaveBeenCalledWith(false);

    await renderPane({ activeSlotId: "s1", attachActiveSlotImage: false });
    expect(
      harness.container.querySelector('[data-testid="director-vision-context-pill"]')!.textContent
    ).toContain("Text only (no panel image attached — click to attach)");

    await renderPane({ activeSlotId: "s2", attachActiveSlotImage: true });
    const unrenderedPill = harness.container.querySelector(
      '[data-testid="director-vision-context-pill"]'
    )!;
    expect(unrenderedPill.disabled).toBe(true);
    expect(unrenderedPill.textContent).toContain("P1 · S2 not rendered");

    // 4. sendingRef synchronous double-submit lock + live elapsed timer
    await renderPane({ activeSlotId: "s1", attachActiveSlotImage: true });
    const input = harness.container.querySelector('[data-testid="director-chat-input"]')!;
    const form = input.parentNode!.parentNode!;

    await act(async () => {
      setInputValue(input, "Check panel lighting");
    });

    // Fire two submit events synchronously inside the same act block before React flushes sending=true
    await act(async () => {
      form.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
      form.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(onSendChat).toHaveBeenCalledTimes(1);
    expect(onSendChat).toHaveBeenCalledWith("Check panel lighting");

    // Elapsed timer renders and advances with fake timers
    const timer = harness.container.querySelector('[data-testid="director-elapsed-timer"]');
    expect(timer).not.toBeNull();
    expect(timer!.textContent).toBe("0:00");

    await act(async () => {
      vi.advanceTimersByTime(3000);
    });
    expect(
      harness.container.querySelector('[data-testid="director-elapsed-timer"]')!.textContent
    ).toBe("0:03");

    await act(async () => {
      resolveChat();
    });
    expect(harness.container.querySelector('[data-testid="director-elapsed-timer"]')).toBeNull();
  });

  it("renders assistant markdown bold, italic, code, and bullets instead of raw asterisks", async () => {
    const mdProject: ProjectState = {
      ...makeProject(),
      chat_threads: [
        {
          thread_id: "thr_main",
          title: "Main",
          created_at: "2026-12-21T00:00:00Z",
          updated_at: "2026-12-21T00:00:01Z",
          messages: [
            {
              turn_id: "t_ast_md",
              role: "assistant",
              content:
                "**Pacing tip:** Keep beats *tight*.\n\n- Check `P1 S1` framing\n- Avoid rushed reveals",
              mode: "tiiny_ai",
              model: null,
              engine_id: null,
              elapsed_sec: null,
              reasoning: null,
              tool_trace: [],
              plan_id: null,
              created_at: "2026-12-21T00:00:01Z",
            },
          ],
        },
      ],
      active_thread_id: "thr_main",
    };

    const harness = await setupDom();
    await act(async () => {
      harness.root.render(
        <DirectorChatPane
          project={mdProject}
          engines={[]}
          activePageNumber={1}
          activeSlotId="s1"
          lastPlanPreview={null}
          onChangeAutonomy={async () => {}}
          onChangeWriterEngine={async () => {}}
          onSendChat={async () => {}}
        />
      );
    });
    const strong = harness.container.querySelector("strong");
    const em = harness.container.querySelector("em");
    const code = harness.container.querySelector("code");
    const ul = harness.container.querySelector("ul");
    expect(strong?.textContent).toBe("Pacing tip:");
    expect(em?.textContent).toBe("tight");
    expect(code?.textContent).toBe("P1 S1");
    expect(ul).not.toBeNull();
    expect(harness.container.textContent).not.toContain("**Pacing tip:**");
  });

  it("folds secondary CanvasToolbar actions into a More details menu", async () => {
    const harness = await setupDom();
    await act(async () => {
      harness.root.render(
        <CanvasToolbar
          isCover={true}
          busyAction={null}
          showBadges={false}
          showRawArt={false}
          castCount={2}
          pdfPath={null}
          cbzPath={null}
          webtoonZipPath={null}
          continuityPath={null}
          pdfUrl=""
          cbzUrl=""
          webtoonZipUrl=""
          continuityUrl=""
          onComposite={vi.fn()}
          onBlueprintPage={vi.fn()}
          onRenderPage={vi.fn()}
          onOpenQuickDrawer={vi.fn()}
          onAuditPage={vi.fn()}
          onOpenCastBible={vi.fn()}
          onExportPdf={vi.fn()}
          onExportCbz={vi.fn()}
          onExportWebtoon={vi.fn()}
          onExportContinuity={vi.fn()}
          onPlayComic={vi.fn()}
          onOpenChapterStudio={vi.fn()}
          onOpenCoverMeta={vi.fn()}
          onToggleBadges={vi.fn()}
          onToggleRawArt={vi.fn()}
        />
      );
    });

    const toolbar = harness.container.querySelector('[data-testid="canvas-toolbar"]')!;
    const moreMenu = toolbar.querySelector('[data-testid="toolbar-more-menu"]')!;
    const moreToggle = toolbar.querySelector('[data-testid="toolbar-more-toggle"]')!;
    expect(moreMenu).not.toBeNull();
    expect(moreToggle).not.toBeNull();

    // Primary controls stay outside the More menu
    expect(toolbar.querySelector('[data-testid="toolbar-composite-btn"]')).not.toBeNull();
    expect(toolbar.querySelector('[data-testid="toolbar-render-page-btn"]')).not.toBeNull();
    expect(toolbar.querySelector('[data-testid="toolbar-cast-bible-btn"]')).not.toBeNull();
    expect(toolbar.querySelector('[data-testid="toolbar-audit-page-btn"]')).not.toBeNull();
    expect(moreMenu.querySelector('[data-testid="toolbar-composite-btn"]')).toBeNull();
    expect(moreMenu.querySelector('[data-testid="toolbar-render-page-btn"]')).toBeNull();

    // Secondary export / view / preview controls live inside the More menu
    for (const tid of [
      "toolbar-export-pdf-btn",
      "toolbar-export-cbz-btn",
      "toolbar-export-webtoon-btn",
      "toolbar-continuity-btn",
      "toolbar-blueprint-page-btn",
      "toolbar-raw-art-toggle",
      "toolbar-toggle-badges-btn",
      "toolbar-play-comic-btn",
    ]) {
      expect(moreMenu.querySelector(`[data-testid="${tid}"]`)).not.toBeNull();
    }
  });

  it("wraps DirectorChatPane quick replies without overflow-x-auto and omits duplicate Play Comic when prop is absent", async () => {
    const harness = await setupDom();
    const project = makeProject();
    await act(async () => {
      harness.root.render(
        <DirectorChatPane
          project={project}
          engines={SAMPLE_ENGINES}
          activePageNumber={1}
          activeSlotId="s1"
          lastPlanPreview={null}
          onChangeAutonomy={vi.fn(async () => {})}
          onChangeWriterEngine={vi.fn(async () => {})}
          onSendChat={vi.fn(async () => {})}
        />
      );
    });
    const quickReplies = harness.container.querySelector(
      '[data-testid="director-quick-replies"]'
    )!;
    expect(quickReplies.className).toContain("flex-wrap");
    expect(quickReplies.className).not.toContain("overflow-x-auto");
    expect(
      harness.container.querySelector('[data-testid="director-chip-play-comic"]')
    ).toBeNull();
  });
});

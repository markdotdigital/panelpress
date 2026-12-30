import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "../api/client";
import { App } from "../App";
import { B5Canvas } from "./B5Canvas";
import { CastBibleModal } from "./CastBibleModal";
import { ComicPlayerModal } from "./ComicPlayerModal";
import { DirectorChatPane } from "./DirectorChatPane";
import { PageStrip } from "./PageStrip";
import { PanelQuickDrawer } from "./PanelQuickDrawer";
import { ProjectModal } from "./ProjectModal";
import { SlotSheet } from "./SlotSheet";
import { TelemetryDrawer } from "./TelemetryDrawer";
import type {
  ActionPlan,
  EngineEntry,
  KomaTemplateId,
  KomaTemplateMeta,
  Page,
  ProjectState,
  Slot,
  VlmQaReport,
} from "../types/api";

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
  pointerId = 1;
  button = 0;
  key = "";
  shiftKey = false;
  metaKey = false;
  ctrlKey = false;
  altKey = false;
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
    if (this.getAttribute("data-testid") === "b5-stage-surface") {
      return {
        left: 0,
        top: 0,
        right: 1280,
        bottom: 1816,
        width: 1280,
        height: 1816,
      };
    }
    return { left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300 };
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

  currentTime = 0;
  volume = 1;
  muted = false;
  paused = true;
  playbackRate = 1;
  src = "";
  pause() {
    this.paused = true;
  }
  play() {
    this.paused = false;
    return Promise.resolve();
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

class MiniCanvas2DContext {
  globalCompositeOperation = "source-over";
  strokeStyle = "#E5484D";
  fillStyle = "#E5484D";
  lineWidth = 10;
  lineCap = "round";
  lineJoin = "round";
  private canvas: MiniHTMLCanvasElement;

  constructor(canvas: MiniHTMLCanvasElement) {
    this.canvas = canvas;
  }

  private ensureBuf(): Uint8ClampedArray {
    const needed = Math.max(1, this.canvas.width * this.canvas.height * 4);
    if (this.canvas._pixels.length !== needed) {
      this.canvas._pixels = new Uint8ClampedArray(needed);
    }
    return this.canvas._pixels;
  }

  save() {}
  restore() {}
  beginPath() {}
  moveTo(_x: number, _y: number) {}
  lineTo(_x: number, _y: number) {}
  arc(_x: number, _y: number, _r: number, _s: number, _e: number) {}
  fill() {
    const buf = this.ensureBuf();
    const alpha = this.globalCompositeOperation === "destination-out" ? 0 : 255;
    for (let i = 0; i < Math.min(200, this.canvas.width * this.canvas.height); i++) {
      buf[i * 4] = 229;
      buf[i * 4 + 1] = 72;
      buf[i * 4 + 2] = 77;
      buf[i * 4 + 3] = alpha;
    }
  }
  stroke() {
    this.fill();
  }
  clearRect(_x: number, _y: number, _w: number, _h: number) {
    this.ensureBuf().fill(0);
  }
  createImageData(w: number, h: number) {
    return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
  }
  getImageData(_x: number, _y: number, w: number, h: number) {
    const buf = this.ensureBuf();
    return { width: w, height: h, data: new Uint8ClampedArray(buf) };
  }
  putImageData(img: { data: Uint8ClampedArray }, _x: number, _y: number) {
    const buf = this.ensureBuf();
    buf.set(img.data.subarray(0, buf.length));
  }
}

class MiniHTMLCanvasElement extends MiniElement {
  _width = 64;
  _height = 64;
  _pixels = new Uint8ClampedArray(64 * 64 * 4);
  private _ctx: MiniCanvas2DContext | null = null;

  constructor(tagName: string) {
    super(tagName);
  }

  get width(): number {
    return this._width;
  }
  set width(v: number) {
    const n = Math.max(1, Number(v) || 64);
    this._width = n;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height(): number {
    return this._height;
  }
  set height(v: number) {
    const n = Math.max(1, Number(v) || 64);
    this._height = n;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  override setAttribute(name: string, val: string) {
    super.setAttribute(name, val);
    if (name === "width") this.width = Number(val);
    if (name === "height") this.height = Number(val);
  }

  getContext(kind: string) {
    if (kind !== "2d") return null;
    if (!this._ctx) this._ctx = new MiniCanvas2DContext(this);
    return this._ctx;
  }

  toDataURL() {
    return "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII=";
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

  createElement(tag: string): MiniElement {
    const lower = tag.toLowerCase();
    let el: MiniElement;
    if (lower === "input") el = new MiniHTMLInputElement(tag);
    else if (lower === "select") el = new MiniHTMLSelectElement(tag);
    else if (lower === "textarea") el = new MiniHTMLTextAreaElement(tag);
    else if (lower === "canvas") el = new MiniHTMLCanvasElement(tag);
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

  getElementById(id: string): MiniElement | null {
    return this.querySelector(`#${id}`);
  }
}

interface MockEventSourceInstance {
  url: string;
  readyState: number;
  emit: (eventName: string, payload: Record<string, unknown>, lastEventId?: string) => void;
  close: () => void;
}

interface DomHarness {
  doc: MiniDocument;
  container: MiniElement;
  root: Root;
  eventSources: MockEventSourceInstance[];
  historyLog: Array<{ kind: "push" | "replace"; url: string }>;
  getUrl: () => string;
  navigatePopstate: (url: string) => void;
  cleanup: () => Promise<void>;
}

function splitUrlParts(rawUrl: string): { pathname: string; search: string } {
  const qIdx = rawUrl.indexOf("?");
  if (qIdx === -1) {
    return { pathname: rawUrl || "/", search: "" };
  }
  return { pathname: rawUrl.slice(0, qIdx) || "/", search: rawUrl.slice(qIdx) };
}

async function setupDom(initialUrl = "/"): Promise<DomHarness> {
  const doc = new MiniDocument();
  const container = doc.createElement("div");
  doc.body.appendChild(container);

  const storage = new Map<string, string>();
  const winListeners = new Map<string, Listener[]>();
  const eventSources: MockEventSourceInstance[] = [];
  const historyLog: Array<{ kind: "push" | "replace"; url: string }> = [];
  const locationState = splitUrlParts(initialUrl);

  class MockEventSource {
    static CLOSED = 2;
    readyState = 1;
    onopen: (() => void) | null = null;
    onerror: (() => void) | null = null;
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

  const fakeWindow = {
    innerWidth: 1280,
    innerHeight: 800,
    document: doc,
    location: locationState,
    history: {
      pushState: (_data: unknown, _title: string, url?: string | URL | null) => {
        if (typeof url === "string") {
          const parts = splitUrlParts(url);
          locationState.pathname = parts.pathname;
          locationState.search = parts.search;
          historyLog.push({ kind: "push", url: `${parts.pathname}${parts.search}` });
        }
      },
      replaceState: (_data: unknown, _title: string, url?: string | URL | null) => {
        if (typeof url === "string") {
          const parts = splitUrlParts(url);
          locationState.pathname = parts.pathname;
          locationState.search = parts.search;
          historyLog.push({ kind: "replace", url: `${parts.pathname}${parts.search}` });
        }
      },
    },
    Node: MiniNode,
    Element: MiniElement,
    HTMLElement: MiniElement,
    HTMLInputElement: MiniHTMLInputElement,
    HTMLSelectElement: MiniHTMLSelectElement,
    HTMLTextAreaElement: MiniHTMLTextAreaElement,
    HTMLIFrameElement: MiniHTMLIFrameElement,
    SVGElement: MiniElement,
    Event: MiniEvent,
    localStorage: {
      getItem: (k: string) => storage.get(k) ?? null,
      setItem: (k: string, v: string) => {
        storage.set(k, v);
      },
      removeItem: (k: string) => {
        storage.delete(k);
      },
    },
    addEventListener: (type: string, fn: Listener) => {
      const list = winListeners.get(type) ?? [];
      list.push(fn);
      winListeners.set(type, list);
    },
    removeEventListener: (type: string, fn: Listener) => {
      const list = winListeners.get(type);
      if (list) {
        winListeners.set(
          type,
          list.filter((item) => item !== fn)
        );
      }
    },
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };
  doc.defaultView = fakeWindow;

  class MockResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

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
    EventSource: MockEventSource,
    ResizeObserver: MockResizeObserver,
  });

  const root = createRoot(container as unknown as HTMLElement);
  return {
    doc,
    container,
    root,
    eventSources,
    historyLog,
    getUrl: () => `${locationState.pathname}${locationState.search}`,
    navigatePopstate: (url: string) => {
      const parts = splitUrlParts(url);
      locationState.pathname = parts.pathname;
      locationState.search = parts.search;
      const ev = new MiniEvent("popstate", { bubbles: false });
      for (const fn of winListeners.get("popstate") ?? []) {
        fn(ev);
      }
    },
    cleanup: async () => {
      await act(async () => {
        root.unmount();
      });
    },
  };
}

function setSelectValue(selectEl: MiniElement, value: string) {
  const protoDesc = Object.getOwnPropertyDescriptor(MiniHTMLSelectElement.prototype, "value");
  protoDesc?.set?.call(selectEl, value);
  selectEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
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

function setCheckboxChecked(inputEl: MiniElement, checked: boolean) {
  const protoDesc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "checked");
  protoDesc?.set?.call(inputEl, checked);
  inputEl.dispatchEvent(new MiniEvent("click", { bubbles: true }));
  inputEl.dispatchEvent(new MiniEvent("change", { bubbles: true }));
}

// ---------------- Fixtures ----------------

function makeQaReport(overrides: Partial<VlmQaReport> = {}): VlmQaReport {
  return {
    passed: true,
    score: 86,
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
    mean_luma: 128,
    std_luma: 40,
    edge_energy: 18,
    face_bbox: null,
    eye_band_bbox: null,
    all_face_bboxes: [],
    all_eye_band_bboxes: [],
    tail_target: null,
    face_detection_method: null,
    face_confidence: null,
    recommended_crop_center: [0.5, 0.5],
    defects: [],
    reroll_recommended: false,
    notes: "Looks clean.",
    ...overrides,
  };
}

function makeSlot(overrides: Partial<Slot> = {}): Slot {
  return {
    slot_id: "s1",
    panel_id: "p1_s1",
    panel_type: "character",
    shot_scale: "medium_shot",
    chunks: ["heroine", "trenchcoat", "rain", "alley"],
    negative_prompt: "extra fingers",
    character_profile_ids: [],
    reference_images: [],
    lora_name: null,
    lora_strength: 0.7,
    crop_center: [0.5, 0.5],
    approval_state: "draft",
    locked: false,
    active_render_id: "r1",
    renders: [
      {
        render_id: "r1",
        image_path: "renders/p1_s1_r1.png",
        crop_512_path: null,
        width: 1024,
        height: 1024,
        seed: 42,
        engine_id: "old-engine",
        model: "sdxl",
        sampler: "DPM++ 2M",
        steps: 24,
        cfg_scale: 5.5,
        is_inpaint: false,
        qa_report: makeQaReport(),
        created_at: "2026-12-01T00:00:00Z",
      },
    ],
    balloons: [],
    captions: [],
    sfx: [],
    seed: 42,
    engine_id: "old-engine",
    model: null,
    sampler: null,
    steps: null,
    cfg_scale: null,
    clip_skip: null,
    shift: null,
    ...overrides,
  };
}

function makeEngines(): EngineEntry[] {
  const baseProbe = {
    engine_id: "old-engine",
    adapter: "blueprint" as const,
    status: "online" as const,
    online: true,
    url: null,
    protocol: null,
    active_model: "sdxl",
    models: ["sdxl"],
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
    probed_at: "2026-12-01T00:00:00Z",
  };
  return [
    {
      id: "old-engine",
      name: "Old Engine",
      role: "image",
      adapter: "blueprint",
      enabled: true,
      endpoint: null,
      secret_env: null,
      api_key_env: null,
      default_model: "sdxl",
      npu_cap_pct: 100,
      device_limits: null,
      guard_policy: null,
      extra: {},
      last_probe: { ...baseProbe, engine_id: "old-engine" },
      approval: null,
    },
    {
      id: "new-engine",
      name: "New Engine",
      role: "image",
      adapter: "draw_things_grpc",
      enabled: true,
      endpoint: "http://127.0.0.1:7859",
      secret_env: null,
      api_key_env: null,
      default_model: "flux",
      npu_cap_pct: 100,
      device_limits: null,
      guard_policy: {
        headroom_url: "http://127.0.0.1:9999",
        min_free_gb: 8,
        safety_margin_gb: 4,
        require_ac: true,
        require_lid_open: true,
        reject_large_llm_gb: 40,
        require_human_approval: true,
        max_lease_minutes: 60,
      },
      extra: {},
      last_probe: {
        ...baseProbe,
        engine_id: "new-engine",
        adapter: "draw_things_grpc",
      },
      approval: null,
    },
  ];
}

function makeProject(slotOverrides: Partial<Slot> = {}, plans: ActionPlan[] = []): ProjectState {
  const slot1 = makeSlot(slotOverrides);
  const page1: Page = {
    page_number: 1,
    template_id: "turning_point_4panel",
    scene_header: "Scene 1",
    cover_meta: null,
    composite_path: null,
    slots: { s1: slot1 },
    snapshots: [],
  };
  return {
    schema_version: 1,
    slug: "demo-comic",
    title: "Demo Comic",
    subtitle: "Issue 1",
    issue_badge: "#1",
    synopsis: "Regression test project",
    autonomy_level: 3,
    default_image_engine_id: "old-engine",
    default_writer_engine_id: null,
    cast: {},
    pages: [page1],
    chat_history: [],
    action_plans: plans,
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
  };
}

const TEMPLATE_META: KomaTemplateMeta = {
  description: "4-panel page",
  is_cover: false,
  cover_role: null,
  slot_count: 1,
  inset_slots: [],
  slots: [
    {
      slot_id: "s1",
      role: "Hero",
      bbox: [40, 40, 620, 880],
      polygon: [
        [40, 40],
        [620, 40],
        [620, 880],
        [40, 880],
      ],
      is_inset: false,
      native_size: [1024, 1024],
    },
  ],
};

// ---------------- Regression Tests ----------------

describe("Slice 3 stateful regression tests", () => {
  const originalFetch = globalThis.fetch;
  let harness: DomHarness | null = null;

  afterEach(async () => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
    if (harness) {
      await harness.cleanup();
      harness = null;
    }
  });

  it("SlotSheet passes newly selected Engine Override to onRunSlotQa on QA + Auto-Reroll without waiting for parent re-render", async () => {
    harness = await setupDom();
    const saveCalls: Array<Partial<Slot>> = [];
    const qaCalls: Array<{
      autoReroll: boolean;
      overrideLocked?: boolean;
      engineId?: string | null;
    }> = [];

    const slot = makeSlot({ engine_id: "old-engine" });

    await act(async () => {
      harness!.root.render(
        <SlotSheet
          slug="demo-comic"
          pageNumber={1}
          slot={slot}
          slotRole="Hero"
          engines={makeEngines()}
          defaultImageEngineId="old-engine"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          onClose={() => {}}
          onSaveSlot={async (_p, _s, patch) => {
            saveCalls.push(patch);
          }}
          onToggleLock={async () => {}}
          onRenderSlot={async () => {}}
          onRecenterCrop={async () => {}}
          onRunSlotQa={async (_p, _s, opts) => {
            qaCalls.push(opts);
          }}
        />
      );
    });

    // Plain Run VLM QA before dirty edit uses persisted slot.engine_id ("old-engine")
    const runQaBtn = harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!;
    await act(async () => {
      runQaBtn.click();
    });
    expect(qaCalls).toHaveLength(1);
    expect(qaCalls[0]).toEqual({
      autoReroll: false,
      overrideLocked: false,
      engineId: "old-engine",
    });

    // Expand Advanced and change Engine Override to "new-engine" without clicking Save
    const advToggle = harness.container.querySelector('[data-testid="slot-advanced-toggle"]')!;
    await act(async () => {
      advToggle.click();
    });
    const advBody = harness.container.querySelector('[data-testid="slot-advanced-body"]')!;
    const engineSelect = advBody.querySelector("select")!;
    await act(async () => {
      setSelectValue(engineSelect, "new-engine");
    });

    // Immediately click QA + Auto-Reroll
    const rerollBtn = harness.container.querySelector('[data-testid="slot-qa-reroll-btn"]')!;
    await act(async () => {
      rerollBtn.click();
    });

    expect(saveCalls).toHaveLength(1);
    expect(saveCalls[0].engine_id).toBe("new-engine");
    expect(qaCalls).toHaveLength(2);
    expect(qaCalls[1]).toEqual({
      autoReroll: true,
      overrideLocked: false,
      engineId: "new-engine",
    });
  });

  it("App forwards dirty Engine Override to POST /qa on QA + Auto-Reroll and preserves it across 202 approval retry", async () => {
    harness = await setupDom();
    let currentProject = makeProject({ engine_id: "old-engine" });
    const engines = makeEngines();
    const qaPayloads: Array<Record<string, unknown>> = [];
    let qaAttempt = 0;

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      const body = init?.body ? JSON.parse(String(init.body)) : {};

      if (url === "/api/health?probe=false") {
        return new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            schema_version: 1,
            dot_status: "online",
            engines: [],
            koma_templates: { turning_point_4panel: TEMPLATE_META },
            template_aliases: {},
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines") {
        return new Response(JSON.stringify({ ok: true, engines }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects") {
        return new Response(
          JSON.stringify({
            ok: true,
            projects: [
              {
                slug: currentProject.slug,
                title: currentProject.title,
                subtitle: currentProject.subtitle,
                issue_badge: currentProject.issue_badge,
                page_count: 1,
                autonomy_level: 3,
                updated_at: currentProject.updated_at,
                created_at: currentProject.created_at,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic" && method === "GET") {
        return new Response(JSON.stringify({ ok: true, project: currentProject }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects/demo-comic/pages/1" && method === "PATCH") {
        const patch = (body.slots?.s1 ?? {}) as Partial<Slot>;
        currentProject = {
          ...currentProject,
          pages: [
            {
              ...currentProject.pages[0],
              slots: {
                ...currentProject.pages[0].slots,
                s1: { ...currentProject.pages[0].slots.s1, ...patch },
              },
            },
          ],
        };
        return new Response(
          JSON.stringify({ ok: true, page: currentProject.pages[0], project: currentProject }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic/slots/s1/qa" && method === "POST") {
        qaPayloads.push(body);
        qaAttempt += 1;
        if (qaAttempt === 1) {
          return new Response(
            JSON.stringify({
              ok: false,
              approval_required: true,
              engine_id: String(body.engine_id ?? "new-engine"),
              scope: "panel",
              panel_id: "p1_s1",
              reason: "Human lease required",
            }),
            { status: 202, headers: { "content-type": "application/json" } }
          );
        }
        return new Response(
          JSON.stringify({
            ok: true,
            page_number: 1,
            slot_id: "s1",
            render_id: "r1",
            qa_report: makeQaReport({ score: 91 }),
            rerolled: true,
            attempts: 1,
            reroll_history: [],
            slot: currentProject.pages[0].slots.s1,
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines/new-engine/approval" && method === "POST") {
        return new Response(
          JSON.stringify({
            ok: true,
            approval: {
              approved: true,
              scope: "panel",
              panel_id: "p1_s1",
              job_id: null,
              expires_at: null,
              granted_at: null,
              granted_by: "human",
              revoked_at: null,
              revoked_reason: "",
              seconds_remaining: 1800,
              cancelled_streams: null,
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    // Click slot s1 on B5Canvas to open SlotSheet
    const stage = harness.container.querySelector('[data-testid="b5-stage-surface"]')!;
    await act(async () => {
      stage.dispatchEvent(
        new MiniEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: 120, clientY: 120 })
      );
      stage.dispatchEvent(
        new MiniEvent("pointerup", { bubbles: true, pointerId: 1, clientX: 120, clientY: 120 })
      );
    });

    // Expand Advanced and change Engine Override from "old-engine" to "new-engine"
    const advToggle = harness.container.querySelector('[data-testid="slot-advanced-toggle"]')!;
    await act(async () => {
      advToggle.click();
    });
    const advBody = harness.container.querySelector('[data-testid="slot-advanced-body"]')!;
    const engineSelect = advBody.querySelector("select")!;
    await act(async () => {
      setSelectValue(engineSelect, "new-engine");
    });

    // Click QA + Auto-Reroll immediately without clicking Save first
    const rerollBtn = harness.container.querySelector('[data-testid="slot-qa-reroll-btn"]')!;
    await act(async () => {
      rerollBtn.click();
    });

    expect(qaPayloads).toHaveLength(1);
    expect(qaPayloads[0].engine_id).toBe("new-engine");
    expect(qaPayloads[0].auto_reroll).toBe(true);

    // 202 banner opens for "new-engine"; clicking Approve Panel (30m) retries QA with "new-engine"
    const banner = harness.container.querySelector('[data-testid="approval-alert-banner"]')!;
    expect(banner.textContent).toContain("new-engine");
    const approveBtn = banner
      .querySelectorAll("button")
      .find((b) => b.textContent.includes("Approve Panel (30m)"))!;
    await act(async () => {
      approveBtn.click();
    });

    expect(qaPayloads).toHaveLength(2);
    expect(qaPayloads[1].engine_id).toBe("new-engine");
    expect(qaPayloads[1].auto_reroll).toBe(true);
  });

  it("ActionPlanCard handles action_id values containing commas without splitting", async () => {
    harness = await setupDom();
    const approveCalls: Array<{ planId: string; actionIds?: string[] }> = [];

    const plan: ActionPlan = {
      plan_id: "plan_commas",
      summary: "Comma action IDs",
      autonomy_level: 2,
      actions: [
        {
          action_id: "act,1",
          kind: "edit_text_prompt",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "First action",
          diff_preview: {},
          tool_name: "update_panel_slot",
          tool_args: {},
        },
        {
          action_id: "act,2",
          kind: "render_empty_or_draft",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "Second action",
          diff_preview: {},
          tool_name: "render_panel",
          tool_args: {},
        },
      ],
      requires_approval: true,
      approval_reasons: ["Manual review"],
      status: "proposed",
      created_at: "2026-12-01T00:00:00Z",
    };

    const project = makeProject({}, [plan]);

    await act(async () => {
      harness!.root.render(
        <DirectorChatPane
          project={project}
          engines={[]}
          activePageNumber={1}
          activeSlotId="s1"
          lastPlanPreview={null}
          showrunnerStream={{
            active: false,
            currentStep: 0,
            thoughts: [],
            tokens: "",
            toolCalls: [],
            latestPlan: null,
            autoApplied: false,
          }}
          onChangeAutonomy={async () => {}}
          onChangeWriterEngine={async () => {}}
          onSendChat={async () => {}}
          onApprovePlan={async (planId, opts) => {
            approveCalls.push({ planId, actionIds: opts?.action_ids });
            return { status: 200 };
          }}
          onRejectPlan={async () => {}}
        />
      );
    });

    const card = harness.container.querySelector('[data-plan-id="plan_commas"]')!;
    const checkboxes = card.querySelectorAll('input[type="checkbox"]') as MiniHTMLInputElement[];
    expect(checkboxes).toHaveLength(2);
    expect(checkboxes[0].checked).toBe(true);
    expect(checkboxes[1].checked).toBe(true);

    // Uncheck the second action ("act,2")
    await act(async () => {
      setCheckboxChecked(checkboxes[1], false);
    });

    const applyBtn = harness.container.querySelector('[data-testid="plan-approve-plan_commas"]')!;
    await act(async () => {
      applyBtn.click();
    });

    expect(approveCalls).toEqual([{ planId: "plan_commas", actionIds: ["act,1"] }]);
  });

  it("B15: isolates SlotSheet localQaBusy and qaError across slot switches", async () => {
    harness = await setupDom();
    let rejectS1!: (err: Error) => void;
    let resolveS2!: () => void;
    const qaCalls: Array<{ page: number; slotId: string }> = [];

    const slot1 = makeSlot({ slot_id: "s1", panel_id: "p1_s1", active_render_id: "r1" });
    const slot2 = makeSlot({ slot_id: "s2", panel_id: "p1_s2", active_render_id: "r2" });

    const onRunSlotQa = vi.fn(
      (page: number, slotId: string) =>
        new Promise<void>((resolve, reject) => {
          qaCalls.push({ page, slotId });
          if (slotId === "s1") {
            rejectS1 = reject;
          } else {
            resolveS2 = resolve;
          }
        })
    );

    const renderSheet = async (slot: Slot) => {
      await act(async () => {
        harness!.root.render(
          <SlotSheet
            slug="demo-comic"
            pageNumber={1}
            slot={slot}
            slotRole="Hero"
            engines={makeEngines()}
            defaultImageEngineId="old-engine"
            progress={undefined}
            cacheBust={1}
            isDesktop={true}
            onClose={() => {}}
            onSaveSlot={async () => {}}
            onToggleLock={async () => {}}
            onRenderSlot={async () => {}}
            onRecenterCrop={async () => {}}
            onRunSlotQa={onRunSlotQa}
          />
        );
      });
    };

    await renderSheet(slot1);
    const s1QaBtn = harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!;
    await act(async () => {
      s1QaBtn.click();
    });
    expect(qaCalls).toEqual([{ page: 1, slotId: "s1" }]);
    expect(harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!.disabled).toBe(true);

    // Switch to s2 while s1 QA is still in flight
    await renderSheet(slot2);
    const s2QaBtn = harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!;
    const s2RerollBtn = harness.container.querySelector('[data-testid="slot-qa-reroll-btn"]')!;
    expect(s2QaBtn.disabled).toBe(false);
    expect(s2RerollBtn.disabled).toBe(false);
    expect(s2QaBtn.textContent).toContain("Check Quality");

    // Start QA on s2 while s1 is still in flight
    await act(async () => {
      s2QaBtn.click();
    });
    expect(qaCalls).toEqual([
      { page: 1, slotId: "s1" },
      { page: 1, slotId: "s2" },
    ]);
    expect(harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!.disabled).toBe(true);

    // Late rejection from s1 must NOT leak error onto s2 and must NOT clear s2's busy state
    await act(async () => {
      rejectS1(new Error("s1 VLM timeout"));
    });
    expect(harness.container.querySelector('[data-testid="slot-qa-error"]')).toBeNull();
    expect(harness.container.textContent).not.toContain("s1 VLM timeout");
    expect(harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!.disabled).toBe(true);

    // Resolving s2 clears s2's busy state
    await act(async () => {
      resolveS2();
    });
    expect(harness.container.querySelector('[data-testid="slot-run-qa-btn"]')!.disabled).toBe(false);
  });

  it("B16: guards SlotSheet numeric inputs with Number.isFinite so non-numeric strings never store NaN", async () => {
    harness = await setupDom();
    const saveCalls: Array<Partial<Slot>> = [];
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    const slot = makeSlot({
      seed: 42,
      clip_skip: 2,
      steps: 24,
      cfg_scale: 5.5,
      shift: 1.0,
      lora_strength: 0.7,
    });

    await act(async () => {
      harness!.root.render(
        <SlotSheet
          slug="demo-comic"
          pageNumber={1}
          slot={slot}
          slotRole="Hero"
          engines={makeEngines()}
          defaultImageEngineId="old-engine"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          onClose={() => {}}
          onSaveSlot={async (_p, _s, patch) => {
            saveCalls.push(patch);
          }}
          onToggleLock={async () => {}}
          onRenderSlot={async () => {}}
          onRecenterCrop={async () => {}}
          onRunSlotQa={async () => {}}
        />
      );
    });

    const advToggle = harness.container.querySelector('[data-testid="slot-advanced-toggle"]')!;
    await act(async () => {
      advToggle.click();
    });

    const seedInput = harness.container.querySelector('[data-testid="slot-seed-input"]')!;
    const clipSkipInput = harness.container.querySelector('[data-testid="slot-clip-skip-input"]')!;
    const stepsInput = harness.container.querySelector('[data-testid="slot-steps-input"]')!;
    const cfgInput = harness.container.querySelector('[data-testid="slot-cfg-input"]')!;
    const shiftInput = harness.container.querySelector('[data-testid="slot-shift-input"]')!;
    const loraInput = harness.container.querySelector('[data-testid="slot-lora-strength-input"]')!;

    // Update steps to a valid number first so Save button becomes dirty/enabled
    await act(async () => {
      setInputValue(stepsInput, "30");
    });

    // Now feed non-numeric / partial strings that produce NaN under Number(...)
    await act(async () => {
      setInputValue(stepsInput, "abc");
      setInputValue(clipSkipInput, "-");
      setInputValue(cfgInput, "12e");
      setInputValue(shiftInput, "NaN");
      setInputValue(seedInput, "xyz");
      setInputValue(loraInput, "1.2.3");
    });

    const saveBtn = harness.container.querySelector('[data-testid="slot-save-btn"]')!;
    await act(async () => {
      saveBtn.click();
    });

    expect(saveCalls).toHaveLength(1);
    expect(saveCalls[0].steps).toBe(30);
    expect(saveCalls[0].clip_skip).toBe(2);
    expect(saveCalls[0].cfg_scale).toBe(5.5);
    expect(saveCalls[0].shift).toBe(1.0);
    expect(saveCalls[0].seed).toBe(42);
    expect(saveCalls[0].lora_strength).toBe(0.7);
    expect(Number.isNaN(saveCalls[0].steps)).toBe(false);
    expect(Number.isNaN(saveCalls[0].clip_skip)).toBe(false);
    expect(Number.isNaN(saveCalls[0].cfg_scale)).toBe(false);
    expect(Number.isNaN(saveCalls[0].shift)).toBe(false);
    expect(Number.isNaN(saveCalls[0].seed)).toBe(false);
    expect(Number.isNaN(saveCalls[0].lora_strength)).toBe(false);

    const nanWarnings = errorSpy.mock.calls.filter((args) =>
      args.some((a) => String(a).includes("NaN"))
    );
    expect(nanWarnings).toHaveLength(0);
  });

  it("B14: updates ActionPlanCard notice to conflict and shows Override toggle when handleApproveEngine retryPlan returns 409", async () => {
    harness = await setupDom();
    const initialPlan: ActionPlan = {
      plan_id: "plan_retry_409",
      summary: "Render P1 S1 on protected engine",
      autonomy_level: 3,
      actions: [
        {
          action_id: "act_render_1",
          kind: "render_empty_or_draft",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: true,
          summary: "Render P1 S1",
          diff_preview: {},
          tool_name: "render_panel",
          tool_args: { page_number: 1, slot_id: "s1" },
        },
      ],
      requires_approval: true,
      approval_reasons: ["Requires protected node"],
      status: "proposed",
      created_at: "2026-12-01T00:00:00Z",
    };

    let currentProject = makeProject({ engine_id: "new-engine" }, [initialPlan]);
    const engines = makeEngines();
    const approvePayloads: Array<Record<string, unknown>> = [];
    let approveAttempt = 0;
    let projectGetCalls = 0;

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      const body = init?.body ? JSON.parse(String(init.body)) : {};

      if (url === "/api/health?probe=false") {
        return new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            schema_version: 1,
            dot_status: "online",
            engines: [],
            koma_templates: { turning_point_4panel: TEMPLATE_META },
            template_aliases: {},
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines") {
        return new Response(JSON.stringify({ ok: true, engines }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects") {
        return new Response(
          JSON.stringify({
            ok: true,
            projects: [
              {
                slug: currentProject.slug,
                title: currentProject.title,
                subtitle: currentProject.subtitle,
                issue_badge: currentProject.issue_badge,
                page_count: 1,
                autonomy_level: 3,
                updated_at: currentProject.updated_at,
                created_at: currentProject.created_at,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic" && method === "GET") {
        projectGetCalls += 1;
        return new Response(JSON.stringify({ ok: true, project: currentProject }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects/demo-comic/plans/plan_retry_409/approve" && method === "POST") {
        approvePayloads.push(body);
        approveAttempt += 1;
        if (approveAttempt === 1) {
          return new Response(
            JSON.stringify({
              ok: false,
              approval_needed: true,
              engine_id: "new-engine",
              scope: "panel",
              panel_id: "p1_s1",
              reason: "Protected requires human approval before rendering p1_s1.",
            }),
            { status: 202, headers: { "content-type": "application/json" } }
          );
        }
        if (approveAttempt === 2) {
          // Concurrent lock happened before retry
          currentProject = {
            ...currentProject,
            pages: [
              {
                ...currentProject.pages[0],
                slots: {
                  ...currentProject.pages[0].slots,
                  s1: { ...currentProject.pages[0].slots.s1, locked: true },
                },
              },
            ],
          };
          return new Response(
            JSON.stringify({
              detail: "Slot p1_s1 is locked/approved; pass override_locked=True to modify.",
            }),
            { status: 409, headers: { "content-type": "application/json" } }
          );
        }
        const appliedPlan: ActionPlan = { ...initialPlan, status: "applied" };
        currentProject = { ...currentProject, action_plans: [appliedPlan] };
        return new Response(
          JSON.stringify({
            ok: true,
            plan: appliedPlan,
            results: [],
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines/new-engine/approval" && method === "POST") {
        return new Response(
          JSON.stringify({
            ok: true,
            approval: {
              approved: true,
              scope: "panel",
              panel_id: "p1_s1",
              job_id: null,
              expires_at: null,
              granted_at: null,
              granted_by: "human",
              revoked_at: null,
              revoked_reason: "",
              seconds_remaining: 1800,
              cancelled_streams: null,
            },
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    const getsBeforeApprove = projectGetCalls;
    const applyBtn = harness.container.querySelector('[data-testid="plan-approve-plan_retry_409"]')!;
    await act(async () => {
      applyBtn.click();
    });

    // Step 1: 202 sets yellow approval notice and opens banner
    const noticeAfter202 = harness.container.querySelector(
      '[data-testid="plan-notice-plan_retry_409"]'
    )!;
    expect(noticeAfter202.textContent).toContain("Protected requires human approval");
    const banner = harness.container.querySelector('[data-testid="approval-alert-banner"]')!;
    const approvePanelBtn = banner
      .querySelectorAll("button")
      .find((b) => b.textContent.includes("Approve Panel (30m)"))!;

    // Step 2: Approve Panel triggers retryPlan, which fails with 409
    await act(async () => {
      approvePanelBtn.click();
    });

    expect(approvePayloads).toHaveLength(2);
    expect(projectGetCalls).toBeGreaterThan(getsBeforeApprove + 1);

    const noticeAfter409 = harness.container.querySelector(
      '[data-testid="plan-notice-plan_retry_409"]'
    )!;
    expect(noticeAfter409.textContent).toContain("Slot p1_s1 is locked/approved");
    expect(noticeAfter409.textContent).not.toContain("Protected requires human approval");

    // Override toggle must now be visible even though initialPlan.actions[0].targets_locked_or_approved was false
    const planCard = harness.container.querySelector('[data-plan-id="plan_retry_409"]')!;
    expect(planCard.textContent).toContain("Include locked/approved panels");

    // Step 3: Check override and re-apply -> succeeds and clears notice
    const overrideCheckbox = planCard.querySelector('input[type="checkbox"]')!;
    await act(async () => {
      setCheckboxChecked(overrideCheckbox, true);
    });
    await act(async () => {
      harness!.container
        .querySelector('[data-testid="plan-approve-plan_retry_409"]')!
        .click();
    });

    expect(approvePayloads).toHaveLength(3);
    expect(approvePayloads[2].override_locked).toBe(true);
    expect(harness.container.querySelector('[data-testid="plan-notice-plan_retry_409"]')).toBeNull();
  });

  it("B17: ignores delayed or Last-Event-ID replayed showrunner.* SSE events after completeShowrunnerTurn while streaming new turns", async () => {
    harness = await setupDom();
    let currentProject = makeProject();
    let turnCount = 0;
    let resolveTurn2!: (res: Response) => void;

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/health?probe=false") {
        return new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            schema_version: 1,
            dot_status: "online",
            engines: [],
            koma_templates: { turning_point_4panel: TEMPLATE_META },
            template_aliases: {},
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines") {
        return new Response(JSON.stringify({ ok: true, engines: makeEngines() }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects") {
        return new Response(
          JSON.stringify({
            ok: true,
            projects: [
              {
                slug: currentProject.slug,
                title: currentProject.title,
                subtitle: currentProject.subtitle,
                issue_badge: currentProject.issue_badge,
                page_count: 1,
                autonomy_level: 3,
                updated_at: currentProject.updated_at,
                created_at: currentProject.created_at,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic" && method === "GET") {
        return new Response(JSON.stringify({ ok: true, project: currentProject }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects/demo-comic/showrunner/turn" && method === "POST") {
        turnCount += 1;
        const plan: ActionPlan = {
          plan_id: `plan_turn_${turnCount}`,
          summary: `Turn ${turnCount} plan`,
          autonomy_level: 3,
          actions: [],
          requires_approval: false,
          approval_reasons: [],
          status: "applied",
          created_at: "2026-12-01T00:00:00Z",
        };
        currentProject = {
          ...currentProject,
          chat_history: [
            ...currentProject.chat_history,
            {
              turn_id: `u_${turnCount}`,
              role: "user",
              content: `Prompt ${turnCount}`,
              model: null,
              engine_id: null,
              mode: null,
              elapsed_sec: null,
              reasoning: null,
              tool_trace: [],
              plan_id: null,
              created_at: "2026-12-01T00:00:00Z",
            },
            {
              turn_id: `a_${turnCount}`,
              role: "assistant",
              content: `Reply ${turnCount}`,
              model: "local",
              engine_id: null,
              mode: "offline_fallback",
              elapsed_sec: 0.1,
              reasoning: null,
              tool_trace: [],
              plan_id: plan.plan_id,
              created_at: "2026-12-01T00:00:00Z",
            },
          ],
          action_plans: [...(currentProject.action_plans ?? []), plan],
        };
        const response = new Response(
          JSON.stringify({
            ok: true,
            turn: currentProject.chat_history[currentProject.chat_history.length - 1],
            plan,
            auto_applied: false,
            mode: "offline_fallback",
            model: "local",
            steps: 1,
            elapsed_sec: 0.1,
            content: `Reply ${turnCount}`,
            reasoning: null,
            tool_trace: [],
            applied_results: [],
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
        if (turnCount === 1) {
          return response;
        }
        return new Promise<Response>((resolve) => {
          resolveTurn2 = resolve;
        });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    expect(harness.eventSources.length).toBeGreaterThanOrEqual(1);
    const es1 = harness.eventSources[harness.eventSources.length - 1];

    // Send Turn 1 (completes synchronously via HTTP -> completeShowrunnerTurn(true))
    const chatInput = harness.container.querySelector('[data-testid="director-chat-input"]')!;
    const chatForm = chatInput.parentNode!.parentNode!;
    await act(async () => {
      setInputValue(chatInput, "First turn");
    });
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });

    expect(turnCount).toBe(1);
    expect(harness.container.textContent).toContain("Reply 1");
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();

    // Delayed showrunner.* events from completed Turn 1 must NOT revive live stream card
    await act(async () => {
      es1.emit(
        "showrunner.thought",
        { project_slug: "demo-comic", step: 2, thought: "late replay" },
        "101"
      );
      es1.emit(
        "showrunner.token",
        { project_slug: "demo-comic", step: 2, token: "late token" },
        "102"
      );
      es1.emit(
        "showrunner.tool_call",
        {
          project_slug: "demo-comic",
          step: 2,
          tool_name: "inspect_page",
          arguments: {},
          ok: true,
          summary: "late tool",
        },
        "103"
      );
    });
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();

    // Simulate Last-Event-ID reconnect replay after visibilitychange
    await act(async () => {
      es1.readyState = 2;
      harness!.doc.visibilityState = "visible";
      harness!.doc.dispatchEvent(new MiniEvent("visibilitychange", { bubbles: true }));
    });
    const es2 = harness.eventSources[harness.eventSources.length - 1];
    expect(es2).not.toBe(es1);
    await act(async () => {
      es2.emit(
        "showrunner.thought",
        { project_slug: "demo-comic", step: 2, thought: "reconnected replay" },
        "104"
      );
    });
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();

    // Genuine Turn 2 must still stream live while active, then clear on completion
    await act(async () => {
      setInputValue(
        harness!.container.querySelector('[data-testid="director-chat-input"]')!,
        "Second turn"
      );
    });
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    await act(async () => {
      es2.emit(
        "showrunner.thought",
        { project_slug: "demo-comic", step: 1, thought: "Turn 2 live thinking" },
        "105"
      );
    });
    const liveCard = harness.container.querySelector('[data-testid="showrunner-live-stream"]');
    expect(liveCard).not.toBeNull();
    expect(liveCard!.textContent).toContain("Working Live");
    expect(liveCard!.textContent).toContain("Turn 2 live thinking");

    await act(async () => {
      resolveTurn2(
        new Response(
          JSON.stringify({
            ok: true,
            turn: currentProject.chat_history[currentProject.chat_history.length - 1],
            plan: (currentProject.action_plans ?? [])[
              (currentProject.action_plans ?? []).length - 1
            ],
            auto_applied: false,
            mode: "offline_fallback",
            model: "local",
            steps: 1,
            elapsed_sec: 0.1,
            content: "Reply 2",
            reasoning: null,
            tool_trace: [],
            applied_results: [],
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        )
      );
    });
    expect(turnCount).toBe(2);
    expect(harness.container.textContent).toContain("Reply 2");
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();
  });

  it("B22: ignores un-started mount SSE thoughts and prevents delayed Turn 1 plan_proposed from killing Turn 2 live stream", async () => {
    harness = await setupDom();
    let currentProject = makeProject();
    let turnCount = 0;
    const capturedTurnIds: Array<string | null> = [];
    let resolveTurn2!: (res: Response) => void;

    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};

      if (url === "/api/health?probe=false") {
        return new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            schema_version: 1,
            dot_status: "online",
            engines: [],
            koma_templates: { turning_point_4panel: TEMPLATE_META },
            template_aliases: {},
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines") {
        return new Response(JSON.stringify({ ok: true, engines: makeEngines() }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects") {
        return new Response(
          JSON.stringify({
            ok: true,
            projects: [
              {
                slug: currentProject.slug,
                title: currentProject.title,
                subtitle: currentProject.subtitle,
                issue_badge: currentProject.issue_badge,
                page_count: 1,
                autonomy_level: 3,
                updated_at: currentProject.updated_at,
                created_at: currentProject.created_at,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic" && method === "GET") {
        return new Response(JSON.stringify({ ok: true, project: currentProject }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects/demo-comic/showrunner/turn" && method === "POST") {
        turnCount += 1;
        capturedTurnIds.push(
          typeof body.turn_id === "string" && body.turn_id.length > 0 ? body.turn_id : null
        );
        const plan: ActionPlan = {
          plan_id: `plan_b22_${turnCount}`,
          summary: `Turn ${turnCount} plan`,
          autonomy_level: 3,
          actions: [],
          requires_approval: false,
          approval_reasons: [],
          status: "applied",
          created_at: "2026-12-01T00:00:00Z",
        };
        currentProject = {
          ...currentProject,
          chat_history: [
            ...currentProject.chat_history,
            {
              turn_id: `u_b22_${turnCount}`,
              role: "user",
              content: `Prompt ${turnCount}`,
              model: null,
              engine_id: null,
              mode: null,
              elapsed_sec: null,
              reasoning: null,
              tool_trace: [],
              plan_id: null,
              created_at: "2026-12-01T00:00:00Z",
            },
            {
              turn_id: `a_b22_${turnCount}`,
              role: "assistant",
              content: `Reply ${turnCount}`,
              model: "local",
              engine_id: null,
              mode: "offline_fallback",
              elapsed_sec: 0.1,
              reasoning: null,
              tool_trace: [],
              plan_id: plan.plan_id,
              created_at: "2026-12-01T00:00:00Z",
            },
          ],
          action_plans: [...(currentProject.action_plans ?? []), plan],
        };
        const response = new Response(
          JSON.stringify({
            ok: true,
            turn: currentProject.chat_history[currentProject.chat_history.length - 1],
            plan,
            auto_applied: false,
            mode: "offline_fallback",
            model: "local",
            steps: 1,
            elapsed_sec: 0.1,
            content: `Reply ${turnCount}`,
            reasoning: null,
            tool_trace: [],
            applied_results: [],
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
        if (turnCount === 1) {
          return response;
        }
        return new Promise<Response>((resolve) => {
          resolveTurn2 = resolve;
        });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    const es1 = harness.eventSources[harness.eventSources.length - 1];

    // 1) Before any turn is started, mount/replayed showrunner.* events MUST NOT open Showrunner Live card
    await act(async () => {
      es1.emit(
        "showrunner.thought",
        { project_slug: "demo-comic", step: 10, thought: "replayed on mount" },
        "201"
      );
      es1.emit(
        "showrunner.token",
        { project_slug: "demo-comic", step: 10, token: "mount token" },
        "202"
      );
      es1.emit(
        "showrunner.tool_call",
        {
          project_slug: "demo-comic",
          step: 10,
          tool_name: "inspect_studio_state",
          arguments: {},
          ok: true,
          summary: "mount tool",
        },
        "203"
      );
    });
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();

    // 2) Submit Turn 1 (HTTP resolves before Turn 1's showrunner.plan_proposed arrives)
    const chatInput = harness.container.querySelector('[data-testid="director-chat-input"]')!;
    const chatForm = chatInput.parentNode!.parentNode!;
    await act(async () => {
      setInputValue(chatInput, "Turn 1 prompt");
    });
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(turnCount).toBe(1);
    expect(capturedTurnIds[0]).toBeTruthy();

    // 3) Immediately submit Turn 2 (pending)
    await act(async () => {
      setInputValue(
        harness!.container.querySelector('[data-testid="director-chat-input"]')!,
        "Turn 2 prompt"
      );
    });
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(turnCount).toBe(2);
    expect(capturedTurnIds[1]).toBeTruthy();
    expect(capturedTurnIds[1]).not.toBe(capturedTurnIds[0]);

    // Delayed Turn 1 plan_proposed (both with Turn 1 turn_id and missing turn_id) + stale Turn 1 thought
    // MUST NOT kill active Turn 2 live stream
    const delayedPlan1: ActionPlan = {
      plan_id: "plan_b22_1",
      summary: "Turn 1 plan",
      autonomy_level: 3,
      actions: [],
      requires_approval: false,
      approval_reasons: [],
      status: "applied",
      created_at: "2026-12-01T00:00:00Z",
    };
    await act(async () => {
      es1.emit(
        "showrunner.plan_proposed",
        {
          project_slug: "demo-comic",
          plan: delayedPlan1,
          auto_applied: false,
          turn_id: capturedTurnIds[0],
        },
        "204"
      );
      es1.emit(
        "showrunner.plan_proposed",
        {
          project_slug: "demo-comic",
          plan: delayedPlan1,
          auto_applied: false,
        },
        "205"
      );
      es1.emit(
        "showrunner.thought",
        {
          project_slug: "demo-comic",
          step: 9,
          thought: "delayed Turn 1 thought",
          turn_id: capturedTurnIds[0],
        },
        "206"
      );
    });

    // Now Turn 2 emits its own thought -> live card MUST be active ("Showrunner Live") with Turn 2 thought
    await act(async () => {
      es1.emit(
        "showrunner.thought",
        {
          project_slug: "demo-comic",
          step: 1,
          thought: "Turn 2 active thinking",
          turn_id: capturedTurnIds[1],
        },
        "207"
      );
    });

    const liveCard = harness.container.querySelector('[data-testid="showrunner-live-stream"]');
    expect(liveCard).not.toBeNull();
    expect(liveCard!.textContent).toContain("Working Live");
    expect(liveCard!.textContent).toContain("Turn 2 active thinking");
    expect(liveCard!.textContent).not.toContain("delayed Turn 1 thought");

    // Cleanly resolve Turn 2
    await act(async () => {
      resolveTurn2(
        new Response(
          JSON.stringify({
            ok: true,
            turn: currentProject.chat_history[currentProject.chat_history.length - 1],
            plan: (currentProject.action_plans ?? [])[
              (currentProject.action_plans ?? []).length - 1
            ],
            auto_applied: false,
            mode: "offline_fallback",
            model: "local",
            steps: 1,
            elapsed_sec: 0.1,
            content: "Reply 2",
            reasoning: null,
            tool_trace: [],
            applied_results: [],
            project: currentProject,
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        )
      );
    });
    expect(harness.container.querySelector('[data-testid="showrunner-live-stream"]')).toBeNull();
  });

  it("scopes SSE render progress badges by page_number so Page 2 renders do not paint onto Page 1", async () => {
    harness = await setupDom();
    const baseProject = makeProject();
    const page1: Page = {
      ...baseProject.pages[0],
      page_number: 1,
      slots: {
        s1: makeSlot({ slot_id: "s1", panel_id: "p1_s1" }),
      },
    };
    const page2: Page = {
      ...baseProject.pages[0],
      page_number: 2,
      scene_header: "Scene 2",
      slots: {
        s1: makeSlot({ slot_id: "s1", panel_id: "p2_s1" }),
      },
    };
    const project: ProjectState = {
      ...baseProject,
      pages: [page1, page2],
    };

    const jsonOk = (body: unknown) =>
      new Response(JSON.stringify(body), {
        status: 200,
        headers: { "content-type": "application/json" },
      });

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/health?probe=false") {
        return jsonOk({
          ok: true,
          version: "0.1.0",
          schema_version: 1,
          dot_status: "online",
          engines: [],
          koma_templates: { turning_point_4panel: TEMPLATE_META },
          template_aliases: {},
        });
      }
      if (url === "/api/projects") {
        return jsonOk({
          ok: true,
          projects: [
            {
              slug: project.slug,
              title: project.title,
              subtitle: project.subtitle,
              issue_badge: project.issue_badge,
              page_count: 2,
              autonomy_level: 3,
              updated_at: project.updated_at,
              created_at: project.created_at,
            },
          ],
        });
      }
      if (url === "/api/projects/demo-comic") {
        return jsonOk({ ok: true, project });
      }
      if (url === "/api/engines") {
        return jsonOk({ ok: true, engines: makeEngines() });
      }
      return jsonOk({ ok: true });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    expect(harness.eventSources.length).toBeGreaterThanOrEqual(1);
    const es = harness.eventSources[harness.eventSources.length - 1];

    // Emit Page 2 slot s1 progress while Page 1 is active
    await act(async () => {
      es.emit(
        "render.signpost",
        {
          project_slug: "demo-comic",
          job_id: "job_p2",
          slot_id: "s1",
          panel_id: "p2_s1",
          page_number: 2,
          step: 3,
          total_steps: 8,
          stage: "sampling_step_3",
        },
        "301"
      );
    });

    // Must NOT appear on Page 1
    expect(harness.container.textContent).not.toContain("3/8 sampling_step_3");

    // Switch to Page 2 -> Page 2 S1 progress badge MUST be visible
    const p2Btn = Array.from(harness.container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("P2")
    );
    expect(p2Btn).toBeTruthy();
    await act(async () => {
      p2Btn!.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(harness.container.textContent).toContain("3/8 sampling_step_3");

    // Completed event on Page 2 clears Page 2 progress badge
    await act(async () => {
      es.emit(
        "render.completed",
        {
          project_slug: "demo-comic",
          job_id: "job_p2",
          slot_id: "s1",
          panel_id: "p2_s1",
          page_number: 2,
        },
        "302"
      );
    });
    expect(harness.container.textContent).not.toContain("3/8 sampling_step_3");
  });

  it("Track E: SlotSheet toggles cast/reference images, pins cast sheet, and opens embedded Director Chat with Vision badge", async () => {
    harness = await setupDom();
    const saveCalls: Array<Partial<Slot>> = [];
    const pinCalls: Array<[string, string]> = [];
    const sentPrompts: string[] = [];

    const slot1 = makeSlot({
      slot_id: "s1",
      panel_id: "p1_s1",
      character_profile_ids: [],
      reference_images: [],
      renders: [
        {
          render_id: "r1",
          image_path: "panels/p1_s1_r1.png",
          crop_512_path: "crops/p1_s1_r1_512.png",
          width: 1024,
          height: 832,
          seed: 42,
          engine_id: "blueprint-local",
          model: "blueprint-v1",
          sampler: "DPM++ 2M",
          steps: 24,
          cfg_scale: 5.5,
          is_inpaint: false,
          qa_report: makeQaReport(),
          created_at: "2026-12-02T00:00:00Z",
        },
      ],
      active_render_id: "r1",
    });
    const slot2 = makeSlot({
      slot_id: "s2",
      panel_id: "p1_s2",
      renders: [
        {
          render_id: "r2",
          image_path: "panels/p1_s2_r2.png",
          crop_512_path: "crops/p1_s2_r2_512.png",
          width: 768,
          height: 768,
          seed: 99,
          engine_id: "blueprint-local",
          model: "blueprint-v1",
          sampler: "DPM++ 2M",
          steps: 24,
          cfg_scale: 5.5,
          is_inpaint: false,
          qa_report: makeQaReport(),
          created_at: "2026-12-02T00:00:00Z",
        },
      ],
      active_render_id: "r2",
    });

    const baseProj = makeProject();
    const project: ProjectState = {
      ...baseProj,
      cast: {
        papa_bear: {
          id: "papa_bear",
          name: "Papa Bear",
          canonical_hair_lock: "large brown grizzly bear",
          negative_hair_bans: [],
          default_wardrobe: "blue plaid vest",
          accessories: "",
          lora_name: null,
          lora_strength: 0,
          sheet_paths: [],
          variant_sheets: {},
        },
      },
      pages: [
        {
          page_number: 1,
          template_id: "turning_point_4panel",
          scene_header: "Cottage",
          cover_meta: null,
          composite_path: null,
          slots: { s1: slot1, s2: slot2 },
          snapshots: [],
        },
      ],
    };

    await act(async () => {
      harness!.root.render(
        <SlotSheet
          slug={project.slug}
          pageNumber={1}
          slot={slot1}
          slotRole="Establishing"
          engines={makeEngines()}
          defaultImageEngineId="blueprint-local"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          project={project}
          directorChatProps={{
            project,
            engines: makeEngines(),
            lastPlanPreview: null,
            onChangeAutonomy: async () => {},
            onChangeWriterEngine: async () => {},
            onSendChat: async (txt) => {
              sentPrompts.push(txt);
            },
          }}
          onPinCastSheet={async (pid, img) => {
            pinCalls.push([pid, img]);
          }}
          onClose={() => {}}
          onSaveSlot={async (_p, _s, patch) => {
            saveCalls.push(patch);
          }}
          onToggleLock={async () => {}}
          onRenderSlot={async () => {}}
          onRecenterCrop={async () => {}}
          onRunSlotQa={async () => {}}
        />
      );
    });

    // 1. Toggle cast pill + add panel ref + Save
    const castPill = harness.container.querySelector('[data-testid="slot-cast-pill-papa_bear"]')!;
    const refSelect = harness.container.querySelector('[data-testid="slot-add-ref-panel-select"]')!;
    await act(async () => {
      castPill.dispatchEvent(new MiniEvent("click", { bubbles: true }));
      setSelectValue(refSelect, "panels/p1_s2_r2.png");
    });

    const saveBtn = harness.container.querySelector('[data-testid="slot-save-btn"]')!;
    await act(async () => {
      saveBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(saveCalls.length).toBe(1);
    expect(saveCalls[0].character_profile_ids).toEqual(["papa_bear"]);
    expect(saveCalls[0].reference_images).toEqual(["panels/p1_s2_r2.png"]);

    // 2. Pin active panel onto Papa Bear cast sheet
    const pinBtn = harness.container.querySelector('[data-testid="pin-panel-to-papa_bear"]')!;
    await act(async () => {
      pinBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(pinCalls).toEqual([["papa_bear", "panels/p1_s1_r1.png"]]);

    // 3. Switch to Director tab via Fix w/ Director and submit scoped prompt
    const fixDirBtn = harness.container.querySelector('[data-testid="slot-open-director-btn"]')!;
    await act(async () => {
      fixDirBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });

    expect(harness.container.querySelector('[data-testid="slot-director-preview-strip"]')).toBeTruthy();
    expect(harness.container.querySelector('[data-testid="director-vision-badge"]')).toBeTruthy();

    const chatInput = harness.container.querySelector('[data-testid="director-chat-input"]')!;
    expect(chatInput.getAttribute("placeholder")).toContain("P1 · S1");
    await act(async () => {
      setInputValue(chatInput, "Fix the bears' uniforms and replace the lamb");
    });
    const chatForm = chatInput.parentNode!.parentNode!;
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(sentPrompts).toEqual(["Fix the bears' uniforms and replace the lamb"]);
  });

  it("CastBibleModal supports adding a new cast profile and triggering cast sheet generation", async () => {
    const harness = await setupDom();
    const project = makeProject();
    project.cast = {
      papa_bear: {
        id: "papa_bear",
        name: "Papa Bear",
        canonical_hair_lock: "brown fur",
        negative_hair_bans: [],
        default_wardrobe: "blue ranger jacket",
        accessories: "",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: ["cast/papa_bear_sheet_ren_1.png"],
        variant_sheets: {},
      },
    };
    const installedLoras = [
      {
        file: "fix_hands_slider_lora_f16.ckpt",
        name: "Fix Hands Slider",
        family: "sdxl",
        asset_kind: "lora",
        media_type: "image",
        installed: true,
        loaded: false,
        source: "installed",
      },
    ];

    const savedPayloads: Array<Record<string, unknown>> = [];
    const generatedCalls: Array<{
      profileId: string;
      opts?: { engineId?: string | null; model?: string | null };
    }> = [];

    await act(async () => {
      harness.root.render(
        <CastBibleModal
          open={true}
          onClose={() => {}}
          project={project}
          engines={makeEngines()}
          installedLoras={installedLoras}
          cacheBust={1}
          onSaveCast={async (nextCast) => {
            savedPayloads.push(nextCast);
          }}
          onGenerateCastSheet={async (profileId, opts) => {
            generatedCalls.push({ profileId, opts });
          }}
          onGenerateMissingSheets={async () => {}}
          onRemoveCastSheet={async () => {}}
        />
      );
    });

    // 1. Add a new cast member
    const addBtn = harness.container.querySelector('[data-testid="cast-modal-add-btn"]')!;
    await act(async () => {
      addBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });

    const newNameInput = harness.container.querySelector('[data-testid="cast-new-name"]')!;
    const newWardrobeInput = harness.container.querySelector('[data-testid="cast-new-wardrobe"]')!;
    await act(async () => {
      setInputValue(newNameInput, "Baby Bear");
      setInputValue(newWardrobeInput, "matching miniature blue-striped ranger uniform");
    });

    const addForm = harness.container.querySelector("form")!;
    expect(addForm).toBeTruthy();
    await act(async () => {
      addForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });

    expect(savedPayloads.length).toBe(1);
    expect(Object.keys(savedPayloads[0])).toContain("papa_bear");
    expect(Object.keys(savedPayloads[0])).toContain("baby_bear");

    // 2. Trigger cast sheet generation on existing member with Auto engine by default
    const engineSelect = harness.container.querySelector(
      '[data-testid="cast-sheet-engine-select"]'
    )!;
    expect(engineSelect).toBeTruthy();
    expect((engineSelect as unknown as { value: string }).value).toBe("");

    const genBtn = harness.container.querySelector('[data-testid="cast-modal-gen-papa_bear"]')!;
    await act(async () => {
      genBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(generatedCalls).toEqual([
      { profileId: "papa_bear", opts: { engineId: null, model: null } },
    ]);

    // 3. Selecting a specific engine forwards its engineId
    await act(async () => {
      setInputValue(engineSelect, "mac-drawthings");
    });
    await act(async () => {
      genBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(generatedCalls[1]).toEqual({
      profileId: "papa_bear",
      opts: { engineId: "mac-drawthings", model: null },
    });

    // 4. Character LoRA picker + clicking sheet thumbnail opens lightbox
    const castLoraSelect = harness.container.querySelector(
      '[data-testid="cast-lora-select-papa_bear"]'
    )!;
    expect(castLoraSelect).toBeTruthy();
    await act(async () => {
      setInputValue(castLoraSelect, "fix_hands_slider_lora_f16.ckpt");
    });

    const thumbBtn = harness.container.querySelector('[data-testid="cast-sheet-thumb-papa_bear"]')!;
    expect(thumbBtn).toBeTruthy();
    await act(async () => {
      thumbBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(harness.container.querySelector('[data-testid="cast-sheet-lightbox"]')).toBeTruthy();
    const closeLbBtn = harness.container.querySelector('[data-testid="cast-sheet-lightbox-close"]')!;
    await act(async () => {
      closeLbBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(harness.container.querySelector('[data-testid="cast-sheet-lightbox"]')).toBeFalsy();

    // 5. Add & Generate Sheet saves profile AND immediately triggers sheet generation
    await act(async () => {
      addBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    const nextNameInput = harness.container.querySelector('[data-testid="cast-new-name"]')!;
    await act(async () => {
      setInputValue(nextNameInput, "Mama Bear");
    });
    const addAndGenBtn = harness.container.querySelector(
      '[data-testid="cast-modal-add-and-gen-btn"]'
    )!;
    expect(addAndGenBtn).toBeTruthy();
    await act(async () => {
      addAndGenBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(savedPayloads.length).toBe(2);
    expect(Object.keys(savedPayloads[1])).toContain("mama_bear");
    expect(generatedCalls[2]).toEqual({
      profileId: "mama_bear",
      opts: { engineId: "mac-drawthings", model: null },
    });
  });

  it("syncs browser URL bar and document.title with project, page, open slot, and popstate navigation", async () => {
    harness = await setupDom("/projects/demo-comic/p/2?slot=s1&tab=director");
    const baseProj = makeProject();
    const page2: Page = {
      ...baseProj.pages[0],
      page_number: 2,
      scene_header: "Scene 2",
      slots: {
        s1: { ...baseProj.pages[0].slots.s1, slot_id: "s1", panel_id: "p2_s1" },
      },
    };
    const twoPageProject: ProjectState = {
      ...baseProj,
      pages: [baseProj.pages[0], page2],
    };
    const engines = makeEngines();

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/health?probe=false") {
        return new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            schema_version: 1,
            dot_status: "online",
            engines: [],
            koma_templates: { turning_point_4panel: TEMPLATE_META },
            template_aliases: {},
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/engines") {
        return new Response(JSON.stringify({ ok: true, engines }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      if (url === "/api/projects") {
        return new Response(
          JSON.stringify({
            ok: true,
            projects: [
              {
                slug: twoPageProject.slug,
                title: twoPageProject.title,
                subtitle: twoPageProject.subtitle,
                issue_badge: twoPageProject.issue_badge,
                page_count: 2,
                autonomy_level: 3,
                updated_at: twoPageProject.updated_at,
                created_at: twoPageProject.created_at,
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } }
        );
      }
      if (url === "/api/projects/demo-comic") {
        return new Response(JSON.stringify({ ok: true, project: twoPageProject }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    await act(async () => {
      harness!.root.render(<App />);
    });

    // 1. Deep-linked via legacy ?slot=s1 upgrades cleanly to canonical /p/2/s/1?tab=director
    expect(harness.getUrl()).toBe("/projects/demo-comic/p/2/s/1?tab=director");
    expect(harness.doc.title).toBe("P2 S1 · Demo Comic — PanelPress");
    expect(harness.container.querySelector('[data-testid="director-vision-badge"]')).toBeTruthy();

    // 2. Flipping to Inspect tab uses replaceState (no spurious Back step)
    const countBeforeTabFlip = harness.historyLog.length;
    const inspectTab = harness.container.querySelector('[data-testid="slot-tab-inspect"]')!;
    await act(async () => {
      inspectTab.click();
    });
    expect(harness.getUrl()).toBe("/projects/demo-comic/p/2/s/1");
    expect(harness.historyLog.slice(countBeforeTabFlip).some((e) => e.kind === "push")).toBe(false);
    expect(harness.historyLog.at(-1)?.kind).toBe("replace");

    // 3. Switching to Page 1 pushes /projects/demo-comic/p/1/s/1
    const page1Btn = harness.container.querySelector('[data-testid="page-chip-1"]')!;
    await act(async () => {
      page1Btn.click();
    });
    expect(harness.getUrl()).toBe("/projects/demo-comic/p/1/s/1");
    expect(harness.historyLog.at(-1)?.kind).toBe("push");
    expect(harness.doc.title).toBe("P1 S1 · Demo Comic — PanelPress");

    // 4. Browser Back via popstate restores Page 2 s1 Director without pushing again
    const countBeforePop = harness.historyLog.length;
    await act(async () => {
      harness!.navigatePopstate("/projects/demo-comic/p/2/s/1?tab=director");
    });
    expect(harness.getUrl()).toBe("/projects/demo-comic/p/2/s/1?tab=director");
    expect(harness.doc.title).toBe("P2 S1 · Demo Comic — PanelPress");
    expect(harness.container.querySelector('[data-testid="director-vision-badge"]')).toBeTruthy();
    expect(harness.historyLog.slice(countBeforePop).some((e) => e.kind === "push")).toBe(false);
  });

  it("DirectorChatPane clears input immediately, collapses embedded controls, shows optimistic turn, and sticky auto-scrolls", async () => {
    harness = await setupDom();
    const project = makeProject();
    const engines = makeEngines();
    let resolveChat!: () => void;
    let rejectChat!: (err: Error) => void;
    let mode: "resolve" | "reject" = "resolve";

    const sendChat = vi.fn(
      (_prompt: string) =>
        new Promise<void>((res, rej) => {
          resolveChat = res;
          rejectChat = rej;
        })
    );

    const renderPane = (streamActive = false, tokenText = "") => (
      <DirectorChatPane
        project={project}
        engines={engines}
        activePageNumber={1}
        activeSlotId="s1"
        embeddedInSlot={true}
        activeSlotHasRender={true}
        lastPlanPreview={null}
        showrunnerStream={{
          active: streamActive,
          currentStep: streamActive ? 2 : 0,
          thoughts: [],
          toolCalls: [],
          tokens: tokenText,
          latestPlan: null,
          autoApplied: false,
        }}
        onChangeAutonomy={async () => {}}
        onChangeWriterEngine={async () => {}}
        onSendChat={sendChat}
      />
    );

    await act(async () => {
      harness!.root.render(renderPane());
    });

    // 1. Embedded mode starts with controls collapsed while Vision badge stays visible
    expect(harness.container.querySelector('[data-testid="director-vision-badge"]')).toBeTruthy();
    expect(harness.container.querySelector('[data-testid="director-controls-panel"]')).toBeNull();

    const controlsToggle = harness.container.querySelector('[data-testid="director-controls-toggle"]')!;
    await act(async () => {
      controlsToggle.click();
    });
    expect(harness.container.querySelector('[data-testid="director-controls-panel"]')).toBeTruthy();
    await act(async () => {
      controlsToggle.click();
    });
    expect(harness.container.querySelector('[data-testid="director-controls-panel"]')).toBeNull();

    // 2. Submitting clears input immediately, disables it, and shows optimistic user turn
    const feed = harness.container.querySelector('[data-testid="director-message-feed"]')!;
    feed.scrollHeight = 800;
    feed.clientHeight = 300;
    feed.scrollTop = 500;

    const chatInput = harness.container.querySelector('[data-testid="director-chat-input"]')!;
    await act(async () => {
      setInputValue(chatInput, "Why did the bear family change?");
    });
    const chatForm = chatInput.parentNode!.parentNode!;
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });

    expect(sendChat).toHaveBeenCalledWith("Why did the bear family change?");
    expect((chatInput as unknown as { value: string }).value).toBe("");
    expect(chatInput.disabled).toBe(true);
    const pendingTurn = harness.container.querySelector('[data-testid="chat-turn-user-pending"]');
    expect(pendingTurn).toBeTruthy();
    expect(pendingTurn!.textContent).toContain("Why did the bear family change?");
    expect(feed.scrollTop).toBe(800);

    // 3. Scroll up pauses auto-scroll and shows Jump to Latest; clicking snaps back
    feed.scrollHeight = 1000;
    feed.scrollTop = 100;
    await act(async () => {
      feed.dispatchEvent(new MiniEvent("scroll", { bubbles: false }));
    });
    await act(async () => {
      harness!.root.render(renderPane(true, "Inspecting P1 S1..."));
    });
    expect(feed.scrollTop).toBe(100);
    const jumpBtn = harness.container.querySelector('[data-testid="director-jump-latest"]');
    expect(jumpBtn).toBeTruthy();
    await act(async () => {
      jumpBtn!.click();
    });
    expect(feed.scrollTop).toBe(1000);
    expect(harness.container.querySelector('[data-testid="director-jump-latest"]')).toBeNull();

    // Resolve first send -> input re-enables
    await act(async () => {
      if (mode === "resolve") resolveChat();
    });
    expect(chatInput.disabled).toBe(false);

    // 4. Rejection restores prompt and displays error
    mode = "reject";
    await act(async () => {
      setInputValue(chatInput, "Retry question");
    });
    await act(async () => {
      chatForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect((chatInput as unknown as { value: string }).value).toBe("");
    await act(async () => {
      rejectChat(new Error("Writer timeout"));
    });
    expect(chatInput.disabled).toBe(false);
    expect((chatInput as unknown as { value: string }).value).toBe("Retry question");
    expect(harness.container.textContent).toContain("Writer timeout");
  });

  it("supports per-project telemetry opt-out in ProjectModal and live ActionPlan progress + cancel", async () => {
    harness = await setupDom();
    const project = makeProject();
    const engines = makeEngines();
    const patchedCalls: Array<{ slug: string; patch: Record<string, unknown> }> = [];
    const cancelledPlanIds: string[] = [];

    await act(async () => {
      harness!.root.render(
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
              autonomy_level: 3,
              updated_at: project.updated_at,
              created_at: project.created_at,
            },
          ]}
          activeProject={project}
          templates={{ turning_point_4panel: TEMPLATE_META } as Record<any, any>}
          engines={engines}
          onSelectProject={() => {}}
          onCreateProject={async () => {}}
          onPatchProject={async (slug, patch) => {
            patchedCalls.push({ slug, patch: patch as Record<string, unknown> });
          }}
        />
      );
    });

    const telemetryCheckbox = harness.container.querySelector(
      '[data-testid="project-telemetry-toggle"]'
    )!;
    await act(async () => {
      setCheckboxChecked(telemetryCheckbox, false);
    });
    expect(patchedCalls).toEqual([
      { slug: "demo-comic", patch: { telemetry_enabled: false } },
    ]);

    const runningPlan: ActionPlan = {
      plan_id: "plan_live_1",
      summary: "Fix p2_s5",
      autonomy_level: 1,
      actions: [
        {
          action_id: "act_1",
          kind: "reroll_render",
          target_page: 2,
          target_slot_id: "s5",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "Render p2_s5",
          diff_preview: {},
          tool_name: "render_and_composite",
          tool_args: { action: "render_slot", page_number: 2, slot_id: "s5" },
        },
      ],
      requires_approval: true,
      approval_reasons: [],
      status: "proposed",
      created_at: "2026-12-01T00:00:00Z",
    };

    await act(async () => {
      harness!.root.render(
        <DirectorChatPane
          project={project}
          engines={engines}
          activePageNumber={2}
          activeSlotId="s5"
          lastPlanPreview={runningPlan}
          busyPlanId="plan_live_1"
          planProgress={{
            plan_live_1: {
              plan_id: "plan_live_1",
              action_index: 2,
              total_actions: 3,
              summary: "Render p2_s5",
              status: "running",
            },
          }}
          onChangeAutonomy={async () => {}}
          onChangeWriterEngine={async () => {}}
          onSendChat={async () => {}}
          onApprovePlan={async () => ({ status: 200 })}
          onRejectPlan={async () => {}}
          onCancelPlan={async (planId) => {
            cancelledPlanIds.push(planId);
          }}
        />
      );
    });

    const progBanner = harness.container.querySelector('[data-testid="plan-progress-plan_live_1"]')!;
    expect(progBanner.textContent).toContain("Action 2/3 · Render p2_s5");
    const cancelBtn = harness.container.querySelector('[data-testid="plan-cancel-plan_live_1"]')!;
    await act(async () => {
      cancelBtn.click();
    });
    expect(cancelledPlanIds).toEqual(["plan_live_1"]);
  });

  it("supports take switching, B5Canvas Auto-Avoid Faces, ProjectModal font pickers, and TelemetryDrawer", async () => {
    harness = await setupDom();
    const project = makeProject({
      active_render_id: "r2",
      renders: [
        {
          render_id: "r1",
          image_path: "renders/r1.png",
          crop_512_path: "renders/r1_512.png",
          width: 1024,
          height: 1024,
          seed: 11,
          engine_id: "old-engine",
          model: "flux1",
          sampler: "DPM++ 2M",
          steps: 20,
          cfg_scale: 4.5,
          is_inpaint: false,
          qa_report: makeQaReport({ eye_band_bbox: [0.35, 0.3, 0.65, 0.4] }),
          created_at: "2026-12-01T00:00:00Z",
        },
        {
          render_id: "r2",
          image_path: "renders/r2.png",
          crop_512_path: "renders/r2_512.png",
          width: 1024,
          height: 1024,
          seed: 28,
          engine_id: "old-engine",
          model: "flux1",
          sampler: "DPM++ 2M",
          steps: 20,
          cfg_scale: 4.5,
          is_inpaint: false,
          qa_report: makeQaReport({ eye_band_bbox: [0.35, 0.3, 0.65, 0.4] }),
          created_at: "2026-12-01T00:01:00Z",
        },
      ],
      balloons: [
        {
          id: "b1",
          speaker: "Kai",
          text: "Look out!",
          position: "auto",
          coords: [0.32, 0.28, 0.66, 0.44],
          tail_target: null,
          lock_coords: true,
        },
      ],
    });
    const engines = makeEngines();
    const takeCalls: Array<{ pageNumber: number; slotId: string; renderId: string }> = [];
    const letteringCommits: Array<{ balloons: any[] }> = [];

    await act(async () => {
      harness!.root.render(
        <SlotSheet
          slug={project.slug}
          pageNumber={1}
          slot={project.pages[0].slots.s1}
          slotRole="Hero"
          engines={engines}
          defaultImageEngineId="old-engine"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          project={project}
          onClose={() => {}}
          onSaveSlot={async () => {}}
          onToggleLock={async () => {}}
          onRenderSlot={async () => {}}
          onRecenterCrop={async () => {}}
          onSelectTake={async (pageNumber, slotId, renderId) => {
            takeCalls.push({ pageNumber, slotId, renderId });
          }}
        />
      );
    });
    const takeR1Btn = harness.container.querySelector('[data-testid="slot-take-r1"]')!;
    await act(async () => {
      takeR1Btn.click();
    });
    expect(takeCalls).toEqual([{ pageNumber: 1, slotId: "s1", renderId: "r1" }]);

    await act(async () => {
      harness!.root.render(
        <B5Canvas
          slug={project.slug}
          page={project.pages[0]}
          templateMeta={TEMPLATE_META}
          mode="letter"
          activeSlotId="s1"
          renderProgress={{}}
          engines={engines}
          defaultImageEngineId="old-engine"
          cacheBust={1}
          dialogueFontFamily='"PanelPressFont_comic_relief", sans-serif'
          sfxFontFamily='"PanelPressFont_creepster", sans-serif'
          onSelectSlot={() => {}}
          onSwipePage={() => {}}
          onToggleSlotLock={async () => {}}
          onCommitLettering={async (_p, _s, lettering) => {
            letteringCommits.push({ balloons: lettering.balloons });
          }}
          onExitLetterMode={() => {}}
          onSubmitInpaint={async () => {}}
        />
      );
    });
    const balloonEl = harness.container.querySelector('[data-testid="letter-balloon-0"]')!;
    expect(balloonEl.style.fontFamily).toContain("PanelPressFont_comic_relief");
    expect(harness.container.querySelector('[data-testid="eye-clearance-warning"]')).not.toBeNull();
    const avoidBtn = harness.container.querySelector('[data-testid="letter-auto-avoid-btn"]')!;
    await act(async () => {
      avoidBtn.click();
    });
    expect(harness.container.querySelector('[data-testid="eye-clearance-warning"]')).toBeNull();
    const doneBtn = harness.container.querySelector('[data-testid="letter-done-btn"]')!;
    await act(async () => {
      doneBtn.click();
    });
    expect(letteringCommits).toHaveLength(1);
    expect(letteringCommits[0].balloons[0].coords).not.toEqual([0.32, 0.28, 0.66, 0.44]);

    const fontPatches: Array<Record<string, unknown>> = [];
    await act(async () => {
      harness!.root.render(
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
              autonomy_level: 3,
              updated_at: project.updated_at,
              created_at: project.created_at,
            },
          ]}
          activeProject={project}
          templates={{ turning_point_4panel: TEMPLATE_META } as Record<any, any>}
          engines={engines}
          onSelectProject={() => {}}
          onCreateProject={async () => {}}
          onPatchProject={async (_slug, patch) => {
            fontPatches.push(patch as Record<string, unknown>);
          }}
        />
      );
    });
    await act(async () => {
      harness!.container.querySelector('[data-testid="tab-edit-project"]')!.click();
    });
    const dlgFontSel = harness.container.querySelector(
      '[data-testid="edit-project-dialogue-font"]'
    )!;
    await act(async () => {
      setSelectValue(dlgFontSel, "comic_relief");
    });
    const editForm = harness.container.querySelector("form")!;
    await act(async () => {
      editForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(fontPatches[0]?.dialogue_font).toBe("comic_relief");

    const fetchCalls: Array<{ url: string; method: string }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : String(input);
      const method = init?.method ?? "GET";
      fetchCalls.push({ url, method });
      const body =
        url.includes("/api/telemetry/recent") && method === "DELETE"
          ? { ok: true, slug: project.slug, removed: 1 }
          : {
              ok: true,
              events: [
                {
                  ts: "2026-12-02T12:00:00Z",
                  event: "render.completed",
                  slug: project.slug,
                  slot_id: "s1",
                  model: "flux1",
                  seed: 28,
                },
              ],
              count: 1,
            };
      return {
        ok: true,
        status: 200,
        headers: new Headers({ "content-type": "application/json" }),
        json: async () => body,
        text: async () => JSON.stringify(body),
      } as unknown as Response;
    }) as typeof fetch;

    await act(async () => {
      harness!.root.render(
        <TelemetryDrawer
          open={true}
          onClose={() => {}}
          activeProject={project}
          onToggleProjectTelemetry={async () => {}}
        />
      );
    });
    expect(harness.container.textContent).toContain("render.completed");
    await act(async () => {
      harness!.container.querySelector('[data-testid="telemetry-clear-btn"]')!.click();
    });
    expect(fetchCalls.some((c) => c.method === "DELETE" && c.url.includes("slug=demo-comic"))).toBe(
      true
    );
  });

  it("CastBibleModal exposes Accessories, Art Style, Sheet Layout, Pose Lock, sufficiency badges, auto-saves before Gen Sheet & Build 3-View Sheet, and previews compiled prompt", async () => {
    const harness = await setupDom();
    const project = makeProject();
    project.cast = {
      jessica: {
        id: "jessica",
        name: "Jessica Rabbit",
        canonical_hair_lock: "long wavy red hair",
        negative_hair_bans: ["blonde hair"],
        default_wardrobe: "red sequined gown",
        accessories: "gold clutch purse",
        lora_name: null,
        lora_strength: 0.75,
        art_style: "",
        sheet_layout: "auto",
        sheet_pose: "a_pose",
        sheet_notes: "",
        sheet_paths: ["cast/jessica/hero.png"],
        variant_sheets: {},
      },
    };

    const savedPayloads: Array<Record<string, unknown>> = [];
    const generatedCalls: Array<{
      profileId: string;
      opts?: {
        engineId?: string | null;
        model?: string | null;
        sheetLayout?: string;
        posePreset?: string;
        usePoseControlnet?: boolean | null;
      };
    }> = [];
    const turnaroundCalls: Array<{
      profileId: string;
      opts?: {
        heroImagePath?: string | null;
        engineId?: string | null;
        model?: string | null;
        posePreset?: string;
        usePoseControlnet?: boolean | null;
      };
    }> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : String(input);
      const body = url.includes("/sheet/preview")
        ? {
            ok: true,
            profile_id: "jessica",
            engine_id: "dt-mac",
            engine_name: "Mac Draw Things",
            model: "wai_shuffle_noob_f16.ckpt",
            model_family: "noobai",
            sufficiency: "recommended",
            sufficiency_reason: "Strong character-sheet adherence (noobai).",
            pose_preset: "a_pose",
            use_pose_controlnet: true,
            pose_controlnet_file: "controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt",
            width: 1344,
            height: 768,
            seed: 888201,
            sheet_layout: "turnaround",
            art_style: "1980s hand-drawn cel animation, film noir lighting",
            positive_prompt: "Jessica Rabbit, long wavy red hair, silver vintage mic",
            negative_prompt: "worst quality, blonde hair",
            raw_prompt_override: true,
            reference_image_path: null,
            source_fields: {},
            warnings: ["Test warning"],
          }
        : { ok: true, models: [] };
      return {
        ok: true,
        status: 200,
        headers: new Headers({ "content-type": "application/json" }),
        json: async () => body,
        text: async () => JSON.stringify(body),
      } as unknown as Response;
    }) as typeof fetch;

    await act(async () => {
      harness.root.render(
        <CastBibleModal
          open={true}
          onClose={() => {}}
          project={project}
          engines={makeEngines()}
          installedLoras={[]}
          cacheBust={1}
          onSaveCast={async (nextCast) => {
            savedPayloads.push(nextCast as Record<string, unknown>);
          }}
          onGenerateCastSheet={async (profileId, opts) => {
            generatedCalls.push({ profileId, opts });
          }}
          onBuildTurnaroundSheet={async (profileId, opts) => {
            turnaroundCalls.push({ profileId, opts });
          }}
          onGenerateMissingSheets={async () => {}}
          onRemoveCastSheet={async () => {}}
        />
      );
    });

    const accBox = harness.container.querySelector('[data-testid="cast-accessories-jessica"]')!;
    const layoutSelect = harness.container.querySelector('[data-testid="cast-layout-select-jessica"]')!;
    const poseSelect = harness.container.querySelector('[data-testid="cast-pose-select-jessica"]')!;
    const artStyleInput = harness.container.querySelector('[data-testid="cast-art-style-jessica"]')!;
    expect(accBox).toBeTruthy();
    expect(accBox._value).toBe("gold clutch purse");
    expect(layoutSelect).toBeTruthy();
    expect(poseSelect).toBeTruthy();
    expect(artStyleInput).toBeTruthy();

    await act(async () => {
      setInputValue(accBox, "silver vintage mic");
      setInputValue(layoutSelect, "turnaround");
      setInputValue(poseSelect, "relaxed_standing");
      setInputValue(artStyleInput, "1980s hand-drawn cel animation, film noir lighting");
    });

    const inspectBtn = harness.container.querySelector(
      '[data-testid="cast-inspect-prompt-jessica"]'
    )!;
    await act(async () => {
      inspectBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    await act(async () => {
      await Promise.resolve();
    });

    const previewBox = harness.container.querySelector(
      '[data-testid="cast-prompt-preview-jessica"]'
    );
    expect(previewBox?.textContent).toContain("1344×768");
    expect(previewBox?.textContent).toContain("silver vintage mic");
    expect(previewBox?.textContent).toContain("Test warning");
    const suffBadge = harness.container.querySelector(
      '[data-testid="cast-sufficiency-badge-jessica"]'
    );
    expect(suffBadge?.textContent).toContain("noobai");
    expect(suffBadge?.textContent).toContain("recommended");
    const poseCnBadge = harness.container.querySelector(
      '[data-testid="cast-pose-cn-badge-jessica"]'
    );
    expect(poseCnBadge?.textContent).toContain("controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt");

    const genBtn = harness.container.querySelector('[data-testid="cast-modal-gen-jessica"]')!;
    await act(async () => {
      genBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });

    expect(savedPayloads.length).toBe(1);
    const savedJessica = savedPayloads[0].jessica as {
      accessories?: string;
      sheet_layout?: string;
      sheet_pose?: string;
    };
    expect(savedJessica.accessories).toBe("silver vintage mic");
    expect(savedJessica.sheet_layout).toBe("turnaround");
    expect(savedJessica.sheet_pose).toBe("relaxed_standing");
    expect(generatedCalls.length).toBe(1);
    expect(generatedCalls[0].profileId).toBe("jessica");

    const turnaroundBtn = harness.container.querySelector(
      '[data-testid="cast-modal-turnaround-jessica"]'
    )!;
    expect(turnaroundBtn).toBeTruthy();
    await act(async () => {
      setInputValue(poseSelect, "relaxed_standing");
    });
    await act(async () => {
      turnaroundBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(turnaroundCalls.length).toBe(1);
    expect(turnaroundCalls[0].profileId).toBe("jessica");
    expect(turnaroundCalls[0].opts?.posePreset).toBe("relaxed_standing");
    expect(turnaroundCalls[0].opts?.heroImagePath).toBe("cast/jessica/hero.png");
  });

  it("CastBibleModal displays live latest_sheet_qa while dirty and merges live sheets on Save Cast", async () => {
    const harness = await setupDom();
    const savedPayloads: Array<Record<string, unknown>> = [];

    const baseProject = makeProject();
    baseProject.slug = "live-cast-merge";
    baseProject.cast = {
      ella: {
        id: "ella",
        name: "Ella",
        canonical_hair_lock: "golden blonde updo",
        default_wardrobe: "brown kitchen apron",
        accessories: "freckles",
        negative_hair_bans: [],
        lora_name: null,
        lora_strength: 0.75,
        art_style: "graphic novel",
        sheet_layout: "portrait",
        sheet_pose: "a_pose",
        sheet_notes: "",
        sheet_paths: ["cast/ella_v1.png"],
        variant_sheets: {},
        latest_sheet_qa: null,
      },
    };

    await act(async () => {
      harness.root.render(
        <CastBibleModal
          open={true}
          onClose={() => {}}
          project={baseProject}
          engines={[]}
          installedLoras={[]}
          cacheBust={1}
          onSaveCast={async (nextCast) => {
            savedPayloads.push(nextCast);
          }}
          onGenerateCastSheet={async () => {}}
          onRemoveCastSheet={async () => {}}
        />
      );
    });

    // User makes an unsaved edit (dirty=true)
    const accBox = harness.container.querySelector('[data-testid="cast-accessories-ella"]')!;
    await act(async () => {
      setInputValue(accBox, "freckles and teal hair ribbon");
    });

    // Meanwhile an SSE update delivers a newly auto-healed cast sheet + latest_sheet_qa
    const updatedProject = makeProject();
    updatedProject.slug = "live-cast-merge";
    updatedProject.cast = {
      ella: {
        ...baseProject.cast.ella,
        sheet_paths: ["cast/ella_v2_healed.png"],
        latest_sheet_qa: {
          passed: true,
          score: 96,
          vlm_mode: "tiiny_vlm",
          vlm_model: "abliterated-vlm",
          effective_layout: "portrait",
          figure_count: 1,
          row_count: 1,
          layout_ok: true,
          studio_background_ok: true,
          full_body_ok: true,
          trait_adherence_ok: true,
          view_consistency_ok: true,
          art_quality_ok: true,
          width: 832,
          height: 1216,
          studio_bg_cv_ok: true,
          defects: [],
          reroll_recommended: false,
          notes: "Clean healed portrait.",
          sheet_path: "cast/ella_v2_healed.png",
          auto_healed: true,
          heal_action: "reroll_seed",
        },
      },
    };

    await act(async () => {
      harness.root.render(
        <CastBibleModal
          open={true}
          onClose={() => {}}
          project={updatedProject}
          engines={[]}
          installedLoras={[]}
          cacheBust={2}
          onSaveCast={async (nextCast) => {
            savedPayloads.push(nextCast);
          }}
          onGenerateCastSheet={async () => {}}
          onRemoveCastSheet={async () => {}}
        />
      );
    });

    // Live QA badge must appear even while draftCast is dirty
    const qaBox = harness.container.querySelector('[data-testid="cast-sheet-qa-ella"]');
    expect(qaBox?.textContent).toContain("96/100");
    expect(qaBox?.textContent).toContain("Auto-Healed");

    // Clicking Save Cast must keep user's text edit AND preserve live sheet_paths & latest_sheet_qa
    const saveBtn = harness.container.querySelector('[data-testid="cast-modal-save-btn"]')!;
    await act(async () => {
      saveBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(savedPayloads.length).toBe(1);
    const savedElla = savedPayloads[0].ella as {
      accessories?: string;
      sheet_paths?: string[];
      latest_sheet_qa?: { score?: number; sheet_path?: string } | null;
    };
    expect(savedElla.accessories).toBe("freckles and teal hair ribbon");
    expect(savedElla.sheet_paths).toEqual(["cast/ella_v2_healed.png"]);
    expect(savedElla.latest_sheet_qa?.score).toBe(96);
    expect(savedElla.latest_sheet_qa?.sheet_path).toBe("cast/ella_v2_healed.png");
  });

  it("Wave 4 Letter Mode: corner resize drag, inline text edit, SFX arrow nudge, Reset Auto, and Done commit", async () => {
    const harness = await setupDom();
    const proj = makeProject();
    const s1 = proj.pages[0].slots.s1;
    s1.balloons = [
      {
        id: "bal_w4",
        speaker: "Kuro",
        text: "Initial line",
        style: "speech",
        position: "auto",
        coords: [0.1, 0.1, 0.5, 0.3],
        lock_coords: true,
        tail_target: [0.4, 0.45],
      },
    ];
    s1.sfx = [
      {
        id: "sfx_w4",
        text: "SLASH!",
        position: "auto",
        coords: [0.5, 0.5],
        color: "#fd79a8",
        outline_color: "#10131a",
      },
    ];

    const tpl: KomaTemplateMeta = {
      description: "Test 1-panel",
      is_cover: false,
      cover_role: null,
      slot_count: 1,
      inset_slots: [],
      slots: [
        {
          slot_id: "s1",
          role: "hero",
          bbox: [0, 0, 1280, 1816],
          polygon: [
            [0, 0],
            [1280, 0],
            [1280, 1816],
            [0, 1816],
          ],
          native_size: [64, 64],
          is_inset: false,
        },
      ],
    };

    const committed: Array<{
      balloons: Slot["balloons"];
      captions: Slot["captions"];
      sfx: Slot["sfx"];
    }> = [];
    let exited = false;

    await act(async () => {
      harness.root.render(
        <B5Canvas
          slug={proj.slug}
          page={proj.pages[0]}
          templateMeta={tpl}
          mode="letter"
          activeSlotId="s1"
          renderProgress={{}}
          engines={[]}
          defaultImageEngineId="blueprint-local"
          cacheBust={1}
          onSelectSlot={() => {}}
          onSwipePage={() => {}}
          onToggleSlotLock={async () => {}}
          onCommitLettering={async (_p, _s, lettering) => {
            committed.push(lettering);
          }}
          onExitLetterMode={() => {
            exited = true;
          }}
          onSubmitInpaint={async () => {}}
        />
      );
    });

    const overlay = harness.container.querySelector('[data-testid="letter-overlay"]')!;
    const seHandle = harness.container.querySelector('[data-testid="letter-balloon-resize-0-se"]')!;
    expect(overlay).not.toBeNull();
    expect(seHandle).not.toBeNull();

    // Drag SE resize handle +60px right, +40px down (triggers resizeNormRect + selects balloon)
    await act(async () => {
      seHandle.dispatchEvent(
        new MiniEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: 100, clientY: 100 })
      );
      overlay.dispatchEvent(
        new MiniEvent("pointermove", { bubbles: true, pointerId: 1, clientX: 160, clientY: 140 })
      );
      overlay.dispatchEvent(
        new MiniEvent("pointerup", { bubbles: true, pointerId: 1, clientX: 160, clientY: 140 })
      );
    });

    // Inline inspector must appear with text input & Reset Auto button
    const textInput = harness.container.querySelector('[data-testid="letter-inline-text"]')!;
    expect(textInput).not.toBeNull();
    await act(async () => {
      setInputValue(textInput, "Edited in browser!");
    });

    // Nudge SFX with keyboard ArrowRight
    const sfxEl = harness.container.querySelector('[data-testid="letter-sfx-0"]')!;
    expect(sfxEl.getAttribute("tabindex")).toBe("0");
    await act(async () => {
      sfxEl.dispatchEvent(
        new MiniEvent("keydown", { bubbles: true, cancelable: true, key: "ArrowRight" })
      );
    });

    // Commit via Done button
    const doneBtn = harness.container.querySelector('[data-testid="letter-done-btn"]')!;
    await act(async () => {
      doneBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });

    expect(exited).toBe(true);
    expect(committed).toHaveLength(1);
    const savedBal = committed[0].balloons[0];
    expect(savedBal.text).toBe("Edited in browser!");
    expect(savedBal.lock_coords).toBe(true);
    expect(savedBal.coords![2]).toBeGreaterThan(0.5);
    expect(savedBal.coords![3]).toBeGreaterThan(0.3);
    expect(committed[0].sfx[0].coords![0]).toBeCloseTo(0.53, 2);
  });

  it("Wave 4 Mask Mode: Invert -> Undo -> Redo -> Directive 5 gate -> Apply Inpaint", async () => {
    const harness = await setupDom();
    const proj = makeProject();
    proj.pages[0].slots.s1.renders = [];
    proj.pages[0].slots.s1.active_render_id = null;
    const tpl: KomaTemplateMeta = {
      description: "Test 1-panel",
      is_cover: false,
      cover_role: null,
      slot_count: 1,
      inset_slots: [],
      slots: [
        {
          slot_id: "s1",
          role: "hero",
          bbox: [0, 0, 1280, 1816],
          polygon: [
            [0, 0],
            [1280, 0],
            [1280, 1816],
            [0, 1816],
          ],
          native_size: [64, 64],
          is_inset: false,
        },
      ],
    };

    const inpaintCalls: Array<{ mask_b64: string; prompt: string }> = [];

    await act(async () => {
      harness.root.render(
        <B5Canvas
          slug={proj.slug}
          page={proj.pages[0]}
          templateMeta={tpl}
          mode="mask"
          activeSlotId="s1"
          renderProgress={{}}
          engines={[]}
          defaultImageEngineId="blueprint-local"
          cacheBust={1}
          onSelectSlot={() => {}}
          onSwipePage={() => {}}
          onToggleSlotLock={async () => {}}
          onCommitLettering={async () => {}}
          onExitLetterMode={() => {}}
          onSubmitInpaint={async (_p, _s, payload) => {
            inpaintCalls.push({ mask_b64: payload.mask_b64, prompt: payload.prompt });
          }}
        />
      );
    });

    const applyBtn = harness.container.querySelector('[data-testid="mask-apply-inpaint-btn"]')!;
    const invertBtn = harness.container.querySelector('[data-testid="mask-tool-invert"]')!;
    const undoBtn = harness.container.querySelector('[data-testid="mask-tool-undo"]')!;
    const redoBtn = harness.container.querySelector('[data-testid="mask-tool-redo"]')!;
    const pxBadge = harness.container.querySelector('[data-testid="mask-active-pixels"]')!;

    // Initially 0 active px -> Apply disabled
    expect(pxBadge.textContent).toContain("0 / 100 px");
    expect(applyBtn.disabled).toBe(true);

    // Invert empty 64x64 canvas -> 4096 active px -> Apply enabled
    await act(async () => {
      invertBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(pxBadge.textContent).toContain("4096 / 100 px");
    expect(applyBtn.disabled).toBe(false);

    // Undo -> back to 0 active px -> Apply disabled
    await act(async () => {
      undoBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(pxBadge.textContent).toContain("0 / 100 px");
    expect(applyBtn.disabled).toBe(true);

    // Redo -> back to 4096 active px -> Apply Inpaint submits PNG base64
    await act(async () => {
      redoBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(pxBadge.textContent).toContain("4096 / 100 px");

    await act(async () => {
      applyBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(inpaintCalls).toHaveLength(1);
    expect(inpaintCalls[0].mask_b64.length).toBeGreaterThan(20);
  });

  it("Wave 4 PanelQuickDrawer: ref toggle, model override on 1-Click Reroll, and Save Refs & Reroll", async () => {
    const harness = await setupDom();
    const proj = makeProject();
    proj.cast = {
      akira: {
        id: "akira",
        name: "Akira",
        canonical_hair_lock: "spiky hair",
        negative_hair_bans: [],
        default_wardrobe: "red jacket",
        accessories: "",
        lora_name: null,
        lora_strength: 0.75,
        sheet_paths: ["cast/akira_1.png", "cast/akira_2.png"],
        variant_sheets: {},
      },
    };
    proj.locations = {
      alley: {
        id: "alley",
        name: "Rainy Alley",
        visual_description: "wet neon alley",
        lighting_mood: "noir",
        art_style: "anime",
        sheet_paths: ["locations/alley_plate.png"],
        notes: "",
      },
    };
    const slot = proj.pages[0].slots.s1;
    slot.engine_id = "gemini-cloud";
    slot.reference_images = ["cast/akira_1.png"];
    slot.character_profile_ids = ["akira"];

    const engines: EngineEntry[] = [
      {
        id: "gemini-cloud",
        name: "Gemini Image",
        role: "image",
        adapter: "gemini_image",
        enabled: true,
        endpoint: "https://generativelanguage.googleapis.com/v1beta",
        secret_env: null,
        api_key_env: "GEMINI_API_KEY",
        default_model: "gemini-2.5-flash-image",
        max_refs: 14,
        npu_cap_pct: 88,
        device_limits: null,
        guard_policy: null,
        extra: {},
        last_probe: {
          engine_id: "gemini-cloud",
          adapter: "gemini_image",
          status: "online",
          online: true,
          url: "https://generativelanguage.googleapis.com/v1beta",
          protocol: "http",
          active_model: "gemini-2.5-flash-image",
          models: ["gemini-2.5-flash-image", "gemini-2.5-pro-image"],
          samplers: [],
          vlm_models: [],
          loaded_models: [],
          inventory: {},
          npu_used: null,
          npu_cap: null,
          npu_headroom: null,
          error: null,
          shared_secret_missing: false,
          wedged: false,
          headroom: null,
          details: {},
          probed_at: "2026-12-14T00:00:00Z",
        },
        approval: null,
        active_render: null,
      },
    ];

    const savedPatches: Array<Partial<Slot>> = [];
    const renderCalls: Array<{ engineId?: string | null; seed?: number | null }> = [];

    await act(async () => {
      harness.root.render(
        <PanelQuickDrawer
          open={true}
          slug={proj.slug}
          pageNumber={1}
          slot={slot}
          project={proj}
          engines={engines}
          defaultImageEngineId="gemini-cloud"
          installedModels={[
            {
              file: "gemini-2.5-flash-image",
              name: "Gemini 2.5 Flash Image",
              family: "cloud",
              installed: true,
              loaded: true,
              source: "installed",
              media_type: "image",
            },
            {
              file: "gemini-2.5-pro-image",
              name: "Gemini 2.5 Pro Image",
              family: "cloud",
              installed: true,
              loaded: false,
              source: "installed",
              media_type: "image",
            },
          ]}
          cacheBust={1}
          onClose={() => {}}
          onSaveSlot={async (_p, _s, patch) => {
            savedPatches.push(patch);
          }}
          onRenderSlot={async (_p, _s, opts) => {
            renderCalls.push({ engineId: opts.engineId, seed: opts.seed });
          }}
          onSwitchMode={() => {}}
          onOpenFullInspector={() => {}}
        />
      );
    });

    // Change model override and click 1-Click Reroll -> must persist model override before rendering
    const modelSel = harness.container.querySelector('[data-testid="quick-model-select"]')!;
    await act(async () => {
      setInputValue(modelSel, "gemini-2.5-pro-image");
    });
    const rerollBtn = harness.container.querySelector('[data-testid="quick-reroll-btn"]')!;
    await act(async () => {
      rerollBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(savedPatches).toHaveLength(1);
    expect(savedPatches[0].model).toBe("gemini-2.5-pro-image");
    expect(renderCalls).toHaveLength(1);
    expect(renderCalls[0].seed).toBeGreaterThan(0);

    // Toggle second cast sheet + location plate, then Save Refs & Reroll
    const secondSheetBtn = harness.container.querySelector('[data-testid="quick-ref-cast-akira-1"]')!;
    const locBtn = harness.container.querySelector('[data-testid="quick-ref-loc-alley"]')!;
    await act(async () => {
      secondSheetBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
      locBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    const budget = harness.container.querySelector('[data-testid="quick-ref-budget-badge"]')!;
    expect(budget.textContent).toContain("3 / 14 refs");

    const saveRerollBtn = harness.container.querySelector('[data-testid="quick-save-reroll-btn"]')!;
    await act(async () => {
      saveRerollBtn.dispatchEvent(new MiniEvent("click", { bubbles: true }));
    });
    expect(savedPatches).toHaveLength(2);
    expect(savedPatches[1].reference_images).toEqual([
      "cast/akira_1.png",
      "cast/akira_2.png",
      "locations/alley_plate.png",
    ]);
    expect(savedPatches[1].location_id).toBe("alley");
    expect(renderCalls).toHaveLength(2);
  });

  it("PanelQuickDrawer fetches and filters image-only models for unprobed non-default engines on cold load", async () => {
    const harness = await setupDom();
    const proj = makeProject();
    const slot = proj.pages[0].slots.s1;
    slot.engine_id = "local-tiiny";

    const unprobedTiiny: EngineEntry = {
      id: "local-tiiny",
      name: "Tiiny NPU Engine",
      role: "both",
      adapter: "tiiny_ai",
      enabled: true,
      endpoint: "https://example.invalid:8080",
      secret_env: null,
      api_key_env: null,
      default_model: "orcarouter/Qwen4-35B-A3B-Uncensored",
      max_refs: 3,
      npu_cap_pct: 88,
      device_limits: null,
      guard_policy: null,
      extra: {},
      last_probe: {
        engine_id: "local-tiiny",
        adapter: "tiiny_ai",
        status: "unknown",
        online: false,
        url: "https://example.invalid:8080",
        protocol: "http",
        active_model: "orcarouter/Qwen4-35B-A3B-Uncensored",
        models: [],
        samplers: [],
        vlm_models: [],
        loaded_models: [],
        inventory: {},
        npu_used: null,
        npu_cap: null,
        npu_headroom: null,
        error: null,
        shared_secret_missing: false,
        wedged: false,
        headroom: null,
        details: {},
        probed_at: "2026-12-14T00:00:00Z",
      },
      approval: null,
      active_render: null,
    };

    const fetchSpy = vi.spyOn(api, "fetchEngineModels").mockResolvedValue({
      ok: true,
      engine_id: "local-tiiny",
      adapter: "tiiny_ai",
      status: "online",
      online: true,
      active_model: "orcarouter/Qwen4-35B-A3B-Uncensored",
      default_model: "Tongyi-MAI/Z-Image-Turbo",
      node_agent_configured: false,
      installed_count: 4,
      catalog_count: 0,
      models: [
        {
          file: "orcarouter/Qwen4-35B-A3B-Uncensored",
          name: "Qwen4",
          family: "qwen",
          media_type: "text",
          installed: true,
          loaded: true,
          source: "installed",
        },
        {
          file: "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
          name: "TTS",
          family: "qwen",
          media_type: "audio",
          installed: true,
          loaded: true,
          source: "installed",
        },
        {
          file: "Tongyi-MAI/Z-Image-Turbo",
          name: "Z-Image-Turbo",
          family: "z_image",
          media_type: "image",
          installed: true,
          loaded: true,
          source: "installed",
        },
        {
          file: "abenzerps/Qwen-Image-2.1-Uncensored-Quantized",
          name: "Qwen-Image-2.1",
          family: "qwen_image",
          media_type: "image",
          installed: true,
          loaded: false,
          source: "installed",
        },
      ],
      active_downloads: [],
    });

    await act(async () => {
      harness.root.render(
        <PanelQuickDrawer
          open={true}
          slug={proj.slug}
          pageNumber={1}
          slot={slot}
          project={proj}
          engines={[unprobedTiiny]}
          defaultImageEngineId="gemini-cloud"
          cacheBust={1}
          onClose={() => {}}
          onSaveSlot={async () => {}}
          onRenderSlot={async () => {}}
          onSwitchMode={() => {}}
          onOpenFullInspector={() => {}}
        />
      );
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(fetchSpy).toHaveBeenCalledWith("local-tiiny", {
      includeCatalog: false,
      includeVideo: false,
    });
    const modelSel = harness.container.querySelector('[data-testid="quick-model-select"]')!;
    const optionValues = modelSel
      .querySelectorAll("option")
      .map(
        (opt) =>
          (opt as { value?: string; getAttribute?: (k: string) => string | null }).value ??
          opt.getAttribute?.("value") ??
          opt.textContent ??
          ""
      );
    expect(optionValues).toContain("Tongyi-MAI/Z-Image-Turbo");
    expect(optionValues).toContain("abenzerps/Qwen-Image-2.1-Uncensored-Quantized");
    expect(optionValues).not.toContain("orcarouter/Qwen4-35B-A3B-Uncensored");
    expect(optionValues.some((v) => v.includes("VoiceDesign"))).toBe(false);
  });

  it("DirectorChatPane quick-reply chips prefill without sending and Stop buttons halt active turns", async () => {
    harness = await setupDom();
    let sentPrompts: string[] = [];
    let stopCount = 0;
    let resolveTurn!: () => void;

    const project: ProjectState = { ...makeProject({}, []), cast: {} };

    await act(async () => {
      harness!.root.render(
        <DirectorChatPane
          project={project}
          engines={[]}
          activePageNumber={1}
          activeSlotId="s1"
          lastPlanPreview={null}
          showrunnerStream={{
            active: false,
            currentStep: 0,
            thoughts: [],
            tokens: "",
            toolCalls: [],
            latestPlan: null,
            autoApplied: false,
          }}
          onChangeAutonomy={async () => {}}
          onChangeWriterEngine={async () => {}}
          onSendChat={async (txt) => {
            sentPrompts.push(txt);
            await new Promise<void>((res) => {
              resolveTurn = res;
            });
          }}
          onStopChat={async () => {
            stopCount += 1;
            resolveTurn?.();
          }}
        />
      );
    });

    // Clicking Draft Cast & Premise must prefill the input, NEVER auto-send
    const draftChip = harness.container.querySelector('[data-testid="director-chip-draft-cast"]')!;
    await act(async () => {
      draftChip.click();
    });
    expect(sentPrompts).toEqual([]);
    const inputEl = harness.container.querySelector(
      '[data-testid="director-chat-input"]'
    ) as MiniHTMLInputElement;
    expect(inputEl.value).toContain("Draft a 2-character cast");

    // Submit the edited prompt, then verify both Stop buttons appear and clicking Stop halts it
    const formEl = harness.container.querySelector("form")!;
    await act(async () => {
      formEl.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    const stopBtn = harness.container.querySelector('[data-testid="director-chat-stop"]')!;
    expect(stopBtn).not.toBeNull();
    // While sending, showrunner-live-stream renders immediately with bouncing thinking dots
    const dotsWhileSending = harness.container.querySelector(
      '[data-testid="showrunner-thinking-dots"]'
    );
    expect(dotsWhileSending).not.toBeNull();
    await act(async () => {
      stopBtn.click();
    });
    expect(stopCount).toBe(1);
    expect(harness.container.querySelector('[data-testid="director-chat-send"]')).not.toBeNull();
    expect(harness.container.querySelector('[data-testid="showrunner-thinking-dots"]')).toBeNull();
  });

  it("collapses resolved ActionPlans, keeps proposed plans expanded, and keeps latest turns at bottom of feed", async () => {
    harness = await setupDom();

    const appliedPlan: ActionPlan = {
      plan_id: "plan_applied_1",
      summary: "Updated P1 s1 prompt",
      autonomy_level: 4,
      actions: [
        {
          action_id: "act_applied_1",
          kind: "edit_text_prompt",
          target_page: 1,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "Update s1 dialogue",
          diff_preview: {},
          tool_name: "update_panel_slot",
          tool_args: {},
        },
      ],
      requires_approval: false,
      approval_reasons: [],
      status: "applied",
      created_at: "2026-12-01T00:00:00Z",
    };

    const proposedPlan: ActionPlan = {
      plan_id: "plan_proposed_2",
      summary: "Render P1 s2 draft",
      autonomy_level: 1,
      actions: [
        {
          action_id: "act_prop_2",
          kind: "render_empty_or_draft",
          target_page: 1,
          target_slot_id: "s2",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "Render s2 draft",
          diff_preview: {},
          tool_name: "render_slot",
          tool_args: {},
        },
      ],
      requires_approval: true,
      approval_reasons: ["Manual L1 review"],
      status: "proposed",
      created_at: "2026-12-01T00:01:00Z",
    };

    const otherThreadPlan: ActionPlan = {
      plan_id: "plan_other_thread",
      summary: "Other thread plan",
      autonomy_level: 1,
      actions: [
        {
          action_id: "act_other_1",
          kind: "edit_text_prompt",
          target_page: 2,
          target_slot_id: "s1",
          targets_locked_or_approved: false,
          requires_protected_node: false,
          summary: "Edit page 2",
          diff_preview: {},
          tool_name: "update_panel_slot",
          tool_args: {},
        },
      ],
      requires_approval: true,
      approval_reasons: [],
      status: "proposed",
      created_at: "2026-12-01T00:02:00Z",
    };

    const project: ProjectState = {
      ...makeProject({}, [appliedPlan, proposedPlan, otherThreadPlan]),
      active_thread_id: "thr_main",
      chat_threads: [
        {
          thread_id: "thr_main",
          title: "Main",
          created_at: "2026-12-01T00:00:00Z",
          updated_at: "2026-12-01T00:00:00Z",
          messages: [
            {
              turn_id: "turn_1",
              role: "assistant",
              content: "Done updating s1.",
              model: "test-writer",
              engine_id: "writer-1",
              mode: "tool_loop",
              elapsed_sec: 1.0,
              reasoning: null,
              tool_trace: [],
              plan_id: "plan_applied_1",
              created_at: "2026-12-01T00:00:00Z",
            },
          ],
        },
        {
          thread_id: "thr_other",
          title: "Other",
          created_at: "2026-12-01T00:02:00Z",
          updated_at: "2026-12-01T00:02:00Z",
          messages: [
            {
              turn_id: "turn_other",
              role: "assistant",
              content: "Staged page 2",
              model: "test-writer",
              engine_id: "writer-1",
              mode: "tool_loop",
              elapsed_sec: 1.0,
              reasoning: null,
              tool_trace: [],
              plan_id: "plan_other_thread",
              created_at: "2026-12-01T00:02:00Z",
            },
          ],
        },
      ],
    };

    let resolveChat!: () => void;

    await act(async () => {
      harness!.root.render(
        <DirectorChatPane
          project={project}
          engines={[]}
          activePageNumber={1}
          activeSlotId="s1"
          lastPlanPreview={null}
          showrunnerStream={{
            active: false,
            currentStep: 0,
            thoughts: [],
            tokens: "",
            toolCalls: [],
            latestPlan: null,
            autoApplied: false,
          }}
          onChangeAutonomy={async () => {}}
          onChangeWriterEngine={async () => {}}
          onSendChat={async () => {
            await new Promise<void>((res) => {
              resolveChat = res;
            });
          }}
          onApprovePlan={async () => ({ status: 200 })}
          onRejectPlan={async () => {}}
        />
      );
    });

    // Applied plan renders collapsed by default (no Plan ID detail rendered), proposed plan expanded
    const appliedToggle = harness.container.querySelector(
      '[data-testid="action-plan-toggle-plan_applied_1"]'
    )!;
    expect(appliedToggle.getAttribute("aria-expanded")).toBe("false");
    const appliedCard = harness.container.querySelector('[data-plan-id="plan_applied_1"]')!;
    expect(appliedCard.textContent).not.toContain("Plan ID: plan_applied_1");

    // Clicking toggle expands the applied plan details
    await act(async () => {
      appliedToggle.click();
    });
    expect(appliedToggle.getAttribute("aria-expanded")).toBe("true");
    expect(appliedCard.textContent).toContain("Plan ID: plan_applied_1");

    // Proposed plan starts expanded and can toggle closed
    const proposedToggle = harness.container.querySelector(
      '[data-testid="action-plan-toggle-plan_proposed_2"]'
    )!;
    expect(proposedToggle.getAttribute("aria-expanded")).toBe("true");
    expect(harness.container.querySelector('[data-testid="plan-approve-plan_proposed_2"]')).not.toBeNull();

    // Plan linked to another thread MUST NOT leak into active thread
    expect(harness.container.querySelector('[data-plan-id="plan_other_thread"]')).toBeNull();

    // Submit a new message: unlinked proposed plan MUST appear BEFORE pending user bubble and thinking dots
    const inputEl = harness.container.querySelector(
      '[data-testid="director-chat-input"]'
    ) as MiniHTMLInputElement;
    await act(async () => {
      setInputValue(inputEl, "Continue scene 3");
    });
    const formEl = harness.container.querySelector("form")!;
    await act(async () => {
      formEl.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });

    const feed = harness.container.querySelector('[data-testid="director-message-feed"]')!;
    const directIds = feed.children.map(
      (el) => el.getAttribute("data-plan-id") || el.getAttribute("data-testid") || ""
    );
    const planIdx = directIds.indexOf("plan_proposed_2");
    const pendingIdx = directIds.indexOf("chat-turn-user-pending");
    const liveIdx = directIds.indexOf("showrunner-live-stream");
    expect(planIdx).toBeGreaterThan(-1);
    expect(pendingIdx).toBeGreaterThan(planIdx);
    expect(liveIdx).toBeGreaterThan(pendingIdx);
    expect(
      feed.children[liveIdx].querySelector('[data-testid="showrunner-thinking-dots"]')
    ).not.toBeNull();

    await act(async () => {
      resolveChat();
    });
  });

  it("Wave 8 stateful UI: ProjectModal StylePresetGallery syncs Print Finish & ComicPlayerModal toggles Spatial Stereo + Reverb into Export WAV", async () => {
    vi.spyOn(api, "listStylePresets").mockResolvedValue({
      presets: [],
    });
    const exportSpy = vi.spyOn(api, "exportAudioDrama").mockResolvedValue({
      ok: true,
      slug: "wave8-ui",
      audio_path: "exports/wave8-ui_audio_drama.wav",
      audio_url: "/api/projects/wave8-ui/files/exports/wave8-ui_audio_drama.wav",
      sample_rate: 24000,
      duration_sec: 4.2,
      beat_count: 2,
      spoken_count: 1,
      sfx_count: 1,
      channels: 1,
      stereo: false,
      reverb_amount: 0.42,
      spatial_panned_beats: 0,
      warnings: [],
    });
    vi.spyOn(api, "getPlaybackScript").mockResolvedValue({
      ok: true,
      slug: "wave8-ui",
      title: "Wave 8 UI",
      voice_mode: "cast",
      reading_direction: "ltr",
      tts_model: "kokoro",
      beat_count: 1,
      spoken_count: 1,
      cached_count: 0,
      estimated_duration_sec: 1.5,
      beats: [
        {
          beat_id: "b1",
          kind: "balloon",
          page_number: 1,
          template_id: "full_bleed_splash_1panel",
          is_cover: false,
          cover_role: null,
          slot_id: "s1",
          panel_id: "p1_s1",
          speaker: "Celeste",
          cast_id: "celeste",
          style: "speech",
          text: "The seventh gear is waking.",
          voice_instruct: "clear",
          cache_key: "k1",
          cached: false,
          audio_url: null,
          duration_sec: 1.5,
          panel_bbox: [0, 0, 1, 1],
          item_coords: [0.1, 0.1, 0.3, 0.3],
          pan: -0.45,
          page_image_url: null,
          panel_image_url: null,
        },
      ],
    });

    const h = await setupDom();
    harness = h;
    const createdPayloads: Array<Record<string, unknown>> = [];
    await act(async () => {
      h.root.render(
        <ProjectModal
          open
          onClose={() => {}}
          projects={[]}
          activeProject={null}
          templates={{ turning_point_4panel: TEMPLATE_META } as Record<any, any>}
          engines={[]}
          fonts={[]}
          onSelectProject={() => {}}
          onCreateProject={async (payload) => {
            createdPayloads.push(payload as unknown as Record<string, unknown>);
          }}
          onPatchProject={async () => {}}
        />
      );
    });

    // Click New Project style preset card for Art Nouveau Mucha -> submit form to prove Print Finish synced to ukiyoe_washi
    const muchaCard = h.container.querySelector('[data-testid="style-card-art_nouveau_mucha"]')!;
    expect(muchaCard).not.toBeNull();
    await act(async () => {
      muchaCard.click();
    });
    const titleInput = h.container.querySelector('input[placeholder*="Midnight"]') as MiniHTMLInputElement | null;
    const allInputs = h.container.querySelectorAll("input");
    const targetTitleInput = titleInput ?? (allInputs.find((el) => el.getAttribute("type") === "text") as MiniHTMLInputElement);
    await act(async () => {
      setInputValue(targetTitleInput, "Gilded Test");
    });
    const newForm = h.container.querySelector("form")!;
    await act(async () => {
      newForm.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(createdPayloads).toHaveLength(1);
    expect(createdPayloads[0].style_preset).toBe("art_nouveau_mucha");
    expect((createdPayloads[0].page_chrome as Record<string, unknown>).print_finish).toBe("ukiyoe_washi");

    // Re-open New Project tab, override Print Finish to 'auto', and verify updated payload
    await act(async () => {
      h.container.querySelector('[data-testid="tab-new-project"]')!.click();
    });
    const finishSelect = h.container.querySelector(
      '[data-testid="new-project-chrome-print-finish"]'
    )!;
    const titleInput2 = h.container.querySelector('input[placeholder*="Midnight"]') as MiniHTMLInputElement | null;
    const targetTitleInput2 =
      titleInput2 ??
      (h.container.querySelectorAll("input").find((el) => el.getAttribute("type") === "text") as MiniHTMLInputElement);
    await act(async () => {
      setSelectValue(finishSelect, "auto");
    });
    await act(async () => {
      setInputValue(targetTitleInput2, "Auto Finish Test");
    });
    const newForm2 = h.container.querySelector("form")!;
    await act(async () => {
      newForm2.dispatchEvent(new MiniEvent("submit", { bubbles: true, cancelable: true }));
    });
    expect(createdPayloads).toHaveLength(2);
    expect((createdPayloads[1].page_chrome as Record<string, unknown>).print_finish).toBe("auto");

    // Now mount ComicPlayerModal and toggle Spatial Stereo OFF + set Reverb to 0.42 + click Export WAV
    const proj: ProjectState = {
      schema_version: 1,
      slug: "wave8-ui",
      title: "Wave 8 UI",
      subtitle: "",
      issue_badge: "ISSUE #01",
      synopsis: "",
      autonomy_level: 2,
      default_image_engine_id: "blueprint-local",
      default_writer_engine_id: null,
      cast: {},
      pages: [
        {
          page_number: 1,
          template_id: "full_bleed_splash_1panel",
          scene_header: "S1",
          cover_meta: null,
          composite_path: null,
          slots: {},
          snapshots: [],
        },
      ],
      chat_history: [],
      pdf_path: null,
      continuity_sheet_path: null,
      created_at: "2026-12-29T00:00:00Z",
      updated_at: "2026-12-29T00:00:00Z",
    };

    await act(async () => {
      h.root.render(
        <ComicPlayerModal
          open
          onClose={() => {}}
          project={proj}
          cacheBust={1}
          pdfUrl="/test.pdf"
          initialBeats={[
            {
              beat_id: "b1",
              kind: "balloon",
              page_number: 1,
              template_id: "full_bleed_splash_1panel",
              is_cover: false,
              cover_role: null,
              slot_id: "s1",
              panel_id: "p1_s1",
              speaker: "Celeste",
              cast_id: "celeste",
              style: "speech",
              text: "The seventh gear is waking.",
              voice_instruct: "clear",
              cache_key: "k1",
              cached: false,
              audio_url: null,
              duration_sec: 1.5,
              panel_bbox: [0, 0, 1, 1],
              item_coords: [0.1, 0.1, 0.3, 0.3],
              pan: -0.45,
              page_image_url: null,
              panel_image_url: null,
            },
          ]}
        />
      );
    });

    // Spatial Stereo starts ON -> pan indicator is visible
    expect(h.container.querySelector('[data-testid="mixer-pan-indicator"]')).not.toBeNull();

    // Toggle Spatial Stereo OFF -> pan indicator hides
    const stereoToggle = h.container.querySelector(
      '[data-testid="mixer-spatial-stereo"]'
    ) as MiniHTMLInputElement;
    await act(async () => {
      setCheckboxChecked(stereoToggle, false);
    });
    expect(h.container.querySelector('[data-testid="mixer-pan-indicator"]')).toBeNull();

    // Adjust Reverb slider to 0.42
    const reverbSlider = h.container.querySelector(
      '[data-testid="mixer-reverb-amount"]'
    ) as MiniHTMLInputElement;
    await act(async () => {
      setInputValue(reverbSlider, "0.42");
    });

    // Click Export Audio Drama (.wav) and verify stereo=false and reverb_amount=0.42 reach backend API
    const exportBtn = h.container.querySelector('[data-testid="export-audio-drama-btn"]')!;
    await act(async () => {
      exportBtn.click();
    });
    expect(exportSpy).toHaveBeenCalledWith(
      "wave8-ui",
      expect.objectContaining({
        stereo: false,
        reverb_amount: 0.42,
      })
    );
    const link = h.container.querySelector('[data-testid="export-audio-drama-link"]');
    expect(link?.textContent).toContain("MONO");
  });

  it("Wave 9 stateful UI: ComicPlayerModal Motion Comic MP4 export toggles aspect, subtitles, cache-busts <video>, and keeps exported download filename", async () => {
    const videoExportSpy = vi.spyOn(api, "exportMotionComicVideo").mockResolvedValue({
      ok: true,
      slug: "wave9-video-ui",
      video_path: "exports/wave9-video-ui_motion_comic_portrait.mp4",
      video_url: "/api/projects/wave9-video-ui/files/exports/wave9-video-ui_motion_comic_portrait.mp4",
      poster_path: "exports/wave9-video-ui_motion_comic_portrait_poster.jpg",
      poster_url: "/api/projects/wave9-video-ui/files/exports/wave9-video-ui_motion_comic_portrait_poster.jpg",
      audio_path: "exports/wave9-video-ui_audio_drama.wav",
      audio_url: "/api/projects/wave9-video-ui/files/exports/wave9-video-ui_audio_drama.wav",
      duration_sec: 12.4,
      width: 720,
      height: 1280,
      fps: 24,
      frame_count: 298,
      size_bytes: 2621440,
      aspect_ratio: "portrait",
      burn_subtitles: true,
      beat_count: 4,
      spoken_count: 3,
      sfx_count: 1,
      stereo: true,
      reverb_amount: 0.18,
      warnings: [],
    });

    const h = await setupDom();
    harness = h;
    const proj: ProjectState = {
      schema_version: 1,
      slug: "wave9-video-ui",
      title: "Wave 9 Video UI",
      subtitle: "",
      issue_badge: "ISSUE #01",
      synopsis: "",
      autonomy_level: 2,
      default_image_engine_id: "blueprint-local",
      default_writer_engine_id: null,
      cast: {},
      pages: [
        {
          page_number: 1,
          template_id: "character_spotlight_3panel",
          scene_header: "S1",
          cover_meta: null,
          composite_path: null,
          slots: {},
          snapshots: [],
        },
      ],
      chat_history: [],
      pdf_path: null,
      continuity_sheet_path: null,
      created_at: "2026-12-29T00:00:00Z",
      updated_at: "2026-12-29T00:00:00Z",
    };

    await act(async () => {
      h.root.render(
        <ComicPlayerModal
          open
          onClose={() => {}}
          project={proj}
          cacheBust={1}
          pdfUrl="/test.pdf"
          initialBeats={[
            {
              beat_id: "b1",
              kind: "balloon",
              page_number: 1,
              template_id: "character_spotlight_3panel",
              is_cover: false,
              cover_role: null,
              slot_id: "s1",
              panel_id: "p1_s1",
              speaker: "Hannah",
              cast_id: "hannah",
              style: "whisper",
              text: "Follow the lantern light.",
              voice_instruct: "gentle",
              cache_key: "k1",
              cached: false,
              audio_url: null,
              duration_sec: 2.0,
              panel_bbox: [0, 0, 0.57, 1],
              item_coords: [0.1, 0.1, 0.4, 0.3],
              pan: -0.35,
              page_image_url: null,
              panel_image_url: null,
            },
          ]}
        />
      );
    });

    // Select 9:16 portrait aspect + enable Burn cinema subtitles
    const portraitBtn = h.container.querySelector('[data-testid="video-aspect-portrait"]')!;
    await act(async () => {
      portraitBtn.click();
    });
    const subCheckbox = h.container.querySelector(
      '[data-testid="video-burn-subtitles"]'
    ) as MiniHTMLInputElement;
    await act(async () => {
      setCheckboxChecked(subCheckbox, true);
    });

    // Export Motion Comic (.mp4)
    const vidBtn = h.container.querySelector('[data-testid="export-motion-comic-btn"]')!;
    await act(async () => {
      vidBtn.click();
    });

    expect(videoExportSpy).toHaveBeenCalledWith(
      "wave9-video-ui",
      expect.objectContaining({
        aspect_ratio: "portrait",
        burn_subtitles: true,
        stereo: true,
      })
    );

    const videoEl = h.container.querySelector('[data-testid="export-motion-comic-preview"]')!;
    expect(videoEl).not.toBeNull();
    expect(videoEl.getAttribute("src")).toContain("_motion_comic_portrait.mp4?t=");
    expect(videoEl.getAttribute("poster")).toContain("_motion_comic_portrait_poster.jpg?t=");
    expect(videoEl.getAttribute("width")).toBe("720");
    expect(videoEl.getAttribute("height")).toBe("1280");

    // Switching aspect toggle to 16:9 BEFORE downloading must NOT corrupt the already-exported download filename!
    const landscapeBtn = h.container.querySelector('[data-testid="video-aspect-landscape"]')!;
    await act(async () => {
      landscapeBtn.click();
    });
    const dlLink = h.container.querySelector('[data-testid="export-motion-comic-link"]')!;
    expect(dlLink.getAttribute("download")).toBe("wave9-video-ui_motion_comic_portrait.mp4");
    expect(dlLink.textContent).toContain("720x1280");
  });

  it("recovers cleanly from spreadOverridePage when advancing beats paused and respects RTL spread order", async () => {
    const h = await setupDom();
    harness = h;
    const makePg = (n: number, tpl: Page["template_id"]): Page => ({
      page_number: n,
      template_id: tpl,
      scene_header: `Page ${n}`,
      cover_meta: null,
      composite_path: `pages/page_${String(n).padStart(3, "0")}.png`,
      critic_report: null,
      snapshots: [],
      slots: {},
    });
    const rtlProj: ProjectState = {
      ...makeProject(),
      slug: "wave15-rtl-spread",
      reading_direction: "rtl",
      pages: [
        makePg(1, "front_cover_hero"),
        makePg(2, "establishing_5panel"),
        makePg(3, "turning_point_4panel"),
        makePg(4, "back_cover_dossier"),
      ],
    };
    vi.spyOn(api, "getPlaybackScript").mockResolvedValue({
      ok: true,
      slug: "wave15-rtl-spread",
      title: "RTL Spread Test",
      reading_direction: "rtl",
      voice_mode: "cast",
      tts_model: "kokoro",
      beat_count: 2,
      spoken_count: 2,
      cached_count: 0,
      estimated_duration_sec: 4,
      beats: [
        {
          beat_id: "b1",
          kind: "cover_title",
          page_number: 1,
          template_id: "front_cover_hero",
          is_cover: true,
          cover_role: "front",
          slot_id: "s1",
          panel_id: "p1_s1",
          speaker: "Narrator",
          cast_id: null,
          style: "speech",
          text: "Issue #01",
          voice_instruct: "",
          cache_key: "k1",
          cached: false,
          audio_url: null,
          duration_sec: 2.0,
          panel_bbox: [0, 0, 1, 1],
          item_coords: null,
          pan: 0,
          page_image_url: null,
          panel_image_url: null,
        },
        {
          beat_id: "b2",
          kind: "balloon",
          page_number: 2,
          template_id: "establishing_5panel",
          is_cover: false,
          cover_role: null,
          slot_id: "s1",
          panel_id: "p2_s1",
          speaker: "Lyra",
          cast_id: "lyra",
          style: "speech",
          text: "Eclipse frozen.",
          voice_instruct: "",
          cache_key: "k2",
          cached: false,
          audio_url: null,
          duration_sec: 2.0,
          panel_bbox: [0, 0, 0.5, 0.5],
          item_coords: null,
          pan: -0.2,
          page_image_url: null,
          panel_image_url: null,
        },
      ],
    });

    await act(async () => {
      h.root.render(
        <ComicPlayerModal
          open
          onClose={() => {}}
          project={rtlProj}
          cacheBust={1}
          initialPageNumber={1}
          initialViewMode="spread"
          pdfUrl="/test.pdf"
        />
      );
    });

    // Jump directly to Back Cover (Page 4, spread pill 2) which has NO beats -> sets spreadOverridePage=4
    const bcPill = h.container.querySelector('[data-testid="spread-pill-2"]')!;
    expect(bcPill).not.toBeNull();
    await act(async () => {
      bcPill.click();
    });
    expect(h.container.querySelector('[data-testid="spread-page-4"]')).not.toBeNull();

    // Clicking Next Beat while paused must clear spreadOverridePage and advance view to Spread 2–3!
    const nextBeatBtn = h.container.querySelector('[data-testid="player-next-beat"]')!;
    await act(async () => {
      nextBeatBtn.click();
    });
    expect(h.container.querySelector('[data-testid="spread-page-4"]')).toBeNull();
    expect(h.container.querySelector('[data-testid="spread-page-2"]')).not.toBeNull();
    expect(h.container.querySelector('[data-testid="spread-page-3"]')).not.toBeNull();
    expect(h.container.querySelector('[data-testid="player-topbar-page-badge"]')?.textContent).toBe("2–3");
  });

  it("polls async Export-All jobs and blocks stale-slug overwrite when switching projects mid-polish", async () => {
    const h = await setupDom();
    harness = h;
    const projA: ProjectState = { ...makeProject(), slug: "wave15-proj-a" };
    const projB: ProjectState = { ...makeProject(), slug: "wave15-proj-b" };
    const onProjectUpdated = vi.fn();

    vi.spyOn(api, "fetchProjectDiagnostics").mockImplementation(async (slug) => ({
      ok: true,
      slug,
      title: slug,
      subtitle: "",
      render_mode: "color",
      reading_direction: "ltr",
      style_preset: "retro_ova_anime",
      autonomy_level: 2,
      telemetry_enabled: true,
      readiness_score: 100,
      status: "ready",
      cast_sheets: "1/1",
      location_sheets: "1/1",
      slots_rendered: "1/1",
      slots_qa_passed: "1/1",
      ocr_warning_count: 0,
      cast: { total: 1, with_sheets: 1, missing_sheet_ids: [], items: [] },
      locations: { total: 1, with_sheets: 1, missing_sheet_ids: [], items: [] },
      pages: [],
      continuity: {
        current_time_of_day: "",
        weather: "",
        active_location_id: null,
        character_states: {},
        plot_facts: [],
        plot_facts_count: 0,
        last_updated_page: 1,
        chapter_outline_count: 0,
      },
      audio: { spoken_count: 0, cached_count: 0, sfx_cue_count: 0, estimated_duration_sec: 0, ready_pct: 100 },
      active_jobs: [],
      exports: {
        pdf_path: null,
        cbz_path: null,
        webtoon_zip_path: null,
        continuity_sheet_path: null,
        audio_drama_path: null,
        video_exports: [],
        video_exports_count: 0,
      },
      issues_total: 0,
      issues: [],
    }));
    vi.spyOn(api, "fetchRecentTelemetry").mockResolvedValue({
      ok: true,
      count: 0,
      events: [],
    });

    const exportSpy = vi.spyOn(api, "exportAllIssueFormats").mockResolvedValue({
      ok: true,
      status: "running",
      job_id: "exall_test99",
      slug: "wave15-proj-a",
      poll_url: "/api/jobs/exall_test99",
    } as unknown as Awaited<ReturnType<typeof api.exportAllIssueFormats>>);
    const jobSpy = vi.spyOn(api, "fetchJobStatus").mockResolvedValue({
      ok: true,
      job_id: "exall_test99",
      kind: "export_all",
      status: "completed",
      slug: "wave15-proj-a",
      progress_pct: 100,
      stage: "completed",
      detail: "Exported 4 format(s)",
      result: {
        ok: true,
        slug: "wave15-proj-a",
        page_count: 1,
        formats_exported: ["pdf", "cbz", "webtoon", "continuity"],
        warnings: [],
        project: projA,
      },
    });

    let resolveStalePolish: ((v: Awaited<ReturnType<typeof api.autoPolishIssue>>) => void) | null = null;
    vi.spyOn(api, "autoPolishIssue").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveStalePolish = resolve;
        })
    );

    await act(async () => {
      h.root.render(
        <TelemetryDrawer
          open
          onClose={() => {}}
          activeProject={projA}
          initialTab="diagnostics"
          onProjectUpdated={onProjectUpdated}
        />
      );
    });

    // Click Export All Formats -> triggers async_mode: true & polls job to completion
    const expBtn = h.container.querySelector('[data-testid="cockpit-export-all-btn"]')!;
    await act(async () => {
      expBtn.click();
    });
    expect(exportSpy).toHaveBeenCalledWith(
      "wave15-proj-a",
      expect.objectContaining({ include_covers: true, async_mode: true })
    );
    expect(jobSpy).toHaveBeenCalledWith("exall_test99");
    expect(onProjectUpdated).toHaveBeenCalledTimes(1);
    expect(h.container.querySelector('[data-testid="cockpit-issue-action-status"]')?.textContent).toContain(
      "PDF, CBZ, WEBTOON, CONTINUITY"
    );

    // Now start Polish Issue on projA, then switch activeProject to projB before it resolves!
    onProjectUpdated.mockClear();
    const polishBtn = h.container.querySelector('[data-testid="cockpit-polish-issue-btn"]')!;
    await act(async () => {
      polishBtn.click();
    });
    await act(async () => {
      h.root.render(
        <TelemetryDrawer
          open
          onClose={() => {}}
          activeProject={projB}
          initialTab="diagnostics"
          onProjectUpdated={onProjectUpdated}
        />
      );
    });
    await act(async () => {
      resolveStalePolish?.({
        ok: true,
        slug: "wave15-proj-a",
        pages_polished: 1,
        page_numbers: [1],
        total_fixes: 0,
        total_ocr_fixes: 0,
        all_passed: true,
        min_score: 100,
        avg_score: 100,
        pages: [],
        project: projA,
      });
    });
    // Must NOT overwrite projB with stale projA!
    expect(onProjectUpdated).not.toHaveBeenCalled();
  });

  it("wires interactive Writers' Room, Mix Telemetry, Breakouts, Cross-Gutter & Voice Fingerprints statefully", async () => {
    const h = await setupDom();
    harness = h;

    const s1 = makeSlot({
      slot_id: "s1",
      balloons: [
        {
          id: "b1",
          speaker: "Hero",
          text: "Hold steady.",
          style: "speech",
          position: "auto",
          coords: null,
          lock_coords: false,
          tail_target: null,
          cross_gutter: false,
        },
      ],
      captions: [
        {
          id: "c1",
          text: "02:14 AM.",
          position: "auto",
          coords: null,
          lock_coords: false,
          cross_gutter: false,
        },
      ],
      sfx: [
        {
          id: "x1",
          text: "KRAK!",
          position: "auto",
          coords: null,
          color: "#E5484D",
          outline_color: "#10131A",
          cross_gutter: false,
        },
      ],
    });
    const baseProj = makeProject();
    const proj: ProjectState = {
      ...baseProj,
      slug: "m3-interactive",
      cast: {
        hero: {
          id: "hero",
          name: "Hero",
          canonical_hair_lock: "short dark hair",
          negative_hair_bans: [],
          default_wardrobe: "slate coat",
          accessories: "",
          lora_name: null,
          lora_strength: 0.75,
          sheet_paths: [],
          variant_sheets: {},
        },
      },
      pages: [
        {
          ...baseProj.pages[0],
          page_number: 1,
          template_id: "establishing_5panel",
          slots: { s1 },
        },
      ],
    };

    // 1. TelemetryDrawer: Slop Audit + Rewrite Dialogue
    vi.spyOn(api, "fetchRecentTelemetry").mockResolvedValue({ ok: true, events: [], count: 0 });
    vi.spyOn(api, "fetchProjectDiagnostics").mockResolvedValue({
      ok: true,
      slug: proj.slug,
      title: proj.title,
      subtitle: "",
      render_mode: "color",
      reading_direction: "ltr",
      style_preset: null,
      autonomy_level: 2,
      telemetry_enabled: true,
      readiness_score: 92,
      status: "ready",
      cast_sheets: "0/1",
      location_sheets: "0/0",
      slots_rendered: "1/1",
      slots_qa_passed: "1/1",
      ocr_warning_count: 0,
      cast: { total: 1, with_sheets: 0, missing_sheet_ids: ["hero"], items: [] },
      locations: { total: 0, with_sheets: 0, missing_sheet_ids: [], items: [] },
      pages: [],
      continuity: {
        current_time_of_day: "",
        weather: "",
        active_location_id: null,
        character_states: {},
        plot_facts: [],
        plot_facts_count: 0,
        last_updated_page: 1,
        chapter_outline_count: 0,
      },
      audio: null,
      active_jobs: [],
      exports: {
        pdf_path: null,
        cbz_path: null,
        webtoon_zip_path: null,
        continuity_sheet_path: null,
        video_exports: [],
        video_exports_count: 0,
      },
      issues_total: 0,
      issues: [],
    });
    const auditSpy = vi.spyOn(api, "fetchSlopAudit").mockResolvedValue({
      ok: true,
      slug: proj.slug,
      audit: {
        passed: false,
        slop_issue_count: 2,
        balloon_count: 10,
        caption_count: 2,
        interior_slot_count: 12,
        silent_slot_count: 4,
        silent_panel_pct: 33.3,
        median_words_per_balloon: 6.5,
        mean_words_per_balloon: 7.1,
        issues: [],
      },
    });
    const rewriteSpy = vi.spyOn(api, "rewriteDialogueWritersRoom").mockResolvedValue({
      ok: true,
      slug: proj.slug,
      dry_run: false,
      deterministic_only: false,
      engine_id: "openrouter-cloud",
      model: "google/gemini-2.5-flash",
      editor_passes_run: 1,
      updated_slots: 12,
      merged_ellipsis_splits: 1,
      converted_narrator_leaks: 0,
      before: {
        passed: false,
        slop_issue_count: 2,
        balloon_count: 10,
        caption_count: 2,
        interior_slot_count: 12,
        silent_slot_count: 4,
        silent_panel_pct: 33.3,
        median_words_per_balloon: 6.5,
        mean_words_per_balloon: 7.1,
        issues: [],
      },
      after: {
        passed: true,
        slop_issue_count: 0,
        balloon_count: 8,
        caption_count: 1,
        interior_slot_count: 12,
        silent_slot_count: 5,
        silent_panel_pct: 41.7,
        median_words_per_balloon: 5.5,
        mean_words_per_balloon: 5.6,
        issues: [],
      },
      project: proj,
    });
    const onProjUpd = vi.fn();

    await act(async () => {
      h.root.render(
        <TelemetryDrawer
          open
          onClose={() => {}}
          activeProject={proj}
          initialTab="diagnostics"
          onProjectUpdated={onProjUpd}
        />
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="cockpit-slop-audit-btn"]')?.click();
    });
    expect(auditSpy).toHaveBeenCalledWith(proj.slug);
    expect(
      h.container.querySelector('[data-testid="cockpit-slop-audit-summary"]')?.textContent
    ).toContain("33.3%");
    await act(async () => {
      h.container.querySelector('[data-testid="cockpit-writers-room-rewrite-btn"]')?.click();
    });
    expect(rewriteSpy).toHaveBeenCalledWith(
      proj.slug,
      expect.objectContaining({ deterministic_only: false, max_editor_passes: 2 })
    );
    expect(
      h.container.querySelector('[data-testid="cockpit-slop-audit-summary"]')?.textContent
    ).toContain("41.7%");

    // 2. ComicPlayerModal: Mix Telemetry after Audio Drama WAV export
    vi.spyOn(api, "getPlaybackScript").mockResolvedValue({
      ok: true,
      slug: proj.slug,
      title: proj.title,
      voice_mode: "cast",
      reading_direction: "ltr",
      tts_model: "gemini-2.5-flash-preview-tts",
      beat_count: 0,
      spoken_count: 0,
      cached_count: 0,
      estimated_duration_sec: 0,
      beats: [],
    });
    vi.spyOn(api, "exportAudioDrama").mockResolvedValue({
      ok: true,
      slug: proj.slug,
      audio_path: "exports/m3_audio_drama.wav",
      audio_url: "/api/projects/m3-interactive/files/exports/m3_audio_drama.wav",
      sample_rate: 24000,
      duration_sec: 12.4,
      beat_count: 4,
      spoken_count: 3,
      sfx_count: 1,
      channels: 2,
      mix_analysis: {
        integrated_lufs: -14.2,
        overall_rms_dbfs: -16.1,
        true_peak_dbfs: -0.9,
        clipping_samples: 0,
        dialogue_rms_dbfs: -15.0,
        music_under_speech_dbfs: -28.0,
        music_in_gaps_dbfs: -20.5,
        music_to_dialogue_db: -13.0,
        dynamic_range_db: 7.4,
        music_auto_trim_db: 0.0,
        quality_grade: "pass",
        diagnostics: [],
        ebur128_integrated_lufs: -14.1,
        ebur128_true_peak_dbtp: -0.8,
      },
    });
    await act(async () => {
      h.root.render(
        <ComicPlayerModal
          open
          onClose={() => {}}
          project={proj}
          cacheBust={1}
          pdfUrl="/exports/out.pdf"
        />
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="export-audio-drama-btn"]')?.click();
    });
    const mixTele = h.container.querySelector('[data-testid="audio-mix-telemetry"]')?.textContent ?? "";
    expect(mixTele).toContain("-14.1");
    expect(mixTele).toContain("-0.8");
    expect(mixTele).toContain("-13.0 dB");
    expect(mixTele).toContain("PASS");

    // 3. SlotSheet: Cross Gutter + Breakout edges save
    const onSaveSlot = vi.fn().mockResolvedValue(undefined);
    await act(async () => {
      h.root.render(
        <SlotSheet
          slug={proj.slug}
          pageNumber={1}
          slot={s1}
          slotRole="Anchor"
          engines={[]}
          defaultImageEngineId="blueprint-local"
          progress={undefined}
          cacheBust={1}
          isDesktop={true}
          project={proj}
          onClose={() => {}}
          onSaveSlot={onSaveSlot}
          onToggleLock={vi.fn()}
          onRenderSlot={vi.fn()}
          onRecenterCrop={vi.fn()}
        />
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="slot-breakout-edge-top"]')?.click();
      setCheckboxChecked(
        h.container.querySelector('[data-testid="balloon-cross-gutter-0"]')!,
        true
      );
      setCheckboxChecked(
        h.container.querySelector('[data-testid="caption-cross-gutter-0"]')!,
        true
      );
      setCheckboxChecked(
        h.container.querySelector('[data-testid="sfx-cross-gutter-0"]')!,
        true
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="slot-save-btn"]')?.click();
    });
    expect(onSaveSlot).toHaveBeenCalledWith(
      1,
      "s1",
      expect.objectContaining({
        breakout_edges: ["top"],
        breakout_strength: 0.72,
        balloons: [expect.objectContaining({ cross_gutter: true })],
        captions: [expect.objectContaining({ cross_gutter: true })],
        sfx: [expect.objectContaining({ cross_gutter: true })],
      })
    );

    // 4. PageStrip: Dynamic Gutter Crossing toggle
    const onToggleDynamic = vi.fn().mockResolvedValue(undefined);
    const tplMap = {
      establishing_5panel: {
        description: "5 panels",
        is_cover: false,
        cover_role: null,
        slot_count: 1,
        inset_slots: [],
        slots: [],
      },
    } as unknown as Record<KomaTemplateId, KomaTemplateMeta>;
    const onChangeMusicTheme = vi.fn().mockResolvedValue(undefined);
    await act(async () => {
      h.root.render(
        <PageStrip
          slug={proj.slug}
          pages={proj.pages}
          activePageNumber={1}
          templates={tplMap}
          cacheBust={1}
          onSelectPage={vi.fn()}
          onAddPage={vi.fn()}
          onClonePage={vi.fn()}
          onDeletePage={vi.fn()}
          onMovePage={vi.fn()}
          onSwitchTemplate={vi.fn()}
          onToggleDynamicGutter={onToggleDynamic}
          onChangeMusicTheme={onChangeMusicTheme}
        />
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="page-options-btn"]')?.click();
    });
    await act(async () => {
      setCheckboxChecked(
        h.container.querySelector('[data-testid="page-dynamic-gutter-toggle"]')!,
        true
      );
    });
    expect(onToggleDynamic).toHaveBeenCalledWith(1, true);
    const themeSel = h.container.querySelector('[data-testid="page-music-theme-select"]')!;
    expect(themeSel).toBeTruthy();
    await act(async () => {
      setInputValue(themeSel, "tense_thriller");
    });
    expect(onChangeMusicTheme).toHaveBeenCalledWith(1, "tense_thriller");
    await act(async () => {
      setInputValue(themeSel, "");
    });
    expect(onChangeMusicTheme).toHaveBeenCalledWith(1, null);

    // 5. CastBibleModal: Voice Fingerprints update & save
    const onSaveCast = vi.fn().mockResolvedValue(undefined);
    await act(async () => {
      h.root.render(
        <CastBibleModal
          open
          onClose={() => {}}
          project={proj}
          cacheBust={1}
          onSaveCast={onSaveCast}
          onGenerateCastSheet={vi.fn()}
          onRemoveCastSheet={vi.fn()}
        />
      );
    });
    await act(async () => {
      setInputValue(h.container.querySelector('[data-testid="cast-cadence-hero"]')!, "terse clipped");
      setInputValue(
        h.container.querySelector('[data-testid="cast-subtext-avoidance-hero"]')!,
        "deflects fear onto clockwork"
      );
      setInputValue(
        h.container.querySelector('[data-testid="cast-verbal-habits-hero"]')!,
        "Look., Two minutes."
      );
      setInputValue(
        h.container.querySelector('[data-testid="cast-never-says-hero"]')!,
        "You dare"
      );
    });
    await act(async () => {
      h.container.querySelector('[data-testid="cast-modal-save-btn"]')?.click();
    });
    expect(onSaveCast).toHaveBeenCalledWith(
      expect.objectContaining({
        hero: expect.objectContaining({
          cadence: "terse clipped",
          subtext_avoidance: "deflects fear onto clockwork",
          verbal_habits: ["Look.", "Two minutes."],
          never_says: ["You dare"],
        }),
      })
    );
  });
});

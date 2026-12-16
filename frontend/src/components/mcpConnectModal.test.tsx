import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "../api/client";
import type { EngineEntry, McpDiscoveryResponse } from "../types/api";
import { EnginesDrawer } from "./EnginesDrawer";
import {
  buildMcpConnectionSnippets,
  copyTextWithFallback,
  McpConnectModal,
  normalizeMcpBaseUrl,
  resolveDefaultMcpBaseUrl,
} from "./McpConnectModal";
import { TopBar } from "./TopBar";

const SAMPLE_DISCOVERY: McpDiscoveryResponse = {
  ok: true,
  protocol: "mcp",
  transport: "streamable-http",
  endpoint: "/mcp",
  llms_txt: "/llms.txt",
  version: "0.1.0",
  tools_count: 50,
  tools: [
    "list_engines",
    "probe_engine",
    "create_project",
    "render_slot",
    "inspect_image",
    "export_issue",
  ],
};

function makeEngine(): EngineEntry {
  return {
    id: "blueprint-local",
    name: "Blueprint Layout Engine",
    role: "image",
    adapter: "blueprint",
    enabled: true,
    endpoint: null,
    secret_env: null,
    api_key_env: null,
    default_model: "blueprint-grid-v1",
    npu_cap_pct: 88,
    device_limits: null,
    guard_policy: null,
    extra: {},
    last_probe: {
      engine_id: "blueprint-local",
      adapter: "blueprint",
      url: null,
      protocol: "internal",
      status: "online",
      online: true,
      active_model: "blueprint-grid-v1",
      models: ["blueprint-grid-v1"],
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
      probed_at: "2026-12-16T00:00:00Z",
    },
    approval: null,
    active_render: null,
    secret_configured: null,
    requires_human_approval: false,
  };
}

class MiniEvent {
  type: string;
  bubbles: boolean;
  cancelable: boolean;
  defaultPrevented = false;
  target: unknown = null;
  currentTarget: unknown = null;

  constructor(type: string, init: Record<string, unknown> = {}) {
    this.type = type;
    this.bubbles = Boolean(init.bubbles);
    this.cancelable = Boolean(init.cancelable);
  }

  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }

  stopPropagation() {}
}

class MiniNode {
  nodeType: number;
  nodeName: string;
  parentNode: MiniNode | null = null;
  childNodes: MiniNode[] = [];
  ownerDocument: MiniDocument;
  listeners = new Map<string, Set<(ev: MiniEvent) => void>>();

  constructor(nodeType: number, nodeName: string, ownerDocument: MiniDocument) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
    this.ownerDocument = ownerDocument;
  }

  get firstChild(): MiniNode | null {
    return this.childNodes[0] ?? null;
  }

  get nextSibling(): MiniNode | null {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    return idx >= 0 ? (this.parentNode.childNodes[idx + 1] ?? null) : null;
  }

  contains(other: MiniNode | null): boolean {
    let cur: MiniNode | null = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  addEventListener(type: string, cb: (ev: MiniEvent) => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type)!.add(cb);
  }

  removeEventListener(type: string, cb: (ev: MiniEvent) => void) {
    this.listeners.get(type)?.delete(cb);
  }

  dispatchEvent(ev: MiniEvent): boolean {
    if (!ev.target) ev.target = this;
    let cur: MiniNode | null = this;
    while (cur) {
      ev.currentTarget = cur;
      for (const cb of [...(cur.listeners.get(ev.type) ?? [])]) {
        cb.call(cur, ev);
      }
      if (!ev.bubbles) break;
      cur = cur.parentNode;
    }
    return !ev.defaultPrevented;
  }

  appendChild<T extends MiniNode>(child: T): T {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }

  append(...nodes: Array<MiniNode | string>) {
    for (const n of nodes) {
      if (typeof n === "string") {
        this.appendChild(this.ownerDocument.createTextNode(n));
      } else {
        this.appendChild(n);
      }
    }
  }

  insertBefore<T extends MiniNode>(newChild: T, refChild: MiniNode | null): T {
    if (!refChild) return this.appendChild(newChild);
    const idx = this.childNodes.indexOf(refChild);
    if (idx === -1) return this.appendChild(newChild);
    if (newChild.parentNode) newChild.parentNode.removeChild(newChild);
    newChild.parentNode = this;
    this.childNodes.splice(idx, 0, newChild);
    return newChild;
  }

  removeChild<T extends MiniNode>(child: T): T {
    const idx = this.childNodes.indexOf(child);
    if (idx !== -1) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  remove() {
    this.parentNode?.removeChild(this);
  }

  get textContent(): string {
    return this.childNodes.map((c) => c.textContent).join("");
  }

  set textContent(val: string) {
    this.childNodes = [];
    if (val) this.appendChild(this.ownerDocument.createTextNode(val));
  }
}

class MiniText extends MiniNode {
  data: string;

  constructor(data: string, ownerDocument: MiniDocument) {
    super(3, "#text", ownerDocument);
    this.data = data;
  }

  override get textContent(): string {
    return this.data;
  }

  override set textContent(val: string) {
    this.data = String(val ?? "");
  }
}

class MiniElement extends MiniNode {
  tagName: string;
  attributes: Record<string, string> = {};
  style: Record<string, string> = {};
  disabled = false;
  type = "";
  open = false;
  returnValue = "";

  constructor(tagName: string, ownerDocument: MiniDocument) {
    super(1, tagName.toUpperCase(), ownerDocument);
    this.tagName = tagName.toUpperCase();
  }

  setAttribute(name: string, value: string) {
    const str = String(value);
    this.attributes[name] = str;
    if (name === "open") this.open = true;
    if (name === "type") this.type = str;
  }

  getAttribute(name: string): string | null {
    return name in this.attributes ? this.attributes[name] : null;
  }

  removeAttribute(name: string) {
    delete this.attributes[name];
    if (name === "open") this.open = false;
  }

  hasAttribute(name: string): boolean {
    return name in this.attributes;
  }

  showModal() {
    this.open = true;
    this.setAttribute("open", "");
  }

  close() {
    this.open = false;
    this.removeAttribute("open");
    this.dispatchEvent(new MiniEvent("close"));
  }

  focus() {
    this.ownerDocument.activeElement = this;
  }

  attachEvent() {}

  detachEvent() {}

  select() {}

  getBoundingClientRect() {
    return { left: 100, right: 700, top: 100, bottom: 700, width: 600, height: 600 };
  }

  click() {
    this.dispatchEvent(new MiniEvent("click", { bubbles: true, cancelable: true }));
  }

  querySelectorAll(selector: string): MiniElement[] {
    const out: MiniElement[] = [];
    const attrMatch = selector.match(/^\[([^=\]]+)="([^"]+)"\]$/);
    const walk = (node: MiniNode) => {
      if (node instanceof MiniElement) {
        if (attrMatch) {
          if (node.getAttribute(attrMatch[1]) === attrMatch[2]) out.push(node);
        } else if (node.tagName === selector.toUpperCase()) {
          out.push(node);
        }
      }
      for (const c of node.childNodes) walk(c);
    };
    walk(this);
    return out;
  }

  querySelector(selector: string): MiniElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

class MiniHTMLInputElement extends MiniElement {
  private _value = "";
  private _checked = false;

  get value(): string {
    return this._value;
  }
  set value(v: string) {
    this._value = String(v ?? "");
  }

  get checked(): boolean {
    return this._checked;
  }
  set checked(v: boolean) {
    this._checked = Boolean(v);
  }

  override setAttribute(name: string, value: string) {
    super.setAttribute(name, value);
    if (name === "value") this._value = String(value);
    if (name === "checked") this._checked = true;
  }
}

class MiniDocument extends MiniNode {
  body: MiniElement;
  defaultView: unknown = null;
  activeElement: MiniElement | null = null;
  oninput: unknown = null;
  onchange: unknown = null;
  execCommand: (cmd: string) => boolean = () => true;

  constructor() {
    super(9, "#document", null as unknown as MiniDocument);
    this.ownerDocument = this;
    this.body = new MiniElement("body", this);
  }

  createElement(tag: string): MiniElement {
    return tag.toLowerCase() === "input"
      ? new MiniHTMLInputElement(tag, this)
      : new MiniElement(tag, this);
  }

  createElementNS(_ns: string, tag: string): MiniElement {
    return new MiniElement(tag, this);
  }

  createTextNode(text: string): MiniText {
    return new MiniText(text, this);
  }
}

function setupMiniDom(origin = "http://studio.local:8090") {
  const doc = new MiniDocument();
  const winListeners = new Map<string, Set<(ev: MiniEvent) => void>>();
  const MiniIFrame = class HTMLIFrameElement extends MiniElement {};
  const win = {
    document: doc,
    location: { origin },
    HTMLIFrameElement: MiniIFrame,
    setTimeout,
    clearTimeout,
    addEventListener: (t: string, cb: (ev: MiniEvent) => void) => {
      if (!winListeners.has(t)) winListeners.set(t, new Set());
      winListeners.get(t)!.add(cb);
    },
    removeEventListener: (t: string, cb: (ev: MiniEvent) => void) => {
      winListeners.get(t)?.delete(cb);
    },
  };
  doc.defaultView = win;
  const writeText = vi.fn(async (_text: string) => undefined);
  vi.stubGlobal("document", doc);
  vi.stubGlobal("window", win);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  vi.stubGlobal("Node", MiniNode);
  vi.stubGlobal("Element", MiniElement);
  vi.stubGlobal("HTMLElement", MiniElement);
  vi.stubGlobal("HTMLInputElement", MiniHTMLInputElement);
  vi.stubGlobal("HTMLSelectElement", MiniElement);
  vi.stubGlobal("HTMLTextAreaElement", MiniElement);
  vi.stubGlobal("HTMLIFrameElement", MiniIFrame);
  vi.stubGlobal("SVGElement", MiniElement);
  vi.stubGlobal("HTMLDialogElement", MiniElement);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);

  const container = doc.createElement("div");
  doc.body.appendChild(container);
  let root: Root | null = createRoot(container as unknown as HTMLElement);

  const cleanup = () => {
    if (root) {
      act(() => {
        root!.unmount();
      });
      root = null;
    }
    vi.unstubAllGlobals();
  };

  return { doc, container, root, writeText, cleanup };
}

async function flushEffects() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

describe("McpConnectModal & MCP entry points", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("builds dynamic origin-aware snippets and optional Bearer auth configs", () => {
    expect(resolveDefaultMcpBaseUrl("http://studio.local:8090/")).toBe("http://studio.local:8090");
    expect(resolveDefaultMcpBaseUrl("file:///index.html")).toBe("http://127.0.0.1:8090");
    expect(normalizeMcpBaseUrl("  https://comic.example.com/// ")).toBe("https://comic.example.com");

    const standard = buildMcpConnectionSnippets("http://studio.local:8090/", false);
    expect(standard.mcpUrl).toBe("http://studio.local:8090/mcp");
    expect(standard.llmsUrl).toBe("http://studio.local:8090/llms.txt");
    expect(standard.openApiUrl).toBe("http://studio.local:8090/openapi.json");
    expect(standard.claudeCli).toBe(
      "claude mcp add --transport http panelpress http://studio.local:8090/mcp"
    );
    expect(JSON.parse(standard.httpJson)).toEqual({
      mcpServers: {
        panelpress: {
          url: "http://studio.local:8090/mcp",
        },
      },
    });
    expect(JSON.parse(standard.stdioJson)).toEqual({
      mcpServers: {
        panelpress: {
          command: "uv",
          args: [
            "--directory",
            "/path/to/panelpress",
            "run",
            "panelpress",
            "mcp",
            "--url",
            "http://studio.local:8090",
          ],
        },
      },
    });

    const authed = buildMcpConnectionSnippets("https://studio.example.com", true);
    expect(authed.claudeCli).toContain('--header "Authorization: Bearer YOUR_PANELPRESS_API_TOKEN"');
    expect(JSON.parse(authed.httpJson).mcpServers.panelpress.headers).toEqual({
      Authorization: "Bearer YOUR_PANELPRESS_API_TOKEN",
    });
    expect(JSON.parse(authed.stdioJson).mcpServers.panelpress.env).toEqual({
      PANELPRESS_API_TOKEN: "YOUR_PANELPRESS_API_TOKEN",
    });
  });

  it("renders accessible native <dialog> markup, live discovery, and TopBar/EnginesDrawer triggers", () => {
    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={null}
        studioView="canvas"
        onChangeView={() => undefined}
        dotStatus="online"
        onOpenProjects={() => undefined}
        onOpenEngines={() => undefined}
        onOpenMcp={() => undefined}
      />
    );
    expect(topBarHtml).toContain('data-testid="topbar-mcp-btn"');
    expect(topBarHtml).toContain("Connect AI Agent via MCP");

    const enginesHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => undefined}
        engines={[makeEngine()]}
        onProbeEngine={async () => undefined}
        onToggleEnabled={async () => undefined}
        onDeleteEngine={async () => undefined}
        onCreateEngine={async () => undefined}
        onApproveEngine={async () => undefined}
        onRevokeApproval={async () => undefined}
        onOpenMcpConnect={() => undefined}
      />
    );
    expect(enginesHtml).toContain('data-testid="engines-mcp-connect-btn"');

    const modalHtml = renderToStaticMarkup(
      <McpConnectModal open={true} onClose={() => undefined} initialDiscovery={SAMPLE_DISCOVERY} />
    );
    expect(modalHtml).toContain('data-testid="mcp-connect-modal"');
    expect(modalHtml).toContain('aria-labelledby="mcp-connect-title"');
    expect(modalHtml).toContain('closedby="any"');
    expect(modalHtml).not.toContain('role="dialog"');
    expect(modalHtml).not.toContain('aria-modal=');
    expect(modalHtml).toContain("Ready · 50 tools · Streamable HTTP · v0.1.0");
    expect(modalHtml).toContain("View all 6 live MCP tools");
    expect(modalHtml).toContain('data-testid="mcp-llms-link"');
    expect(modalHtml).toContain('data-testid="mcp-openapi-link"');
  });

  it("supports live discovery fetch, URL/auth updates, clipboard + execCommand fallback, and close", async () => {
    const env = setupMiniDom("http://studio.local:8090");
    try {
      const spyFetch = vi.spyOn(api, "fetchMcpDiscovery").mockResolvedValue(SAMPLE_DISCOVERY);
      const onClose = vi.fn();
      const onOpenMcp = vi.fn();

      await act(async () => {
        env.root.render(
          <div>
            <TopBar
              project={null}
              studioView="canvas"
              onChangeView={() => undefined}
              dotStatus="online"
              onOpenProjects={() => undefined}
              onOpenEngines={() => undefined}
              onOpenMcp={onOpenMcp}
            />
            <McpConnectModal open={true} onClose={onClose} />
          </div>
        );
      });
      await flushEffects();

      expect(spyFetch).toHaveBeenCalledTimes(1);
      const topbarBtn = env.container.querySelector('[data-testid="topbar-mcp-btn"]');
      expect(topbarBtn).not.toBeNull();
      act(() => {
        topbarBtn!.click();
      });
      expect(onOpenMcp).toHaveBeenCalledTimes(1);

      const banner = env.container.querySelector('[data-testid="mcp-discovery-banner"]');
      expect(banner?.textContent).toContain("Ready · 50 tools · Streamable HTTP · v0.1.0");

      // Edit Studio Base URL and verify snippets update dynamically.
      const urlInput = env.container.querySelector(
        '[data-testid="mcp-base-url-input"]'
      ) as MiniHTMLInputElement | null;
      expect(urlInput).not.toBeNull();
      act(() => {
        urlInput!.dispatchEvent(new MiniEvent("focusin", { bubbles: true }));
        const desc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "value");
        desc?.set?.call(urlInput, "https://panelpress.example.org/");
        urlInput!.dispatchEvent(new MiniEvent("input", { bubbles: true }));
        urlInput!.dispatchEvent(new MiniEvent("keyup", { bubbles: true }));
        urlInput!.dispatchEvent(new MiniEvent("change", { bubbles: true }));
        urlInput!.dispatchEvent(new MiniEvent("focusout", { bubbles: true }));
      });
      // Toggle Bearer auth on.
      const authToggle = env.container.querySelector(
        '[data-testid="mcp-auth-toggle"]'
      ) as MiniHTMLInputElement | null;
      expect(authToggle).not.toBeNull();
      act(() => {
        const desc = Object.getOwnPropertyDescriptor(MiniHTMLInputElement.prototype, "checked");
        desc?.set?.call(authToggle, true);
        authToggle!.dispatchEvent(new MiniEvent("click", { bubbles: true }));
        authToggle!.dispatchEvent(new MiniEvent("change", { bubbles: true }));
      });

      const cliCode = env.container.querySelector('[data-testid="mcp-snippet-claude-cli"]');
      expect(cliCode?.textContent).toContain("https://panelpress.example.org/mcp");
      expect(cliCode?.textContent).toContain('--header "Authorization: Bearer YOUR_PANELPRESS_API_TOKEN"');

      // Copy button copies text and announces via sibling role="status" without disabling button.
      const copyBtn = env.container.querySelector('[data-testid="mcp-copy-claude-cli"]');
      expect(copyBtn).not.toBeNull();
      await act(async () => {
        copyBtn!.click();
        await Promise.resolve();
      });
      expect(env.writeText).toHaveBeenCalledWith(cliCode!.textContent);
      expect(copyBtn!.disabled).toBe(false);
      const statusEl = env.container.querySelector('[data-testid="mcp-copy-status-claude-cli"]');
      expect(statusEl?.textContent).toBe("Copied");

      // Fallback when navigator.clipboard rejects (e.g. non-HTTPS origin).
      env.writeText.mockRejectedValueOnce(new Error("Clipboard denied"));
      const execSpy = vi.fn(() => true);
      env.doc.execCommand = execSpy;
      const fallbackOk = await copyTextWithFallback("http://studio.local:8090/mcp");
      expect(fallbackOk).toBe(true);
      expect(execSpy).toHaveBeenCalledWith("copy");

      // Close button & native dialog close event trigger onClose cleanly.
      const closeBtn = env.container.querySelector('[data-testid="mcp-connect-close-btn"]');
      expect(closeBtn).not.toBeNull();
      act(() => {
        closeBtn!.click();
      });
      expect(onClose).toHaveBeenCalledTimes(1);

      const dlg = env.container.querySelector('[data-testid="mcp-connect-modal"]');
      act(() => {
        dlg!.close();
      });
      expect(onClose).toHaveBeenCalledTimes(2);
    } finally {
      env.cleanup();
    }
  });
});

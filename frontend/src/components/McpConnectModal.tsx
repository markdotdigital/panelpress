import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Check, Copy, ExternalLink, Plug, RotateCcw, ShieldCheck, X } from "lucide-react";
import * as api from "../api/client";
import type { McpDiscoveryResponse } from "../types/api";

export interface McpConnectModalProps {
  open: boolean;
  onClose: () => void;
  initialDiscovery?: McpDiscoveryResponse | null;
}

export interface McpConnectionSnippets {
  baseUrl: string;
  mcpUrl: string;
  llmsUrl: string;
  openApiUrl: string;
  claudeCli: string;
  httpJson: string;
  stdioJson: string;
}

export function resolveDefaultMcpBaseUrl(origin?: string | null): string {
  const raw =
    origin !== undefined
      ? origin
      : typeof window !== "undefined" && window.location
      ? window.location.origin
      : "";
  const cleaned = String(raw ?? "").trim().replace(/\/+$/, "");
  if (/^https?:\/\/.+/i.test(cleaned)) {
    return cleaned;
  }
  return "http://127.0.0.1:8090";
}

export function normalizeMcpBaseUrl(raw: string): string {
  const cleaned = String(raw ?? "").trim().replace(/\/+$/, "");
  return cleaned || "http://127.0.0.1:8090";
}

export function buildMcpConnectionSnippets(
  rawBaseUrl: string,
  includeBearerAuth = false
): McpConnectionSnippets {
  const baseUrl = normalizeMcpBaseUrl(rawBaseUrl);
  const mcpUrl = `${baseUrl}/mcp`;
  const llmsUrl = `${baseUrl}/llms.txt`;
  const openApiUrl = `${baseUrl}/openapi.json`;

  const claudeCli = includeBearerAuth
    ? `claude mcp add --transport http panelpress ${mcpUrl} --header "Authorization: Bearer YOUR_PANELPRESS_API_TOKEN"`
    : `claude mcp add --transport http panelpress ${mcpUrl}`;

  const httpServerEntry: Record<string, unknown> = {
    url: mcpUrl,
  };
  if (includeBearerAuth) {
    httpServerEntry.headers = {
      Authorization: "Bearer YOUR_PANELPRESS_API_TOKEN",
    };
  }
  const httpJson = JSON.stringify(
    {
      mcpServers: {
        panelpress: httpServerEntry,
      },
    },
    null,
    2
  );

  const stdioServerEntry: Record<string, unknown> = {
    command: "uv",
    args: ["--directory", "/path/to/panelpress", "run", "panelpress", "mcp", "--url", baseUrl],
  };
  if (includeBearerAuth) {
    stdioServerEntry.env = {
      PANELPRESS_API_TOKEN: "YOUR_PANELPRESS_API_TOKEN",
    };
  }
  const stdioJson = JSON.stringify(
    {
      mcpServers: {
        panelpress: stdioServerEntry,
      },
    },
    null,
    2
  );

  return {
    baseUrl,
    mcpUrl,
    llmsUrl,
    openApiUrl,
    claudeCli,
    httpJson,
    stdioJson,
  };
}

export async function copyTextWithFallback(text: string): Promise<boolean> {
  if (!text) return false;
  if (
    typeof navigator !== "undefined" &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === "function"
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback for non-HTTPS LAN/Tailscale origins or denied permissions.
    }
  }
  if (typeof document === "undefined" || !document.body) {
    return false;
  }
  const previousFocus = document.activeElement as HTMLElement | null;
  const field = document.createElement("textarea");
  field.value = text;
  field.setAttribute("readonly", "");
  field.style.cssText = "position:fixed;inset-block-start:0;opacity:0;pointer-events:none;";
  document.body.append(field);
  field.select();
  try {
    return typeof document.execCommand === "function" ? document.execCommand("copy") : false;
  } catch {
    return false;
  } finally {
    field.remove();
    previousFocus?.focus?.({ preventScroll: true });
  }
}

interface CopySnippetButtonProps {
  snippetKey: string;
  targetText: string;
  ariaLabel: string;
  lastAnnouncementRef: { current: string };
}

function CopySnippetButton({
  snippetKey,
  targetText,
  ariaLabel,
  lastAnnouncementRef,
}: CopySnippetButtonProps) {
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const [statusText, setStatusText] = useState("");
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null && typeof window !== "undefined") {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = async () => {
    if (timerRef.current !== null && typeof window !== "undefined") {
      window.clearTimeout(timerRef.current);
    }
    const ok = await copyTextWithFallback(targetText);
    let msg = ok ? "Copied" : "Copy failed";
    if (msg === lastAnnouncementRef.current) {
      msg += "\u00A0";
    }
    lastAnnouncementRef.current = msg;
    setCopyState(ok ? "copied" : "failed");
    setStatusText(msg);
    if (typeof window !== "undefined") {
      timerRef.current = window.setTimeout(() => {
        setCopyState("idle");
        setStatusText("");
      }, 2000);
    }
  };

  return (
    <span className="inline-flex items-center gap-1.5 shrink-0">
      <span
        role="status"
        data-testid={`mcp-copy-status-${snippetKey}`}
        className={`text-[11px] font-medium transition-opacity duration-150 ${
          statusText
            ? copyState === "failed"
              ? "opacity-100 text-[#E5484D]"
              : "opacity-100 text-emerald-400"
            : "opacity-0 pointer-events-none select-none"
        }`}
      >
        {statusText}
      </span>
      <button
        type="button"
        data-testid={`mcp-copy-${snippetKey}`}
        aria-label={ariaLabel}
        title={ariaLabel}
        data-copied={copyState === "copied" ? "" : undefined}
        data-failed={copyState === "failed" ? "" : undefined}
        onClick={() => void handleCopy()}
        className="min-h-[36px] min-w-[36px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.1] text-[#E6E8EC] inline-flex items-center justify-center transition-colors cursor-pointer"
      >
        {copyState === "copied" ? (
          <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
        ) : (
          <Copy className="w-3.5 h-3.5 text-[#00CEC9]" aria-hidden="true" />
        )}
      </button>
    </span>
  );
}

export function McpConnectModal({
  open,
  onClose,
  initialDiscovery = null,
}: McpConnectModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const lastAnnouncementRef = useRef("");
  const defaultOrigin = useMemo(() => resolveDefaultMcpBaseUrl(), []);
  const [baseUrl, setBaseUrl] = useState(defaultOrigin);
  const [includeBearerAuth, setIncludeBearerAuth] = useState(false);
  const [discovery, setDiscovery] = useState<McpDiscoveryResponse | null>(initialDiscovery);
  const [discoveryLoading, setDiscoveryLoading] = useState(false);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const baseUrlInputId = useId();
  const authToggleId = useId();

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
      if (typeof dlg.close === "function") {
        dlg.close();
      } else {
        dlg.removeAttribute("open");
      }
    }
  }, [open]);

  // Fallback for browsers without native <dialog closedby="any"> (e.g., Safari).
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!open || !dlg || typeof HTMLDialogElement === "undefined") return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dlg.close();
      }
      pressedOutside = false;
    };
    dlg.addEventListener("pointerdown", onPointerDown);
    dlg.addEventListener("pointerup", onPointerUp);
    return () => {
      dlg.removeEventListener("pointerdown", onPointerDown);
      dlg.removeEventListener("pointerup", onPointerUp);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    if (initialDiscovery) {
      setDiscovery(initialDiscovery);
      setDiscoveryError(null);
      return;
    }
    let active = true;
    setDiscoveryLoading(true);
    setDiscoveryError(null);
    api
      .fetchMcpDiscovery()
      .then((res) => {
        if (!active) return;
        setDiscovery(res);
      })
      .catch((err) => {
        if (!active) return;
        setDiscoveryError(err instanceof Error ? err.message : "Could not reach /mcp discovery");
      })
      .finally(() => {
        if (active) setDiscoveryLoading(false);
      });
    return () => {
      active = false;
    };
  }, [open, initialDiscovery]);

  const snippets = useMemo(
    () => buildMcpConnectionSnippets(baseUrl, includeBearerAuth),
    [baseUrl, includeBearerAuth]
  );

  const handleDialogClose = () => {
    const dlg = dialogRef.current;
    if (dlg) {
      dlg.returnValue = "";
    }
    if (open) {
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      data-testid="mcp-connect-modal"
      aria-labelledby="mcp-connect-title"
      onClose={handleDialogClose}
      {...({ closedby: "any" } as Record<string, unknown>)}
      className="m-auto w-[min(96vw,780px)] max-h-[90dvh] rounded-2xl bg-[#12141A] text-[#E6E8EC] border border-white/[0.1] p-0 shadow-2xl overflow-hidden open:flex flex-col backdrop:bg-black/75"
    >
      {/* Header */}
      <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <Plug className="w-4 h-4 text-[#00CEC9] shrink-0" aria-hidden="true" />
          <div className="min-w-0">
            <h1 id="mcp-connect-title" className="text-sm font-semibold text-[#E6E8EC] truncate">
              Connect External AI (MCP)
            </h1>
            <p className="text-[11px] text-[#8C93A3] truncate">
              Connect external coding or writing assistants to your comic project
            </p>
          </div>
        </div>
        <button
          type="button"
          autoFocus
          data-testid="mcp-connect-close-btn"
          onClick={onClose}
          aria-label="Close MCP connection dialog"
          className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer shrink-0"
        >
          <X className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
        {/* Live Discovery Pill */}
        <div
          data-testid="mcp-discovery-banner"
          className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 flex flex-wrap items-center justify-between gap-2"
        >
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${
                discovery?.ok
                  ? "bg-emerald-400"
                  : discoveryError
                  ? "bg-amber-400"
                  : "bg-[#8C93A3] animate-pulse"
              }`}
              aria-hidden="true"
            />
            <span className="font-medium text-[#E6E8EC]">
              {discovery?.ok
                ? `Ready · ${discovery.tools_count} tools · Streamable HTTP · v${discovery.version}`
                : discoveryLoading
                ? "Checking live MCP endpoint..."
                : discoveryError
                ? `Discovery offline (${discoveryError})`
                : "Streamable HTTP & Stdio MCP"}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={snippets.llmsUrl}
              target="_blank"
              rel="noopener noreferrer"
              data-testid="mcp-llms-link"
              className="min-h-[32px] px-2.5 rounded-lg bg-[#0B0C0F] hover:bg-[#1F232C] border border-white/[0.08] text-[#00CEC9] font-medium inline-flex items-center gap-1"
            >
              <span>/llms.txt</span>
              <ExternalLink className="w-3 h-3" aria-hidden="true" />
            </a>
            <a
              href={snippets.openApiUrl}
              target="_blank"
              rel="noopener noreferrer"
              data-testid="mcp-openapi-link"
              className="min-h-[32px] px-2.5 rounded-lg bg-[#0B0C0F] hover:bg-[#1F232C] border border-white/[0.08] text-[#8C93A3] hover:text-[#E6E8EC] font-medium inline-flex items-center gap-1"
            >
              <span>/openapi.json</span>
              <ExternalLink className="w-3 h-3" aria-hidden="true" />
            </a>
          </div>
        </div>

        {/* Target Studio URL & Auth Toggle */}
        <div className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor={baseUrlInputId} className="font-semibold text-[#E6E8EC]">
              Studio Base URL
            </label>
            {baseUrl !== defaultOrigin && (
              <button
                type="button"
                data-testid="mcp-reset-url-btn"
                onClick={() => setBaseUrl(defaultOrigin)}
                className="text-[11px] text-[#00CEC9] hover:underline inline-flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" aria-hidden="true" />
                <span>Reset to current origin</span>
              </button>
            )}
          </div>
          <input
            id={baseUrlInputId}
            type="url"
            value={baseUrl}
            onChange={(e) => setBaseUrl(e.target.value)}
            data-testid="mcp-base-url-input"
            placeholder="http://127.0.0.1:8090"
            className="w-full min-h-[40px] px-3 rounded-lg bg-[#0B0C0F] border border-white/[0.1] text-[#E6E8EC] font-mono text-xs focus:outline-none focus:border-[#00CEC9]"
          />
          <label
            htmlFor={authToggleId}
            className="flex items-center gap-2 text-[#8C93A3] cursor-pointer select-none pt-0.5"
          >
            <input
              id={authToggleId}
              type="checkbox"
              data-testid="mcp-auth-toggle"
              checked={includeBearerAuth}
              onChange={(e) => setIncludeBearerAuth(e.target.checked)}
              className="rounded border-white/20 bg-[#0B0C0F] text-[#E5484D] focus:ring-0"
            />
            <span>
              Include <code className="text-[#E6E8EC]">Authorization: Bearer</code> header (when{" "}
              <code className="text-[#E6E8EC]">PANELPRESS_API_TOKEN</code> is enabled)
            </span>
          </label>
        </div>

        {/* Snippet 1: Streamable HTTP Endpoint */}
        <section className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-[#E6E8EC]">1. Streamable HTTP Endpoint</h2>
              <p className="text-[11px] text-[#8C93A3]">
                Recommended for Claude Code, Antigravity, Cursor, Codex, and HTTP MCP clients.
              </p>
            </div>
            <CopySnippetButton
              snippetKey="http-url"
              targetText={snippets.mcpUrl}
              ariaLabel="Copy Streamable HTTP endpoint URL"
              lastAnnouncementRef={lastAnnouncementRef}
            />
          </div>
          <pre className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.06] overflow-x-auto font-mono text-[11px] text-[#00CEC9]">
            <code data-testid="mcp-snippet-http-url">{snippets.mcpUrl}</code>
          </pre>
        </section>

        {/* Snippet 2: Claude Code CLI */}
        <section className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-[#E6E8EC]">2. Claude Code CLI</h2>
              <p className="text-[11px] text-[#8C93A3]">One-command registration over Streamable HTTP.</p>
            </div>
            <CopySnippetButton
              snippetKey="claude-cli"
              targetText={snippets.claudeCli}
              ariaLabel="Copy Claude Code CLI command"
              lastAnnouncementRef={lastAnnouncementRef}
            />
          </div>
          <pre className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.06] overflow-x-auto font-mono text-[11px] text-[#E6E8EC]">
            <code data-testid="mcp-snippet-claude-cli">{snippets.claudeCli}</code>
          </pre>
        </section>

        {/* Snippet 3: Streamable HTTP JSON */}
        <section className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-[#E6E8EC]">
                3. Streamable HTTP JSON (Cursor / Antigravity / Generic)
              </h2>
              <p className="text-[11px] text-[#8C93A3]">Paste into your client&apos;s mcpServers config.</p>
            </div>
            <CopySnippetButton
              snippetKey="http-json"
              targetText={snippets.httpJson}
              ariaLabel="Copy Streamable HTTP JSON config"
              lastAnnouncementRef={lastAnnouncementRef}
            />
          </div>
          <pre className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.06] overflow-x-auto font-mono text-[11px] text-[#E6E8EC]">
            <code data-testid="mcp-snippet-http-json">{snippets.httpJson}</code>
          </pre>
        </section>

        {/* Snippet 4: Stdio MCP JSON */}
        <section className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-semibold text-[#E6E8EC]">4. Stdio MCP JSON (Stdio-Only Clients)</h2>
              <p className="text-[11px] text-[#8C93A3]">
                Replace <code className="text-[#E6E8EC]">/path/to/panelpress</code> with your local checkout path.
              </p>
            </div>
            <CopySnippetButton
              snippetKey="stdio-json"
              targetText={snippets.stdioJson}
              ariaLabel="Copy Stdio MCP JSON config"
              lastAnnouncementRef={lastAnnouncementRef}
            />
          </div>
          <pre className="p-2.5 rounded-lg bg-[#0B0C0F] border border-white/[0.06] overflow-x-auto font-mono text-[11px] text-[#E6E8EC]">
            <code data-testid="mcp-snippet-stdio-json">{snippets.stdioJson}</code>
          </pre>
        </section>

        {/* Live Tools List */}
        {discovery?.tools?.length ? (
          <details
            data-testid="mcp-tools-details"
            className="rounded-xl bg-[#181B22] border border-white/[0.08] p-3"
          >
            <summary className="cursor-pointer font-semibold text-[#E6E8EC] select-none">
              View all {discovery.tools.length} live MCP tools
            </summary>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {discovery.tools.map((toolName) => (
                <code
                  key={toolName}
                  className="px-2 py-0.5 rounded bg-[#0B0C0F] border border-white/[0.06] font-mono text-[11px] text-[#8C93A3]"
                >
                  {toolName}
                </code>
              ))}
            </div>
          </details>
        ) : null}

        {/* Human-Only Safety Boundary & Skill Note */}
        <div className="rounded-xl bg-[#0B0C0F] border border-white/[0.08] p-3 flex items-start gap-2.5 text-[11px] text-[#8C93A3]">
          <ShieldCheck className="w-4 h-4 text-[#E5484D] shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1">
            <p className="text-[#E6E8EC] font-medium">Human-Only GPU Approval &amp; Agent Skill</p>
            <p>
              Protected local GPUs and paid cloud engines stay locked against agent callers. When an agent
              receives <code className="text-[#E6E8EC]">approval_needed</code>, click{" "}
              <strong className="text-[#E6E8EC]">Approve</strong> in the{" "}
              <strong className="text-[#E6E8EC]">Engines</strong> drawer to grant a timed lease. Copy{" "}
              <code className="text-[#E6E8EC]">skills/panelpress/SKILL.md</code> into your agent for the
              full Cast Sheet → Async Render → <code className="text-[#E6E8EC]">inspect_image</code> QA
              workflow.
            </p>
          </div>
        </div>
      </div>
    </dialog>
  );
}

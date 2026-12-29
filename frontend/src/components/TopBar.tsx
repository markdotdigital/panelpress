import { Activity, BookOpen, ChevronDown, Clapperboard, LayoutGrid, MessageSquare, Play, Plug } from "lucide-react";
import type { DotStatus, ProjectState, StudioView } from "../types/api";

interface TopBarProps {
  project: ProjectState | null;
  studioView: StudioView;
  onChangeView: (view: StudioView) => void;
  dotStatus: DotStatus;
  busyEngineCount?: number;
  liveEventCount?: number;
  onOpenProjects: () => void;
  onOpenEngines: () => void;
  onOpenActivity?: () => void;
  onOpenMcp?: () => void;
  onOpenReader?: () => void;
  onOpenPlayer?: () => void;
  onOpenStoryboard?: () => void;
}

const DOT_STYLES: Record<DotStatus, { dot: string; label: string }> = {
  online: { dot: "bg-emerald-400", label: "Online" },
  degraded: { dot: "bg-amber-400", label: "Degraded" },
  offline: { dot: "bg-[#6B7280]", label: "Offline" },
  approval_needed: { dot: "bg-[#E5484D] animate-pulse", label: "Approval" },
};

export function TopBar({
  project,
  studioView,
  onChangeView,
  dotStatus,
  busyEngineCount = 0,
  liveEventCount = 0,
  onOpenProjects,
  onOpenEngines,
  onOpenActivity,
  onOpenMcp,
  onOpenReader,
  onOpenPlayer,
  onOpenStoryboard,
}: TopBarProps) {
  const statusStyle = DOT_STYLES[dotStatus] ?? DOT_STYLES.offline;

  return (
    <header
      data-testid="top-bar"
      className="h-[48px] shrink-0 w-full bg-[#12141A] border-b border-white/[0.08] px-1.5 sm:px-3 flex items-center justify-between gap-1 sm:gap-1.5 select-none z-30 overflow-hidden"
    >
      {/* Left: Brand Hanko + Project Selector */}
      <button
        type="button"
        onClick={onOpenProjects}
        data-testid="project-selector-btn"
        aria-label="Select or create project"
        className="min-h-[40px] min-w-[40px] max-w-[78px] sm:max-w-[220px] px-1.5 sm:px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] flex items-center gap-1 sm:gap-1.5 text-left transition-colors cursor-pointer shrink"
      >
        <span
          className="w-2.5 h-2.5 rounded-full bg-[#E5484D] shrink-0 shadow-[0_0_8px_rgba(229,72,77,0.65)]"
          aria-hidden="true"
        />
        <span className="text-[12px] font-semibold tracking-tight text-[#E6E8EC] truncate min-w-0">
          {project ? project.title : "PANELPRESS"}
        </span>
        <ChevronDown className="w-3.5 h-3.5 text-[#8C93A3] shrink-0" />
      </button>

      {/* Center: Two-Mode Segmented Control */}
      <nav
        aria-label="Studio Mode"
        className="flex items-center bg-[#0B0C0F] p-0.5 rounded-lg border border-white/[0.08] shrink-0"
      >
        <button
          type="button"
          onClick={() => onChangeView("canvas")}
          data-testid="nav-page-canvas"
          aria-pressed={studioView === "canvas"}
          className={`min-h-[40px] min-w-[40px] px-2 sm:px-3 rounded-md text-[11px] sm:text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
            studioView === "canvas"
              ? "bg-[#181B22] text-[#E6E8EC] border border-white/[0.08]"
              : "text-[#8C93A3] hover:text-[#E6E8EC] border border-transparent"
          }`}
        >
          <LayoutGrid className="hidden sm:inline w-3.5 h-3.5 shrink-0" />
          <span>Page Canvas</span>
        </button>
        <button
          type="button"
          onClick={() => onChangeView("director")}
          data-testid="nav-director-chat"
          aria-pressed={studioView === "director"}
          className={`min-h-[40px] min-w-[40px] px-2 sm:px-3 rounded-md text-[11px] sm:text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap ${
            studioView === "director"
              ? "bg-[#181B22] text-[#E6E8EC] border border-white/[0.08]"
              : "text-[#8C93A3] hover:text-[#E6E8EC] border border-transparent"
          }`}
        >
          <MessageSquare className="hidden sm:inline w-3.5 h-3.5 shrink-0" />
          <span>Director Chat</span>
        </button>
      </nav>

      {/* Right: Storyboard + Play Comic + Activity Drawer + Single Engines Status Dot */}
      <div className="flex items-center gap-1 sm:gap-1.5 shrink-0">
        {project && onOpenStoryboard && (
          <button
            type="button"
            onClick={onOpenStoryboard}
            data-testid="topbar-storyboard-btn"
            aria-label="Open Script-to-Storyboard Wizard"
            title="Script-to-Storyboard Wizard"
            className="flex min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0"
          >
            <Clapperboard className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
            <span className="hidden lg:inline text-xs font-medium text-[#E6E8EC]">Storyboard</span>
          </button>
        )}
        {project && onOpenReader && (
          <button
            type="button"
            onClick={onOpenReader}
            data-testid="topbar-read-issue-btn"
            aria-label="Read comic issue in 2-page spread flipbook"
            title="Read Issue (2-Page Spread Flipbook)"
            className="min-h-[40px] min-w-[40px] px-2 sm:px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-[#00CEC9]/35 text-[#E6E8EC] flex items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0"
          >
            <BookOpen className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" aria-hidden="true" />
            <span className="hidden sm:inline text-xs font-medium">Read</span>
          </button>
        )}
        {project && onOpenPlayer && (
          <button
            type="button"
            onClick={onOpenPlayer}
            data-testid="topbar-play-comic-btn"
            aria-label="Play comic with character voices"
            title="Play Comic with Character Voices"
            className="min-h-[40px] min-w-[40px] px-2 sm:px-2.5 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white flex items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0 shadow-[0_0_12px_rgba(229,72,77,0.35)]"
          >
            <Play className="w-3.5 h-3.5 fill-current shrink-0" />
            <span className="hidden sm:inline text-xs font-semibold">Play</span>
          </button>
        )}
        {onOpenActivity && (
          <button
            type="button"
            onClick={onOpenActivity}
            data-testid="activity-log-btn"
            aria-label="Open Studio Cockpit, Diagnostics, and Activity Log"
            title="Studio Cockpit, Diagnostics & Activity Log"
            className="relative min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] flex items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0"
          >
            <Activity className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
            <span className="hidden md:inline text-xs font-medium text-[#E6E8EC]">Logs</span>
            {liveEventCount > 0 && (
              <span
                data-testid="topbar-live-dot"
                aria-hidden="true"
                className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse shrink-0"
              />
            )}
          </button>
        )}
        {onOpenMcp && (
          <button
            type="button"
            onClick={onOpenMcp}
            data-testid="topbar-mcp-btn"
            aria-label="Connect AI Agent via MCP"
            title="Connect External AI"
            className="hidden sm:flex min-h-[40px] min-w-[40px] px-2 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0"
          >
            <Plug className="w-3.5 h-3.5 text-[#00CEC9] shrink-0" />
            <span className="hidden md:inline text-xs font-medium text-[#E6E8EC]">MCP</span>
          </button>
        )}
        <button
          type="button"
          onClick={onOpenEngines}
          data-testid="engines-status-btn"
          aria-label={`Engines status: ${statusStyle.label}`}
          className="min-h-[40px] min-w-[40px] px-2 sm:px-3 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] flex items-center justify-center gap-1.5 transition-colors cursor-pointer shrink-0"
        >
          <span className={`w-2.5 h-2.5 rounded-full shrink-0 ${statusStyle.dot}`} />
          <span className="hidden sm:inline text-[11px] sm:text-xs font-medium text-[#E6E8EC]">
            Engines
          </span>
          {busyEngineCount > 0 && (
            <span
              data-testid="engines-busy-badge"
              className="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/50 text-[10px] font-semibold text-amber-200 animate-pulse"
            >
              Busy
            </span>
          )}
        </button>
      </div>
    </header>
  );
}

import { Brush, Eye, Type } from "lucide-react";
import type { CanvasMode } from "../types/api";

interface ModePillProps {
  mode: CanvasMode;
  onChangeMode: (mode: CanvasMode) => void;
}

const MODES: Array<{ id: CanvasMode; label: string; title: string; Icon: typeof Eye }> = [
  { id: "view", label: "View", title: "Inspect & edit panel", Icon: Eye },
  { id: "letter", label: "Letter", title: "Place dialogue & captions", Icon: Type },
  { id: "mask", label: "Mask", title: "Paint area to regenerate", Icon: Brush },
];

export function ModePill({ mode, onChangeMode }: ModePillProps) {
  return (
    <div
      data-testid="mode-pill"
      role="group"
      aria-label="Canvas Interaction Mode"
      className="h-[44px] px-1 rounded-full bg-[#12141A]/95 backdrop-blur-md border border-white/[0.12] shadow-2xl flex items-center gap-0.5"
    >
      {MODES.map(({ id, label, title, Icon }) => {
        const active = mode === id;
        return (
          <button
            key={id}
            type="button"
            data-testid={`mode-pill-${id}`}
            aria-pressed={active}
            title={title}
            onClick={() => onChangeMode(id)}
            className={`min-h-[40px] min-w-[40px] h-[36px] px-3.5 rounded-full text-xs font-semibold flex items-center gap-1.5 transition-colors cursor-pointer ${
              active
                ? "bg-[#E5484D] text-white shadow-sm"
                : "text-[#8C93A3] hover:text-[#E6E8EC]"
            }`}
          >
            <Icon className="w-3.5 h-3.5 shrink-0" />
            <span>{label}</span>
          </button>
        );
      })}
    </div>
  );
}

import { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";

interface KeyboardShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS: Array<{ keys: string[]; label: string; detail: string }> = [
  { keys: ["?"], label: "Keyboard Shortcuts", detail: "Toggle this quick reference overlay" },
  { keys: ["←", "→"], label: "Previous / Next Page", detail: "Step across pages when viewing the canvas" },
  { keys: ["1"], label: "View Mode", detail: "Pan, zoom, and inspect finished panels" },
  { keys: ["2"], label: "Letter Mode", detail: "Edit balloons, captions, and dynamic SFX" },
  { keys: ["3"], label: "Mask / Inpaint Mode", detail: "Paint repair masks over active panel art" },
  { keys: ["Space"], label: "Watch Mode", detail: "Open or toggle playback in Audio Drama player" },
  { keys: ["C"], label: "Cast Bible", detail: "Open character sheets and voice casting drawer" },
  { keys: ["Esc"], label: "Close Overlay", detail: "Dismiss the active modal or popover" },
];

export function KeyboardShortcutsModal({ open, onClose }: KeyboardShortcutsModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      if (typeof dialog.showModal === "function") {
        dialog.showModal();
      } else {
        dialog.setAttribute("open", "");
      }
    } else if (!open && dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
      }
    }
  }, [open]);

  return (
    <dialog
      ref={dialogRef}
      data-testid="keyboard-shortcuts-modal"
      aria-labelledby="keyboard-shortcuts-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) {
          onClose();
        }
      }}
      className="m-auto w-[min(460px,calc(100vw-24px))] rounded-2xl bg-[#12141A] text-[#E6E8EC] border border-white/[0.12] shadow-2xl p-0 backdrop:bg-black/70 backdrop:backdrop-blur-xs"
    >
      <div className="px-4 py-3 border-b border-white/[0.08] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Keyboard className="w-4 h-4 text-[#E5484D]" aria-hidden="true" />
          <h1 id="keyboard-shortcuts-title" className="text-sm font-semibold">
            Keyboard Shortcuts
          </h1>
        </div>
        <button
          type="button"
          autoFocus
          onClick={onClose}
          aria-label="Close keyboard shortcuts"
          className="min-h-[36px] min-w-[36px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E5484D]"
        >
          <X className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>
      <div className="p-4">
        <ul className="divide-y divide-white/[0.06]">
          {SHORTCUTS.map((item) => (
            <li key={item.label} className="py-2.5 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="text-xs font-medium text-[#E6E8EC]">{item.label}</div>
                <div className="text-[11px] text-[#8C93A3]">{item.detail}</div>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {item.keys.map((k) => (
                  <kbd
                    key={k}
                    className="px-2 py-0.5 rounded-md bg-[#181B22] border border-white/[0.14] text-[11px] font-mono text-[#E6E8EC]"
                  >
                    {k}
                  </kbd>
                ))}
              </div>
            </li>
          ))}
        </ul>
      </div>
    </dialog>
  );
}

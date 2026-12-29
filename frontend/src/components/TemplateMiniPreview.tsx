import type { KomaTemplateMeta } from "../types/api";

interface TemplateMiniPreviewProps {
  meta: KomaTemplateMeta;
  templateId: string;
  active?: boolean;
  className?: string;
}

export function TemplateMiniPreview({
  meta,
  templateId,
  active = false,
  className = "w-full h-auto",
}: TemplateMiniPreviewProps) {
  const baseSlots = meta.slots.filter((s) => !s.is_inset);
  const insetSlots = meta.slots.filter((s) => s.is_inset);

  return (
    <svg
      role="img"
      aria-label={`${templateId} (${meta.slot_count} panels)`}
      viewBox="0 0 1280 1816"
      className={className}
      data-testid={`template-mini-preview-${templateId}`}
    >
      <title>{`${templateId}: ${meta.slot_count} panel layout`}</title>
      <rect
        x="0"
        y="0"
        width="1280"
        height="1816"
        rx="36"
        fill={meta.is_cover ? "#1B1528" : "#181B22"}
        stroke={active ? "#E5484D" : "rgba(255,255,255,0.16)"}
        strokeWidth={active ? 26 : 14}
      />
      {baseSlots.map((slot) => {
        if (Array.isArray(slot.polygon) && slot.polygon.length >= 3) {
          const pts = slot.polygon.map(([x, y]) => `${x},${y}`).join(" ");
          return (
            <polygon
              key={slot.slot_id}
              points={pts}
              fill={meta.is_cover ? "#2D2345" : "#252A36"}
              stroke={active ? "#FF8A8E" : "#8C93A3"}
              strokeWidth="16"
              strokeLinejoin="round"
            />
          );
        }
        const [x0, y0, x1, y1] = slot.bbox;
        return (
          <rect
            key={slot.slot_id}
            x={x0}
            y={y0}
            width={Math.max(10, x1 - x0)}
            height={Math.max(10, y1 - y0)}
            fill={meta.is_cover ? "#2D2345" : "#252A36"}
            stroke={active ? "#FF8A8E" : "#8C93A3"}
            strokeWidth="16"
          />
        );
      })}
      {insetSlots.map((slot) => {
        if (Array.isArray(slot.polygon) && slot.polygon.length >= 3) {
          const pts = slot.polygon.map(([x, y]) => `${x},${y}`).join(" ");
          return (
            <polygon
              key={slot.slot_id}
              points={pts}
              fill="#12141A"
              stroke="#F59E0B"
              strokeWidth="22"
              strokeLinejoin="round"
            />
          );
        }
        const [x0, y0, x1, y1] = slot.bbox;
        return (
          <rect
            key={slot.slot_id}
            x={x0}
            y={y0}
            width={Math.max(10, x1 - x0)}
            height={Math.max(10, y1 - y0)}
            fill="#12141A"
            stroke="#F59E0B"
            strokeWidth="22"
          />
        );
      })}
      {meta.is_cover && (
        <rect
          x="120"
          y="88"
          width="420"
          height="96"
          rx="18"
          fill="#E5484D"
          opacity="0.9"
        />
      )}
    </svg>
  );
}

"""Pure helpers for surgical lettering edits and slot-content swaps.

``nudge_lettering_item`` moves/resizes a single balloon, caption, or SFX item (or sets a
balloon's ``tail_target``) in normalized ``[0, 1]`` panel coordinates. ``swap_slot_contents``
swaps everything on two slots except their template identity (``slot_id`` / ``panel_id``).
The API layer owns locking, persistence, and the in-memory composite metadata cache.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from panelpress.models import (
    Balloon,
    Caption,
    Page,
    SfxItem,
    Slot,
    _validate_norm_point,
    _validate_norm_rect,
)
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

LetteringKind = Literal["balloon", "caption", "sfx"]

ASPECT_WARN_THRESHOLD = 0.25

# Slot fields that belong to the Koma template position, not to the panel content.
SWAP_PRESERVED_FIELDS = frozenset({"slot_id", "panel_id"})


class LetteringEditError(ValueError):
    """Invalid or unsatisfiable lettering edit (maps to HTTP 400/422)."""


class LetteringBaseUnavailableError(LetteringEditError):
    """Relative nudge needs a resolved base box that is not available (maps to HTTP 409)."""


class LetteringItemNotFoundError(LetteringEditError):
    """No balloon/caption/sfx matched item_id/index (maps to HTTP 404)."""


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lettering_inputs_fingerprint(page: Page) -> str:
    """Stable hash of every input that decides where auto-placed lettering lands on ``page``.

    Covers the template and each slot's balloon/caption/SFX identity, text, style and
    ``position`` hint. Explicit placement fields (``coords``, ``lock_coords``, ``tail_target``)
    are deliberately excluded: a nudge only rewrites those, and the cached last-composite boxes
    stay the right base for the *other* un-pinned items. Cached composite metadata is only a
    valid nudge base while this fingerprint (and the composite file) still match.
    """
    payload: list[Any] = [resolve_template_id(page.template_id)]
    for slot_id in sorted(page.slots):
        slot = page.slots[slot_id]
        payload.append(
            [
                slot_id,
                slot.panel_id,
                [[b.id, b.speaker, b.text, b.style, b.position] for b in slot.balloons],
                [[c.id, c.text, c.position] for c in slot.captions],
                [[s.id, s.text, s.position] for s in slot.sfx],
            ]
        )
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _find_item(
    slot: Slot,
    kind: LetteringKind,
    item_id: str | None,
    index: int | None,
) -> tuple[int, Balloon | Caption | SfxItem]:
    items: list[Any] = {
        "balloon": slot.balloons,
        "caption": slot.captions,
        "sfx": slot.sfx,
    }[kind]
    label = f"{kind} list of slot {slot.panel_id or slot.slot_id}"
    if item_id:
        for i, it in enumerate(items):
            if it.id == item_id:
                return i, it
        known = ", ".join(it.id for it in items) or "(empty)"
        raise LetteringItemNotFoundError(f"No {kind} with id {item_id!r} in {label}; ids: {known}")
    if index is None:
        raise LetteringEditError("Provide item_id or index to select the lettering item")
    if index < 0 or index >= len(items):
        raise LetteringItemNotFoundError(
            f"{kind} index {index} out of range in {label} (has {len(items)} item(s))"
        )
    return index, items[index]


def _find_resolved(
    panel_entry: dict[str, Any] | None,
    kind: LetteringKind,
    item: Balloon | Caption | SfxItem,
) -> dict[str, Any] | None:
    if not panel_entry:
        return None
    key = "resolved_sfx" if kind == "sfx" else "resolved_balloons"
    for entry in panel_entry.get(key) or []:
        if not isinstance(entry, dict) or entry.get("id") != item.id:
            continue
        if kind != "sfx" and entry.get("kind") not in (None, kind):
            continue
        return entry
    return None


def _resolved_base_rect(
    panel_entry: dict[str, Any] | None,
    kind: LetteringKind,
    item: Balloon | Caption,
) -> tuple[float, float, float, float] | None:
    """Normalized panel rect of the last composited balloon/caption (from ``local_bbox``)."""
    entry = _find_resolved(panel_entry, kind, item)
    if entry is None or not panel_entry:
        return None
    size = panel_entry.get("panel_size_px")
    box = entry.get("local_bbox")
    if not (isinstance(size, (list, tuple)) and len(size) == 2 and isinstance(box, (list, tuple)) and len(box) == 4):
        return None
    pw, ph = float(size[0]), float(size[1])
    if pw <= 0 or ph <= 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    return (
        _clamp(x0 / pw, 0.0, 1.0),
        _clamp(y0 / ph, 0.0, 1.0),
        _clamp(x1 / pw, 0.0, 1.0),
        _clamp(y1 / ph, 0.0, 1.0),
    )


def _resolved_base_point(
    panel_entry: dict[str, Any] | None,
    item: SfxItem,
) -> tuple[float, float] | None:
    """Normalized panel center of the last composited SFX (from page-canvas ``canvas_bbox``)."""
    entry = _find_resolved(panel_entry, "sfx", item)
    if entry is None or not panel_entry:
        return None
    size = panel_entry.get("panel_size_px")
    origin = panel_entry.get("panel_origin_px")
    box = entry.get("canvas_bbox")
    if not (
        isinstance(size, (list, tuple))
        and len(size) == 2
        and isinstance(origin, (list, tuple))
        and len(origin) == 2
        and isinstance(box, (list, tuple))
        and len(box) == 4
    ):
        return None
    pw, ph = float(size[0]), float(size[1])
    if pw <= 0 or ph <= 0:
        return None
    cx = (float(box[0]) + float(box[2])) * 0.5
    cy = (float(box[1]) + float(box[3])) * 0.5
    return (
        _clamp((cx - float(origin[0])) / pw, 0.0, 1.0),
        _clamp((cy - float(origin[1])) / ph, 0.0, 1.0),
    )


def _template_slot_bbox(page: Page, slot: Slot) -> tuple[float, float, float, float] | None:
    tpl = KOMA_TEMPLATES.get(resolve_template_id(page.template_id)) or {}
    for spec in tpl.get("slots") or []:
        if spec.get("slot_id") == slot.slot_id and spec.get("bbox"):
            return tuple(float(v) for v in spec["bbox"])  # type: ignore[return-value]
    return None


def nudge_lettering_item(
    page: Page,
    slot: Slot,
    *,
    kind: LetteringKind,
    item_id: str | None = None,
    index: int | None = None,
    dx: float | None = None,
    dy: float | None = None,
    coords: list[float] | tuple[float, ...] | None = None,
    tail_target: list[float] | tuple[float, float] | None = None,
    unpin: bool = False,
    panel_entry: dict[str, Any] | None = None,
    base_unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Apply one surgical edit to ``slot`` in place; returns a result summary.

    ``panel_entry`` is the slot's entry from the last composite's ``panel_lettering`` metadata
    (resolved boxes), used only when a relative nudge targets an item without stored coords.
    ``base_unavailable_reason`` (e.g. "the cached layout is stale") is appended to the 409
    message when no usable base exists.
    """
    no_base_msg = _NO_BASE_MSG.format(kind=kind)
    if base_unavailable_reason:
        no_base_msg = f"{no_base_msg} ({base_unavailable_reason})"
    relative = dx is not None or dy is not None
    if unpin and (relative or coords is not None):
        raise LetteringEditError("unpin cannot be combined with dx/dy or coords")
    if relative and coords is not None:
        raise LetteringEditError("Provide either dx/dy (relative) or coords (absolute), not both")
    if tail_target is not None and kind != "balloon":
        raise LetteringEditError("tail_target applies to balloons only")
    if not (relative or coords is not None or unpin or tail_target is not None):
        raise LetteringEditError("Nothing to do: provide dx/dy, coords, tail_target, or unpin=true")
    for label, val in (("dx", dx), ("dy", dy)):
        if val is not None and not math.isfinite(float(val)):
            raise LetteringEditError(f"{label} must be a finite number")

    _, item = _find_item(slot, kind, item_id, index)
    previous = list(item.coords) if item.coords is not None else None
    base_source = "none"

    if unpin:
        item.coords = None
        if not isinstance(item, SfxItem):
            item.lock_coords = False
        base_source = "unpinned"
    elif coords is not None:
        try:
            if isinstance(item, SfxItem):
                if len(coords) != 2:
                    raise ValueError("sfx coords must be a [x, y] point")
                item.coords = _validate_norm_point(coords)
            else:
                if len(coords) != 4:
                    raise ValueError(f"{kind} coords must be an [x0, y0, x1, y1] rect")
                item.coords = _validate_norm_rect(coords)
                item.lock_coords = True
        except ValueError as exc:
            raise LetteringEditError(str(exc)) from exc
        base_source = "absolute"
    elif relative:
        ddx = float(dx or 0.0)
        ddy = float(dy or 0.0)
        if isinstance(item, SfxItem):
            if item.coords is not None:
                bx, by = item.coords
                base_source = "stored_coords"
            else:
                pt = _resolved_base_point(panel_entry, item)
                if pt is None:
                    raise LetteringBaseUnavailableError(no_base_msg)
                bx, by = pt
                base_source = "last_composite"
            item.coords = (
                round(_clamp(bx + ddx, 0.0, 1.0), 4),
                round(_clamp(by + ddy, 0.0, 1.0), 4),
            )
        else:
            if item.coords is not None:
                rect = tuple(float(v) for v in item.coords)
                base_source = "stored_coords"
            else:
                resolved = _resolved_base_rect(panel_entry, kind, item)
                if resolved is None:
                    raise LetteringBaseUnavailableError(no_base_msg)
                rect = resolved
                base_source = "last_composite"
            w = rect[2] - rect[0]
            h = rect[3] - rect[1]
            nx0 = _clamp(rect[0] + ddx, 0.0, max(0.0, 1.0 - w))
            ny0 = _clamp(rect[1] + ddy, 0.0, max(0.0, 1.0 - h))
            try:
                item.coords = _validate_norm_rect((nx0, ny0, nx0 + w, ny0 + h))
            except ValueError as exc:
                raise LetteringEditError(f"Resulting rect is invalid: {exc}") from exc
            item.lock_coords = True

    if tail_target is not None and isinstance(item, Balloon):
        try:
            item.tail_target = _validate_norm_point(tail_target)
        except ValueError as exc:
            raise LetteringEditError(str(exc)) from exc

    return {
        "kind": kind,
        "item": item.model_dump(mode="json"),
        "previous_coords": previous,
        "base_source": base_source,
    }


_NO_BASE_MSG = (
    "Cannot compute a relative nudge: this {kind} has no stored coords and no resolved layout "
    "from a recent composite is available (never composited, server restarted, or the item is "
    "new since the last composite). Call composite_page first, or pass absolute `coords`."
)


def _active_render_aspect(slot: Slot) -> float | None:
    render = None
    if slot.active_render_id:
        render = next((r for r in slot.renders if r.render_id == slot.active_render_id), None)
    if render is None and slot.renders:
        render = slot.renders[-1]
    if render is None or render.height <= 0:
        return None
    return float(render.width) / float(render.height)


def aspect_warning_for(page: Page, slot: Slot) -> dict[str, Any] | None:
    """Warn when ``slot``'s active render aspect differs >25% from the slot's template box."""
    ra = _active_render_aspect(slot)
    bbox = _template_slot_bbox(page, slot)
    if ra is None or bbox is None:
        return None
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if bw <= 0 or bh <= 0:
        return None
    sa = bw / bh
    diff = abs(ra - sa) / sa
    if diff <= ASPECT_WARN_THRESHOLD:
        return None
    return {
        "slot_id": slot.slot_id,
        "panel_id": slot.panel_id,
        "render_aspect": round(ra, 3),
        "slot_aspect": round(sa, 3),
        "difference_pct": round(diff * 100.0, 1),
        "message": (
            f"Render aspect {ra:.2f} differs {diff * 100.0:.0f}% from slot {slot.slot_id} box aspect "
            f"{sa:.2f}; the image will be cropped to fit. Adjust with crop_slot (crop_center) "
            "or re-render this slot."
        ),
    }


def swap_slot_contents(slot_a: Slot, slot_b: Slot) -> Slot:
    """Swap every content field of two slots in place except ``slot_id`` / ``panel_id``."""
    for name in Slot.model_fields:
        if name in SWAP_PRESERVED_FIELDS:
            continue
        va = getattr(slot_a, name)
        vb = getattr(slot_b, name)
        setattr(slot_a, name, vb)
        setattr(slot_b, name, va)
    return slot_a

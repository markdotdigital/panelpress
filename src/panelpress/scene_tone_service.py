"""Scene tone matching orchestration: group, measure, grade, and persist new takes.

Uses the Page Critic's own grouping (:func:`panelpress.page_critic.collect_scene_groups`) and
divergence predicate (:func:`panelpress.page_critic.scene_drift_metrics`) so the before/after
numbers reported here are exactly the numbers ``cross_panel_consistency_drift`` is judged on.
Graded panels are written as NEW takes (``postprocess="tone_match"``); the previous take stays
in ``slot.renders`` and can be restored with ``switch_take``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from panelpress.compositor.export import extract_512_audit_crop
from panelpress.models import PanelRender, ProjectState, Slot, utc_now_iso
from panelpress.page_critic import (
    DRIFT_HUE_DIFF_DEG,
    DRIFT_HUE_RGB_SPREAD,
    DRIFT_LUMA_SPREAD,
    DRIFT_LUMA_SPREAD_BW,
    DRIFT_RGB_SPREAD,
    _get_active_render,
    _resolve_active_render_path,
    character_patch_norm,
    collect_scene_groups,
    patch_stats_from_rgb,
    scene_drift_metrics,
    scene_drift_tripped,
)
from panelpress.project_store import ProjectStore, resolve_safe_repo_path
from panelpress.sse import SSEBus
from panelpress.tone_match import (
    DEFAULT_STRENGTH,
    ToneStats,
    compute_tone_stats,
    is_tone_close,
    median_tone_stats,
    tone_match_image,
)

logger = logging.getLogger(__name__)

POSTPROCESS_TONE_MATCH = "tone_match"
BLUEPRINT_MODEL = "blueprint-grid-v1"
REVERT_REMINDER = (
    "Tone matching wrote NEW takes and left the previous takes in place. Revert any slot with "
    "switch_take(slot_id, old_render_id). Pages that already had a composite were re-composited; "
    "re-run run_page_critic (and composite_page for pages without a composite) to confirm "
    "cross_panel_consistency_drift cleared. The compositor's page-level tone "
    "harmonizer still runs on top of these takes; it only nudges toward the page median."
)

SlotKey = tuple[int, str]


@dataclass
class _Member:
    key: SlotKey
    page_number: int
    slot: Slot
    img_path: Path
    stats: dict[str, Any]
    tone: ToneStats | None = None
    graded: Image.Image | None = None


@dataclass
class _Outcome:
    key: SlotKey
    page_number: int
    slot: Slot
    old_render_id: str | None
    new_render_id: str | None = None
    skipped_reason: str | None = None
    src_render: PanelRender | None = None
    graded: Image.Image | None = None
    group: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _panel_label(page_number: int, slot: Slot) -> str:
    return slot.panel_id or f"p{page_number}_{slot.slot_id}"


def _round_metrics(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "luma_spread": round(float(m["luma_spread"]), 2),
        "rgb_spread": round(float(m["rgb_spread"]), 2),
        "max_hue_diff_deg": round(float(m["max_hue_diff"]), 1),
        "diverged": bool(m["diverged"]),
    }


_NEXT_STEPS = (
    "Options: pick a reference_panel with the intended lighting; re-render that panel with "
    "reference_images or an adjusted lighting prompt; or waive it via manage_waivers if the "
    "difference is intentional."
)


def _is_worse(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """True when grading made the group strictly worse on luma, rgb AND hue spread."""
    return (
        after["luma_spread"] > before["luma_spread"]
        and after["rgb_spread"] > before["rgb_spread"]
        and after["max_hue_diff"] > before["max_hue_diff"]
    )


def _tripped_clauses(tripped: list[str], m: dict[str, Any], is_bw: bool) -> str:
    parts: list[str] = []
    if "luma" in tripped:
        thr = DRIFT_LUMA_SPREAD_BW if is_bw else DRIFT_LUMA_SPREAD
        parts.append(f"luma_spread {m['luma_spread']:.1f} > {thr:g}")
    if "rgb" in tripped:
        parts.append(f"rgb_spread {m['rgb_spread']:.1f} > {DRIFT_RGB_SPREAD:g}")
    if "hue" in tripped:
        parts.append(
            f"hue gap {m['max_hue_diff']:.1f} deg > {DRIFT_HUE_DIFF_DEG:g} "
            f"with rgb_spread {m['rgb_spread']:.1f} > {DRIFT_HUE_RGB_SPREAD:g}"
        )
    return "; ".join(parts)


def _unresolved_hint(tripped: list[str], after: dict[str, Any], is_bw: bool) -> str:
    return (
        "Still diverged after grading: the residual drift is driven by hue/lighting differences "
        "(e.g. cool vs warm light) that mean/std tone transfer cannot resolve. Still tripping: "
        f"{_tripped_clauses(tripped, after, is_bw)}. {_NEXT_STEPS}"
    )


def _worsen_hint(before: dict[str, Any], rejected: dict[str, Any]) -> str:
    return (
        "Grading would have made this group worse on luma_spread, rgb_spread and max_hue_diff "
        f"({before['luma_spread']:.1f}/{before['rgb_spread']:.1f}/{before['max_hue_diff']:.1f} -> "
        f"{rejected['luma_spread']:.1f}/{rejected['rgb_spread']:.1f}/{rejected['max_hue_diff']:.1f}), "
        f"so no takes were created. {_NEXT_STEPS}"
    )


def _is_locked(slot: Slot) -> bool:
    return bool(slot.locked or slot.approval_state == "approved")


def _source_render(slot: Slot, project_dir: Path) -> tuple[PanelRender, Path] | str:
    """Pick the image to grade: the active take, or its un-graded root when it is already a tone_match take.

    Grading from the root keeps repeated runs from compounding. Returns ``(render, path)`` on
    success or a ``skipped_reason`` string: ``render_file_missing`` (active take's file is gone)
    or ``root_missing`` (the active take is itself a tone_match take whose un-graded root is
    unknown / deleted / missing on disk - grading the graded take again would compound, so skip).
    """
    active = _get_active_render(slot)
    if active is None:
        return "render_file_missing"
    src = active
    if active.postprocess == POSTPROCESS_TONE_MATCH:
        by_id = {r.render_id: r for r in slot.renders}
        root: PanelRender | None = active
        seen: set[str] = set()
        while root is not None and root.postprocess == POSTPROCESS_TONE_MATCH:
            if root.render_id in seen or not root.derived_from:
                root = None
                break
            seen.add(root.render_id)
            root = by_id.get(root.derived_from)
        if root is None:
            return "root_missing"
        root_path = resolve_safe_repo_path(root.image_path, project_dir)
        if root_path is None or not root_path.is_file():
            return "root_missing"
        return root, root_path
    path = resolve_safe_repo_path(src.image_path, project_dir)
    if path is None or not path.is_file():
        return "render_file_missing"
    return src, path


def _ungrouped_reason(slot: Slot, project_dir: Path) -> str:
    if slot.panel_type == "environment" or not slot.character_profile_ids:
        return "not_a_character_panel"
    active = _get_active_render(slot)
    if active is None:
        return "no_active_render"
    if active.model == BLUEPRINT_MODEL:
        return "blueprint_render"
    if _resolve_active_render_path(slot, project_dir) is None:
        return "render_file_missing"
    return "no_scene_peer"


def _resolve_scope(
    store: ProjectStore,
    project: ProjectState,
    *,
    panels: list[str] | None,
    page_number: int | None,
    include_adjacent: bool,
    reference_panel: str | None,
) -> tuple[list[Any], set[SlotKey] | None, SlotKey | None, list[tuple[SlotKey, Slot]]]:
    """Return (spread_pages, restrict_keys, reference_key, requested_slots)."""
    ref_key: SlotKey | None = None
    if reference_panel:
        rpage, rslot = store.resolve_slot(project, reference_panel.strip())
        ref_key = (rpage.page_number, rslot.slot_id)

    if panels:
        requested: list[tuple[SlotKey, Slot]] = []
        seen: set[SlotKey] = set()
        page_nums: set[int] = set()
        for ref in panels:
            pg, sl = store.resolve_slot(project, str(ref).strip())
            key = (pg.page_number, sl.slot_id)
            if key in seen:
                continue
            seen.add(key)
            requested.append((key, sl))
            page_nums.add(pg.page_number)
        restrict = set(seen)
        if ref_key is not None:
            restrict.add(ref_key)
            page_nums.add(ref_key[0])
        pages = [p for p in project.pages if p.page_number in page_nums]
        return pages, restrict, ref_key, requested

    n = int(page_number or 0)
    if n < 1 or n > len(project.pages):
        raise ValueError(f"page_number {page_number!r} is out of range (1..{len(project.pages)})")
    page = project.pages[n - 1]
    pages = [page]
    if include_adjacent:
        # Same neighbour the composite-time critic uses.
        adjacent = (
            project.pages[n - 2] if n > 1 else (project.pages[1] if len(project.pages) > 1 else None)
        )
        if adjacent is not None:
            pages.append(adjacent)
    return pages, None, ref_key, []


def match_scene_tones(
    store: ProjectStore,
    sse_bus: SSEBus | None,
    slug: str,
    *,
    panels: list[str] | None = None,
    page_number: int | None = None,
    include_adjacent: bool = True,
    reference_panel: str | None = None,
    strength: float = DEFAULT_STRENGTH,
    dry_run: bool = False,
    include_locked: bool = False,
    only_diverged: bool = True,
    refresh_composite: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Grade drifting character panels toward their scene's reference/median tone as new takes.

    With ``only_diverged`` (default) a group whose BEFORE metrics are not ``diverged`` is left
    alone (members: ``group_not_diverged``), also for explicit ``panels``. A group whose grade
    would be worse on luma_spread, rgb_spread AND max_hue_diff is not graded either
    (members: ``would_worsen``).
    """
    if bool(panels) == (page_number is not None):
        raise ValueError("Provide exactly one of `panels` (list of panel refs) or `page_number`.")
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("strength must be within 0.0..1.0")

    created: list[tuple[_Outcome, PanelRender, Path]] = []
    written: list[Path] = []
    pages_with_composite: set[int] = set()

    with store.get_lock(slug):
        project = store.get_project(slug)
        pdir = store.project_dir(slug)
        pages_with_composite = {p.page_number for p in project.pages if p.composite_path}
        is_bw = str(project.render_mode or "color").strip().lower() == "bw_manga"
        pages, restrict, ref_key, requested = _resolve_scope(
            store,
            project,
            panels=panels,
            page_number=page_number,
            include_adjacent=include_adjacent,
            reference_panel=reference_panel,
        )

        raw_groups = collect_scene_groups(pages, project, pdir)
        groups: list[dict[str, Any]] = []
        for g in raw_groups:
            items = [
                it for it in g["items"] if restrict is None or (it[0], it[1].slot_id) in restrict
            ]
            if len(items) >= 2:
                groups.append({**g, "items": items})
        if ref_key is not None and not any(
            (it[0], it[1].slot_id) == ref_key for g in groups for it in g["items"]
        ):
            raise ValueError(
                f"reference_panel {reference_panel!r} is not part of any measurable character/scene group"
            )

        members: dict[SlotKey, _Member] = {}
        outcomes: dict[SlotKey, _Outcome] = {}
        group_reports: list[dict[str, Any]] = []
        unresolved_groups = 0

        def _member_for(pnum: int, slot: Slot, img_path: Path, stats: dict[str, Any]) -> _Member:
            key = (pnum, slot.slot_id)
            if key not in members:
                members[key] = _Member(key, pnum, slot, img_path, stats)
            return members[key]

        def _tone_of(m: _Member) -> ToneStats:
            if m.tone is None:
                norm = character_patch_norm(m.slot)
                if m.graded is not None:
                    m.tone = compute_tone_stats(m.graded, norm)
                else:
                    with Image.open(m.img_path) as im:
                        m.tone = compute_tone_stats(im, norm)
            return m.tone

        for g in groups:
            cid = g["character_id"]
            bucket = g["bucket"]
            group_members = [_member_for(p, s, ip, st) for p, s, ip, st in g["items"]]
            before = scene_drift_metrics([m.stats for m in group_members], is_bw)
            ref_member = next((m for m in group_members if m.key == ref_key), None)
            group_label = f"{cid}@{bucket}"
            panel_labels = [_panel_label(m.page_number, m.slot) for m in group_members]
            ref_label = _panel_label(ref_member.page_number, ref_member.slot) if ref_member else None

            if only_diverged and not before["diverged"]:
                for m in group_members:
                    # setdefault: never replace a real result or a more specific earlier skip
                    outcomes.setdefault(
                        m.key,
                        _Outcome(
                            m.key,
                            m.page_number,
                            m.slot,
                            m.slot.active_render_id,
                            skipped_reason=(
                                "reference_panel" if m is ref_member else "group_not_diverged"
                            ),
                            group=group_label,
                        ),
                    )
                group_reports.append(
                    {
                        "character_id": cid,
                        "scene_bucket": bucket,
                        "panels": panel_labels,
                        "target": "reference" if ref_member else "median",
                        "reference_panel": ref_label,
                        "before": _round_metrics(before),
                        "after": _round_metrics(before),
                        "graded": False,
                        "resolved": None,
                        "tripped_after": [],
                        "hint": None,
                        "rejected_after": None,
                    }
                )
                continue

            if ref_member is not None:
                target = _tone_of(ref_member)
                target_kind = "reference"
            else:
                target = median_tone_stats([_tone_of(m) for m in group_members])
                target_kind = "median"

            fresh: list[tuple[_Member, dict[str, Any], _Outcome]] = []
            for m in group_members:
                if m is ref_member:
                    outcomes.setdefault(
                        m.key,
                        _Outcome(
                            m.key,
                            m.page_number,
                            m.slot,
                            m.slot.active_render_id,
                            skipped_reason="reference_panel",
                            group=group_label,
                        ),
                    )
                    continue
                prior = outcomes.get(m.key)
                if prior is not None and prior.graded is not None:
                    continue  # already graded by an earlier group in this run; stats are current
                active = _get_active_render(m.slot)
                oc = _Outcome(
                    m.key,
                    m.page_number,
                    m.slot,
                    active.render_id if active else None,
                    group=group_label,
                )
                if _is_locked(m.slot) and not include_locked:
                    oc.skipped_reason = "locked"
                elif is_tone_close(_tone_of(m), target):
                    oc.skipped_reason = "already_close"
                else:
                    picked = _source_render(m.slot, pdir)
                    if isinstance(picked, str):
                        oc.skipped_reason = picked
                    else:
                        src_render, src_path = picked
                        norm = character_patch_norm(m.slot)
                        with Image.open(src_path) as raw:
                            raw.load()
                            src_tone = compute_tone_stats(raw, norm)
                            graded = tone_match_image(
                                raw, src_tone, target, strength=float(strength), bw_manga=is_bw
                            )
                        after_stats = patch_stats_from_rgb(graded.convert("RGB"), norm)
                        if after_stats is None:
                            oc.skipped_reason = "image_too_small"
                        else:
                            oc.src_render = src_render
                            oc.graded = graded
                            fresh.append((m, m.stats, oc))
                            m.graded = graded
                            m.stats = after_stats
                            m.tone = None  # recomputed lazily from the graded pixels
                # a skip from a later group must not overwrite a real result from an earlier one
                if prior is None or prior.graded is None:
                    outcomes[m.key] = oc

            after = scene_drift_metrics([m.stats for m in group_members], is_bw)
            rejected: dict[str, Any] | None = None
            rejected_raw: dict[str, Any] = after
            if fresh and _is_worse(before, after):
                # Deterministic guard: revert only the grades made by this group, in memory.
                for m, orig_stats, oc in fresh:
                    m.graded = None
                    m.stats = orig_stats
                    m.tone = None
                    oc.graded = None
                    oc.src_render = None
                    oc.skipped_reason = "would_worsen"
                rejected = _round_metrics(after)
                rejected_raw = after
                fresh = []
                after = scene_drift_metrics([m.stats for m in group_members], is_bw)

            did_grade = bool(fresh)
            resolved = (not after["diverged"]) if did_grade else None
            tripped_after = scene_drift_tripped([m.stats for m in group_members], is_bw)
            hint: str | None = None
            if did_grade and not resolved:
                hint = _unresolved_hint(tripped_after, after, is_bw)
            elif rejected is not None:
                hint = _worsen_hint(before, rejected_raw)
            if (did_grade and not resolved) or (rejected is not None and before["diverged"]):
                unresolved_groups += 1
            group_reports.append(
                {
                    "character_id": cid,
                    "scene_bucket": bucket,
                    "panels": panel_labels,
                    "target": target_kind,
                    "reference_panel": ref_label,
                    "before": _round_metrics(before),
                    "after": _round_metrics(after),
                    "graded": did_grade,
                    "resolved": resolved,
                    "tripped_after": tripped_after,
                    "hint": hint,
                    "rejected_after": rejected,
                }
            )

        # Report requested / blueprint / ungrouped slots that never entered a group.
        scope_slots: list[tuple[SlotKey, int, Slot]] = []
        if requested:
            scope_slots = [(k, k[0], s) for k, s in requested]
        else:
            for pg in pages:
                for sl in pg.slots.values():
                    if sl.panel_type != "environment" and sl.character_profile_ids:
                        scope_slots.append(((pg.page_number, sl.slot_id), pg.page_number, sl))
        for key, pnum, sl in scope_slots:
            if key in outcomes:
                continue
            reason = _ungrouped_reason(sl, pdir)
            if not requested and reason not in {"blueprint_render", "render_file_missing"}:
                continue  # page mode: only surface actionable skips
            active = _get_active_render(sl)
            outcomes[key] = _Outcome(
                key, pnum, sl, active.render_id if active else None, skipped_reason=reason
            )

        graded_outcomes = [o for o in outcomes.values() if o.graded is not None]
        target_slot_by_key = {
            (pg.page_number, sid): sl for pg in project.pages for sid, sl in pg.slots.items()
        }

        if graded_outcomes and not dry_run:
            panels_dir = pdir / "panels"
            panels_dir.mkdir(parents=True, exist_ok=True)
            try:
                for oc in graded_outcomes:
                    if oc.src_render is None or oc.graded is None:
                        raise RuntimeError("internal: graded outcome missing source render or pixels")
                    slot = target_slot_by_key[oc.key]
                    new_id = f"ren_{uuid4().hex[:10]}"
                    out_path = panels_dir / f"{slot.panel_id or f'p{oc.page_number}_{slot.slot_id}'}_{new_id}.png"
                    oc.graded.save(out_path, "PNG")
                    written.append(out_path)
                    rel_img = out_path.resolve().relative_to(pdir.resolve()).as_posix()
                    rel_crop: str | None = None
                    if oc.src_render.crop_512_path:
                        crop_path = pdir / "crops" / f"{slot.panel_id or slot.slot_id}_crop_{new_id}.png"
                        try:
                            extract_512_audit_crop(out_path, slot.crop_center, crop_path)
                            written.append(crop_path)
                            rel_crop = crop_path.resolve().relative_to(pdir.resolve()).as_posix()
                        except (ValueError, OSError):
                            rel_crop = None  # panel < 512px; same limit as every other crop path
                    new_render = oc.src_render.model_copy(
                        deep=True,
                        update={
                            "render_id": new_id,
                            "image_path": rel_img,
                            "crop_512_path": rel_crop,
                            "derived_from": oc.src_render.render_id,
                            "postprocess": POSTPROCESS_TONE_MATCH,
                            "created_at": utc_now_iso(),
                        },
                    )
                    slot.renders.append(new_render)
                    slot.active_render_id = new_id
                    oc.new_render_id = new_id
                    created.append((oc, new_render, out_path))
                saved = store.save_project(project)
            except Exception:
                for p in written:
                    p.unlink(missing_ok=True)
                raise
            updated_at = saved.updated_at
        else:
            updated_at = None

    if sse_bus is not None and created:
        job_id = f"tone_{uuid4().hex[:8]}"
        for oc, new_render, _ in created:
            sse_bus.publish(
                slug,
                "render.completed",
                {
                    "job_id": job_id,
                    "slot_id": oc.slot.slot_id,
                    "panel_id": oc.slot.panel_id,
                    "page_number": oc.page_number,
                    "render": new_render.model_dump(mode="json"),
                },
            )

    # Same convention as a fresh render: pages that already have a composite are re-composited.
    recomposited: list[int] = []
    if refresh_composite is not None:
        for pnum in sorted({oc.page_number for oc, _, _ in created}):
            if pnum in pages_with_composite:
                refresh_composite(slug, pnum)
                recomposited.append(pnum)

    slot_reports: list[dict[str, Any]] = []
    for oc in sorted(outcomes.values(), key=lambda o: o.key):
        if oc.graded is not None:
            status = "would_create" if dry_run else "created"
        else:
            status = "skipped"
        slot_reports.append(
            {
                "panel": _panel_label(oc.page_number, oc.slot),
                "page_number": oc.page_number,
                "slot_id": oc.slot.slot_id,
                "old_render_id": oc.old_render_id,
                "new_render_id": oc.new_render_id,
                "status": status,
                "skipped_reason": oc.skipped_reason,
                "group": oc.group,
            }
        )

    return {
        "ok": True,
        "slug": slug,
        "dry_run": bool(dry_run),
        "strength": float(strength),
        "color_space": "luma_only_srgb" if is_bw else "cielab_d65",
        "groups": group_reports,
        "unresolved_groups": unresolved_groups,
        "slots": slot_reports,
        "created_count": len(created),
        "would_create_count": len(graded_outcomes) if dry_run else 0,
        "skipped_count": sum(1 for s in slot_reports if s["status"] == "skipped"),
        "recomposited_pages": recomposited,
        "updated_at": updated_at,
        "reminder": REVERT_REMINDER,
    }

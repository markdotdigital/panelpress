"""Waivers for intentional Page Critic / script-lint findings.

A :class:`~panelpress.models.Waiver` exempts matching findings from pass/fail and score
computation without hiding them: waived findings are reported in ``waived_issues`` annotated
with the waiver id. ``non_ascii_leak`` lint findings are never waivable (they guard against
model token leaks leaking into lettering and prompts).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from panelpress.models import PageCriticIssue, Waiver

__all__ = [
    "CRITIC_CODE_CATEGORY",
    "NON_WAIVABLE_LINT_CODES",
    "apply_critic_waivers",
    "find_waiver",
    "validate_waiver",
    "waiver_matches",
]

NON_WAIVABLE_LINT_CODES: frozenset[str] = frozenset({"non_ascii_leak"})

# Page Critic issue code -> PageCriticReport boolean it drives. Codes absent from this map
# (e.g. free-form VLM notes) never influence a category boolean.
CRITIC_CODE_CATEGORY: dict[str, str] = {
    "balloon_face_collision": "balloon_face_ok",
    "clipped_balloon_or_starburst": "tail_starburst_bounds_ok",
    "clipped_tail": "tail_starburst_bounds_ok",
    "reading_order_violation": "reading_order_ok",
    "awkward_or_misspelled_sfx": "sfx_spelling_ok",
    "slot_clone_or_extra_faces": "cross_panel_consistency_ok",
    "cross_panel_consistency_drift": "cross_panel_consistency_ok",
}


def validate_waiver(waiver: Waiver) -> None:
    """Raise ``ValueError`` if ``waiver`` targets something that must never be waived."""
    if waiver.scope == "lint" and waiver.code.strip().lower() in NON_WAIVABLE_LINT_CODES:
        raise ValueError(
            f"Lint code {waiver.code!r} cannot be waived: it guards against model token "
            "leaks (non-ASCII characters) reaching lettering and image prompts. "
            "Fix the text instead."
        )


def _flatten_details(details: dict[str, Any] | None) -> str:
    if not details:
        return ""
    try:
        return json.dumps(details, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(details)


def waiver_matches(
    waiver: Waiver,
    *,
    scope: str,
    code: str,
    page_number: int | None = None,
    slot_ids: Iterable[str | None] = (),
    texts: Iterable[str | None] = (),
) -> bool:
    """True when ``waiver`` covers a finding with these attributes.

    ``code`` must be equal; ``page_number`` / ``slot_id`` / ``match`` constraints apply only
    when set on the waiver. ``slot_ids`` are candidate identifiers for the finding's slot
    (e.g. ``s1`` and ``p1_s1``); ``texts`` are searched case-insensitively for ``match``.
    """
    if waiver.scope != scope or waiver.code != code:
        return False
    if scope == "lint" and code in NON_WAIVABLE_LINT_CODES:
        return False
    if waiver.page_number is not None and waiver.page_number != page_number:
        return False
    if waiver.slot_id is not None:
        wanted = waiver.slot_id.lower()
        if wanted not in {str(s).strip().lower() for s in slot_ids if s}:
            return False
    if waiver.match is not None:
        needle = waiver.match.lower()
        if not any(needle in str(t).lower() for t in texts if t):
            return False
    return True


def find_waiver(
    waivers: Iterable[Waiver],
    *,
    scope: str,
    code: str,
    page_number: int | None = None,
    slot_ids: Iterable[str | None] = (),
    texts: Iterable[str | None] = (),
) -> Waiver | None:
    slot_list = list(slot_ids)
    text_list = list(texts)
    for waiver in waivers:
        if waiver_matches(
            waiver,
            scope=scope,
            code=code,
            page_number=page_number,
            slot_ids=slot_list,
            texts=text_list,
        ):
            return waiver
    return None


def apply_critic_waivers(
    issues: list[PageCriticIssue],
    waivers: Iterable[Waiver],
    *,
    page_number: int,
) -> tuple[list[PageCriticIssue], list[PageCriticIssue]]:
    """Split ``issues`` into ``(remaining, waived)``; waived copies carry ``details.waiver_id``."""
    critic_waivers = [w for w in waivers if w.scope == "critic"]
    if not critic_waivers:
        return list(issues), []
    remaining: list[PageCriticIssue] = []
    waived: list[PageCriticIssue] = []
    for iss in issues:
        slot_ids = [iss.slot_id, f"p{page_number}_{iss.slot_id}" if iss.slot_id else None]
        hit = find_waiver(
            critic_waivers,
            scope="critic",
            code=iss.code,
            page_number=page_number,
            slot_ids=slot_ids,
            texts=[iss.message, _flatten_details(iss.details)],
        )
        if hit is None:
            remaining.append(iss)
        else:
            waived.append(
                iss.model_copy(update={"details": {**iss.details, "waiver_id": hit.id}})
            )
    return remaining, waived

"""4-Pass Writers' Room & Anti-Slop Dialogue Engine.

Decouples narrative craft & character voice from image-prompt engineering:
  Pass 1 — Story Spine: grounded conflict, character flaw/want, irreversible turn, AI-cliche banlist.
  Pass 2 — Silent-First Visual Beat Sheet: enforces 30-40% wordless interior panels + dynamic cross-gutter/breakout beats.
  Pass 3 — Subtext Dialogue Pass: voice-fingerprinted terse dialogue (median 5-8 words, max 13 words).
  Pass 4 — Ruthless Line Editor + Slop Gate: runs `audit_dialogue_slop()`, trims bloat, eliminates crutches.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from pydantic import BaseModel, Field

from panelpress.adapters.writer import extract_json_object
from panelpress.models import Balloon, Caption, ProjectState
from panelpress.script_lint import audit_dialogue_slop, lint_project_script
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

STOCK_AI_BANLIST: tuple[str, ...] = (
    "Not X, [Name] -- Y",
    "It's not X -- it's Y",
    "You dare...",
    "Too late, [Name]",
    "Enjoy the dark",
    "Time's up, [Name]",
    "Impossible...!",
    "pays empires for...",
    "borrowed night",
    "ellipsis-split double balloons (... / ...)",
    "SPEAKER: ... inside narrator captions",
    "narrator describing what is already drawn in the panel",
)


class WritersRoomSpine(BaseModel):
    """Pass 1 output: grounded narrative spine free of stock AI melodrama."""

    premise: str = ""
    human_conflict: str = ""
    protagonist_flaw: str = ""
    antagonist_logic: str = ""
    irreversible_turn: str = ""
    ending_resonance: str = ""
    banned_cliches: list[str] = Field(default_factory=lambda: list(STOCK_AI_BANLIST))


class VisualBeatSpec(BaseModel):
    """Pass 2 output per slot: silent-first storytelling and dynamic layout cues."""

    page_number: int
    slot_id: str
    silent: bool = False
    visual_story_beat: str = ""
    emotional_subtext: str = ""
    cross_gutter_lettering: bool = False
    breakout_edges: list[str] = Field(default_factory=list)


def format_cast_voice_fingerprints(project: ProjectState) -> str:
    """Render all Cast Voice Fingerprints cleanly for Writers' Room LLM passes."""
    if not project.cast:
        return "Cast Voice Fingerprints: (none defined yet)"
    lines = ["Cast Voice Fingerprints (every speaker MUST sound unmistakably distinct):"]
    for cid, m in project.cast.items():
        bits: list[str] = [f"- {m.name} (id={cid})"]
        if m.archetype:
            bits.append(f"role={m.archetype}")
        if m.personality:
            bits.append(f"personality={m.personality}")
        if m.cadence:
            bits.append(f"cadence={m.cadence}")
        elif m.speech_style:
            bits.append(f"speech_style={m.speech_style}")
        if m.subtext_avoidance:
            bits.append(f"talks_around={m.subtext_avoidance}")
        if m.verbal_habits:
            bits.append("verbal_habits=" + ", ".join(m.verbal_habits[:5]))
        if m.never_says:
            bits.append("NEVER_SAYS=" + ", ".join(m.never_says[:5]))
        if m.sample_lines:
            bits.append("sample_lines=" + " | ".join(repr(s) for s in m.sample_lines[:3]))
        lines.append("; ".join(bits))
    return "\n".join(lines)


def build_writers_room_prompts(
    project: ProjectState,
    *,
    spine: WritersRoomSpine | None = None,
    slop_audit: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Build decoupled prompts for all 4 Writers' Room passes."""
    cast_block = format_cast_voice_fingerprints(project)
    ban_str = "; ".join(STOCK_AI_BANLIST)

    pass1_spine = (
        "PASS 1 — STORY SPINE (No art prompts, no balloons yet).\n"
        f"Title: {project.title}\n"
        f"Current Synopsis: {project.synopsis or '(draft)'}\n"
        f"{cast_block}\n\n"
        "Return strict JSON with keys: premise, human_conflict, protagonist_flaw, antagonist_logic, "
        "irreversible_turn, ending_resonance.\n"
        "Rules: Ground the conflict in specific personal stakes, flawed motives, and quiet consequences. "
        "No cartoon villain monologues, no generic secret-syndicate slogans, no melodramatic prophecies."
    )

    pass2_beats = (
        "PASS 2 — SILENT-FIRST VISUAL BEAT SHEET.\n"
        "Plan every interior panel beat assuming the art carries 70% of the meaning.\n"
        "Hard rules:\n"
        "- Mark 30-40% of interior panels as `silent: true` (zero balloons, zero captions; optional crisp SFX).\n"
        "- Reserve narrator captions strictly for ironic counterpoint or sparse time/place anchors (max 1-2 per issue).\n"
        "- Flag 1-2 key dramatic panels per page with `cross_gutter_lettering: true` and 1 hero action panel per 2 pages "
        "with `breakout_edges: ['top']` or `['right']` to lead the reader's eye across frames.\n"
    )

    spine_block = ""
    if spine is not None:
        spine_block = (
            f"Locked Story Spine:\n"
            f"- Conflict: {spine.human_conflict}\n"
            f"- Protagonist Flaw: {spine.protagonist_flaw}\n"
            f"- Antagonist Logic: {spine.antagonist_logic}\n"
            f"- Irreversible Turn: {spine.irreversible_turn}\n\n"
        )

    pass3_dialogue = (
        "PASS 3 — SUBTEXT DIALOGUE PASS (Do NOT touch image prompts or artwork).\n"
        f"{spine_block}"
        f"{cast_block}\n\n"
        "Hard Craft Rules (learned from acclaimed graphic novels):\n"
        "1. Median speech balloon length: 5-8 words. Hard maximum: 13 words per balloon.\n"
        "2. At least 30-40% of interior panels MUST have ZERO balloons and ZERO captions (silent visual beats).\n"
        "3. Characters talk AROUND what hurts, interrupt each other, deflect, and leave things unsaid.\n"
        "4. ZERO exposition dumps: never explain the plot mechanics out loud if a gesture or object shows it.\n"
        "5. Cut redundant narrator commentary: max 2-3 terse captions across the ENTIRE issue.\n"
        f"6. STRICT BANLIST: {ban_str}.\n"
        "7. Return ONLY valid JSON: {\"pages\": [{\"page_number\": int, \"dynamic_gutter_crossing\": true, "
        "\"slots\": {\"s1\": {\"balloons\": [{\"speaker\": str, \"text\": str, \"style\": \"speech|whisper|shout|thought\", "
        "\"cross_gutter\": bool}], \"captions\": [{\"text\": str, \"cross_gutter\": bool}], \"breakout_edges\": []}}}]}"
    )

    issues_json = json.dumps((slop_audit or {}).get("issues") or [], indent=2)
    pass4_editor = (
        "PASS 4 — RUTHLESS LINE EDITOR & SLOP GATE.\n"
        f"{cast_block}\n\n"
        f"The deterministic Anti-Slop Gate flagged these exact defects:\n{issues_json}\n\n"
        "Fix EVERY flagged line without adding words elsewhere:\n"
        "- Delete or compress every cliché, antithesis crutch, ellipsis-split double balloon, and narrator dialogue leak.\n"
        "- Cut ~30% of remaining filler words so every line hits like real spoken subtext.\n"
        "- Return ONLY valid JSON in the exact same `{pages: [...]}` structure."
    )

    return {
        "pass1_spine": pass1_spine,
        "pass2_visual_beats": pass2_beats,
        "pass3_dialogue": pass3_dialogue,
        "pass4_line_editor": pass4_editor,
    }


def deterministic_line_editor(project: ProjectState) -> dict[str, Any]:
    """Deterministically eliminate structural AI-slop defects without changing any artwork.

    - Merges ellipsis-split double balloons (`foo...` + `...bar`) into one tight balloon.
    - Converts `"SPEAKER: ..."` narrator caption leaks into proper speech balloons (or trims).
    - Removes duplicate consecutive whitespace and cleans typographic quotes to ASCII.
    """
    merged_splits = 0
    converted_leaks = 0
    speaker_prefix_re = re.compile(
        r"^\s*([A-Z][A-Z0-9\-]{1,18}(?:\s+[A-Z][A-Z0-9\-]{1,18})?)\s*:\s+(.+)$"
    )
    legit_prefixes = {
        "log", "note", "file", "case", "date", "time", "loc", "day", "act", "scene", "chapter", "entry",
    }

    for page in project.pages:
        for slot in page.slots.values():
            # 1. Merge ellipsis-split consecutive balloons by same speaker
            new_balloons: list[Balloon] = []
            for bal in slot.balloons:
                txt = str(bal.text or "").strip()
                if (
                    new_balloons
                    and new_balloons[-1].speaker.strip().lower() == bal.speaker.strip().lower()
                    and (
                        new_balloons[-1].text.strip().endswith("...")
                        or new_balloons[-1].text.strip().endswith("\u2026")
                    )
                    and (txt.startswith("...") or txt.startswith("\u2026"))
                ):
                    head = re.sub(r"(?:\.\.\.|\u2026)+\s*$", "", new_balloons[-1].text.strip())
                    tail = re.sub(r"^\s*(?:\.\.\.|\u2026)+", "", txt).strip()
                    if tail:
                        combined = f"{head}, {tail}" if head and head[-1].isalnum() else f"{head} {tail}"
                        new_balloons[-1].text = re.sub(r"\s{2,}", " ", combined).strip()
                        merged_splits += 1
                        continue
                new_balloons.append(bal)
            slot.balloons = new_balloons

            # 2. Convert narrator caption dialogue leaks ("SPEAKER: line") into speech balloons
            kept_captions: list[Caption] = []
            for cap in slot.captions:
                m = speaker_prefix_re.match(str(cap.text or "").strip())
                if m and m.group(1).strip().lower() not in legit_prefixes:
                    raw_spk = m.group(1).strip()
                    raw_line = m.group(2).strip()
                    # Resolve canonical casing from cast if available
                    resolved_spk = raw_spk.title()
                    for cid, cm in project.cast.items():
                        if raw_spk.lower() in {cid.lower(), (cm.name or "").strip().lower()}:
                            resolved_spk = cm.name
                            break
                    # Sentence-case ALL-CAPS leaked speech
                    if raw_line.isupper() and len(raw_line) >= 6:
                        raw_line = raw_line[0].upper() + raw_line[1:].lower()
                    slot.balloons.append(
                        Balloon(
                            speaker=resolved_spk,
                            text=raw_line,
                            style="speech",
                            cross_gutter=bool(cap.cross_gutter),
                        )
                    )
                    converted_leaks += 1
                else:
                    kept_captions.append(cap)
            slot.captions = kept_captions

    lint_report = lint_project_script(project, auto_clean=True)
    slop_after = audit_dialogue_slop(project)
    return {
        "merged_ellipsis_splits": merged_splits,
        "converted_narrator_leaks": converted_leaks,
        "lint_auto_cleaned": lint_report.auto_cleaned_count,
        "slop_audit": slop_after,
    }


def apply_dialogue_rewrite_payload(
    project: ProjectState,
    payload: dict[str, Any],
    *,
    enable_dynamic_layout: bool = True,
) -> dict[str, Any]:
    """Apply a Writers' Room JSON dialogue/layout payload onto `project` without touching art renders."""
    pages_in = payload.get("pages")
    if not isinstance(pages_in, list):
        raise ValueError("Writers' Room payload must contain a 'pages' list")

    pages_by_num = {p.page_number: p for p in project.pages}
    updated_slots = 0
    for pg_spec in pages_in:
        if not isinstance(pg_spec, dict):
            continue
        pnum = int(pg_spec.get("page_number") or 0)
        page = pages_by_num.get(pnum)
        if page is None:
            continue
        tpl_id = resolve_template_id(page.template_id)
        is_cover = bool(KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False))
        if enable_dynamic_layout and not is_cover:
            if "dynamic_gutter_crossing" in pg_spec:
                page.dynamic_gutter_crossing = bool(pg_spec["dynamic_gutter_crossing"])
            else:
                page.dynamic_gutter_crossing = True

        slots_in = pg_spec.get("slots")
        if not isinstance(slots_in, dict):
            continue
        for sid, sl_spec in slots_in.items():
            if sid not in page.slots or not isinstance(sl_spec, dict):
                continue
            slot = page.slots[sid]
            if "balloons" in sl_spec and isinstance(sl_spec["balloons"], list):
                new_bs: list[Balloon] = []
                for rb in sl_spec["balloons"]:
                    if not isinstance(rb, dict) or not str(rb.get("text") or "").strip():
                        continue
                    new_bs.append(
                        Balloon(
                            speaker=str(rb.get("speaker") or "Character").strip(),
                            text=str(rb["text"]).strip(),
                            style=str(rb.get("style") or "speech").strip().lower(),
                            position=str(rb.get("position") or "auto"),
                            cross_gutter=bool(rb.get("cross_gutter", False)),
                        )
                    )
                slot.balloons = new_bs
            if "captions" in sl_spec and isinstance(sl_spec["captions"], list):
                new_cs: list[Caption] = []
                for rc in sl_spec["captions"]:
                    if not isinstance(rc, dict) or not str(rc.get("text") or "").strip():
                        continue
                    new_cs.append(
                        Caption(
                            text=str(rc["text"]).strip(),
                            position=str(rc.get("position") or "auto"),
                            cross_gutter=bool(rc.get("cross_gutter", False)),
                        )
                    )
                slot.captions = new_cs
            if enable_dynamic_layout and not is_cover and "breakout_edges" in sl_spec:
                raw_edges = sl_spec.get("breakout_edges") or []
                clean_edges = [
                    str(e).strip().lower()
                    for e in raw_edges
                    if str(e).strip().lower() in {"top", "bottom", "left", "right"}
                ]
                slot.breakout_edges = clean_edges
                if clean_edges:
                    slot.breakout_strength = float(sl_spec.get("breakout_strength") or 0.72)
                else:
                    slot.breakout_strength = 0.0
            updated_slots += 1

    det_res = deterministic_line_editor(project)
    return {
        "updated_slots": updated_slots,
        **det_res,
    }


def _serialize_project_for_writers_room(project: ProjectState) -> str:
    """Compact JSON snapshot of interior pages, visual chunks, and current dialogue (no render paths)."""
    pages_out: list[dict[str, Any]] = []
    for page in project.pages:
        tpl_id = resolve_template_id(page.template_id)
        if KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False):
            continue
        slots_out: dict[str, Any] = {}
        for sid, sl in page.slots.items():
            slots_out[sid] = {
                "shot_scale": sl.shot_scale,
                "panel_type": sl.panel_type,
                "visual_summary": "; ".join(c.strip() for c in (sl.chunks or []) if c and c.strip())[:240],
                "balloons": [
                    {"speaker": b.speaker, "style": b.style, "text": b.text}
                    for b in sl.balloons
                ],
                "captions": [{"text": c.text} for c in sl.captions],
                "sfx": [s.text for s in sl.sfx],
            }
        pages_out.append(
            {
                "page_number": page.page_number,
                "template_id": page.template_id,
                "scene_header": page.scene_header,
                "slots": slots_out,
            }
        )
    return json.dumps({"title": project.title, "synopsis": project.synopsis, "pages": pages_out}, indent=2)


def summarize_writers_room_pages(project: ProjectState) -> list[dict[str, Any]]:
    """Compact page/slot dialogue + breakout summary for dry-run previews (no render paths)."""
    out: list[dict[str, Any]] = []
    for page in project.pages:
        tpl_id = resolve_template_id(page.template_id)
        if KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover", False):
            continue
        slots_out: dict[str, Any] = {}
        for sid, sl in page.slots.items():
            slots_out[sid] = {
                "balloons": [
                    {
                        "speaker": b.speaker,
                        "style": b.style,
                        "text": b.text,
                        "cross_gutter": bool(b.cross_gutter),
                    }
                    for b in sl.balloons
                ],
                "captions": [
                    {"text": c.text, "cross_gutter": bool(c.cross_gutter)}
                    for c in sl.captions
                ],
                "breakout_edges": list(sl.breakout_edges),
                "breakout_strength": float(sl.breakout_strength),
            }
        out.append(
            {
                "page_number": page.page_number,
                "template_id": page.template_id,
                "dynamic_gutter_crossing": bool(page.dynamic_gutter_crossing),
                "slots": slots_out,
            }
        )
    return out


def rewrite_project_dialogue_with_llm(
    project: ProjectState,
    *,
    llm_call: Any,
    spine: WritersRoomSpine | None = None,
    max_editor_passes: int = 2,
) -> dict[str, Any]:
    """Run decoupled Pass 3 (Subtext Dialogue) + Pass 4 (Ruthless Line Editor) via `llm_call(system, user) -> str`.

    Preserves all existing rendered panel images while rewriting dialogue, captions,
    and dynamic cross-gutter/breakout cues until `audit_dialogue_slop(project)["passed"]` is True
    (or `max_editor_passes` is exhausted).
    """
    before_audit = audit_dialogue_slop(project)
    working = copy.deepcopy(project)
    prompts = build_writers_room_prompts(working, spine=spine)

    # Pass 3: Subtext Dialogue Rewrite
    script_snapshot = _serialize_project_for_writers_room(working)
    raw_p3 = llm_call(
        prompts["pass3_dialogue"],
        f"Here is the current issue (visuals are ALREADY DRAWN; rewrite ONLY dialogue, captions, and cross_gutter/breakout_edges):\n{script_snapshot}",
    )
    parsed_p3 = extract_json_object(str(raw_p3 or ""))
    if not isinstance(parsed_p3, dict) or not isinstance(parsed_p3.get("pages"), list):
        raise ValueError("Writers' Room Pass 3 did not return valid JSON with a 'pages' list")
    p3_res = apply_dialogue_rewrite_payload(working, parsed_p3, enable_dynamic_layout=True)
    updated_slots = int(p3_res.get("updated_slots") or 0)
    merged_splits = int(p3_res.get("merged_ellipsis_splits") or 0)
    converted_leaks = int(p3_res.get("converted_narrator_leaks") or 0)

    # Pass 4: Ruthless Line Editor loop on any remaining slop findings
    editor_passes_run = 0
    for _ in range(max(0, int(max_editor_passes))):
        cur_audit = audit_dialogue_slop(working)
        if cur_audit["passed"]:
            break
        editor_passes_run += 1
        p4_prompts = build_writers_room_prompts(working, spine=spine, slop_audit=cur_audit)
        cur_snapshot = _serialize_project_for_writers_room(working)
        raw_p4 = llm_call(
            p4_prompts["pass4_line_editor"],
            f"Current draft needing line edits:\n{cur_snapshot}",
        )
        parsed_p4 = extract_json_object(str(raw_p4 or ""))
        if isinstance(parsed_p4, dict) and isinstance(parsed_p4.get("pages"), list):
            p4_res = apply_dialogue_rewrite_payload(working, parsed_p4, enable_dynamic_layout=True)
            updated_slots = max(updated_slots, int(p4_res.get("updated_slots") or 0))
            merged_splits += int(p4_res.get("merged_ellipsis_splits") or 0)
            converted_leaks += int(p4_res.get("converted_narrator_leaks") or 0)

    after_audit = audit_dialogue_slop(working)
    # Commit updated pages back into `project` in place
    project.pages = working.pages
    return {
        "before": before_audit,
        "after": after_audit,
        "editor_passes_run": editor_passes_run,
        "updated_slots": updated_slots,
        "merged_ellipsis_splits": merged_splits,
        "converted_narrator_leaks": converted_leaks,
    }

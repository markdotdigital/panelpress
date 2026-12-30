"""Shared Script-to-Storyboard parser, template planner, and multi-page issue scaffolder."""

from __future__ import annotations

import re
from typing import Any

from panelpress.models import (
    Balloon,
    Caption,
    Page,
    PageCausalBeat,
    ProjectState,
    SfxItem,
    Slot,
    SlotBeatSpec,
    StorySpine,
)
from panelpress.project_store import ProjectStore, validate_slug
from panelpress.script_lint import max_balloons_for_slot
from panelpress.style_presets import resolve_style_preset
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

_STYLE_SYNONYMS: dict[str, str] = {
    "speech": "speech",
    "dialogue": "speech",
    "normal": "speech",
    "thought": "thought",
    "thinking": "thought",
    "internal": "thought",
    "whisper": "whisper",
    "quiet": "whisper",
    "hushed": "whisper",
    "shout": "shout",
    "yell": "shout",
    "scream": "shout",
}

_SCENE_HEADER_RE = re.compile(
    r"^(?:#{1,3}\s*)?(?:SCENE|PAGE|ACT)\s*(?:(\d+)\s*(?:[:\-—]\s*(.*)|(\[.*\])?)?|(?:[:\-—]\s*(.+)))$",
    re.IGNORECASE,
)
_BRACKET_TAG_RE = re.compile(r"\[\s*([a-zA-Z_]+)\s*[:=]\s*([^\]]+?)\s*\]")
_SFX_INLINE_RE = re.compile(r"\bSFX\s*[:=]\s*([^|\]]+)", re.IGNORECASE)
_CAPTION_INLINE_RE = re.compile(r"\bCAPTION\s*[:=]\s*([^|\]]+)", re.IGNORECASE)
_DIALOGUE_INLINE_RE = re.compile(
    r"""^\s*([A-Za-z][A-Za-z0-9 _'-]{0,28}?)(?:\s*\((whisper|whispering|shout|shouting|yell|thought|thinking|quiet|hushed)\))?\s*:\s*["“]?(.+?)["”]?\s*$""",
    re.IGNORECASE,
)
_PANEL_PREFIX_RE = re.compile(r"^(?:[-*•]\s*|(?:panel|p|beat)\s*\d+\s*[:.)\-]\s*|\d+\s*[.)\-]\s*)", re.IGNORECASE)

_SHOT_SCALE_SYNONYMS: dict[str, str] = {
    "wide_shot": "wide_shot",
    "wide": "wide_shot",
    "establishing": "wide_shot",
    "extreme_wide": "wide_shot",
    "long_shot": "wide_shot",
    "full_shot": "wide_shot",
    "panorama": "wide_shot",
    "medium_shot": "medium_shot",
    "medium": "medium_shot",
    "mid": "medium_shot",
    "mid_shot": "medium_shot",
    "two_shot": "medium_shot",
    "medium_close_up": "medium_close_up",
    "medium_closeup": "medium_close_up",
    "mcu": "medium_close_up",
    "bust": "medium_close_up",
    "close_up": "close_up",
    "closeup": "close_up",
    "close": "close_up",
    "portrait": "close_up",
    "tight": "close_up",
    "extreme_close_up": "extreme_close_up",
    "extreme_closeup": "extreme_close_up",
    "ecu": "extreme_close_up",
    "macro": "extreme_close_up",
}


def _normalize_shot_scale(raw: Any) -> str | None:
    """Normalize human screenplay shot-scale phrases into canonical `Slot.shot_scale` literals."""
    txt = str(raw or "").strip().lower()
    if not txt:
        return None
    slug = re.sub(r"[\s\-]+", "_", txt)
    if slug in _SHOT_SCALE_SYNONYMS:
        return _SHOT_SCALE_SYNONYMS[slug]
    if "extreme" in txt and ("close" in txt or "ecu" in txt):
        return "extreme_close_up"
    if ("medium" in txt or "mid" in txt) and "close" in txt:
        return "medium_close_up"
    if "close" in txt or "tight" in txt or "portrait" in txt:
        return "close_up"
    if "wide" in txt or "establish" in txt or "panoram" in txt or "long" in txt:
        return "wide_shot"
    return "medium_shot"


def choose_storyboard_template(
    beat_count: int,
    pacing: str = "",
    explicit_template: str = "",
) -> str:
    """Resolve an explicit template or infer the best Koma-Wari layout for beat count + pacing."""
    if explicit_template and explicit_template.strip():
        return resolve_template_id(explicit_template.strip())
    p_low = str(pacing or "").strip().lower()
    if beat_count <= 1:
        return "full_bleed_splash_1panel"
    if beat_count == 2:
        return "splash_hero_2beat"
    if beat_count == 3:
        if "reveal" in p_low or "triptych" in p_low:
            return "dramatic_reveal_triptych_3panel"
        if "spotlight" in p_low or "character" in p_low:
            return "character_spotlight_3panel"
        return "widescreen_3tier_cinema"
    if beat_count == 4:
        if "anamorphic" in p_low or "letterbox" in p_low or "cinema" in p_low or "film" in p_low:
            return "cinema_anamorphic_4tier"
        if "flashback" in p_low or "memory" in p_low:
            return "cinematic_flashback_4panel"
        if "action" in p_low or "fight" in p_low or "slash" in p_low:
            return "manga_action_slash_4panel"
        if "quiet" in p_low or "slow" in p_low or "decompression" in p_low:
            return "silent_decompression_4panel"
        return "turning_point_4panel"
    if beat_count == 5:
        if "radial" in p_low or "impact" in p_low or "burst" in p_low or "explos" in p_low:
            return "radial_impact_5panel"
        if "spiral" in p_low or "reveal" in p_low:
            return "golden_spiral_5panel"
        if "dialogue" in p_low or "duel" in p_low:
            return "dialogue_duel_5panel"
        if "action" in p_low or "clash" in p_low:
            return "diagonal_shonen_clash_5panel"
        return "establishing_5panel"
    if beat_count == 6:
        if "action" in p_low or "climax" in p_low or "shatter" in p_low:
            return "kinetic_shatter_6panel"
        if "parallel" in p_low or "split" in p_low:
            return "dual_parallel_split_6panel"
        return "asymmetric_6panel_grid"
    return "cinematic_9panel_grid" if beat_count >= 7 else "establishing_5panel"


def parse_script_text_to_scenes(script_text: str) -> list[dict[str, Any]]:
    """
    Parse human-authored screenplay / beat-sheet text into structured `scenes[]` payloads.

    Supported syntax:
      SCENE 1: Rooftop Pursuit [pacing: action]
      - Wide rain-slick rooftop skyline | CAPTION: Midnight over Sector 7. [SFX: THUNDER]
      - Kira vaults the parapet | KIRA (shout): "Stop right there!" [SFX: WHOOSH]
    """
    raw_text = str(script_text or "").strip()
    if not raw_text:
        return []

    scenes: list[dict[str, Any]] = []
    cur_scene: dict[str, Any] | None = None

    def _start_scene(title: str, pacing: str = "", template_id: str = "", location_id: str = "") -> dict[str, Any]:
        sc: dict[str, Any] = {
            "title": title.strip() or f"Scene {len(scenes) + 1}",
            "pacing": pacing.strip(),
            "template_id": template_id.strip(),
            "location_id": location_id.strip(),
            "beats": [],
        }
        scenes.append(sc)
        return sc

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            # Blank line separates scenes only when current scene already has beats and next line isn't a bullet
            continue
        m_hdr = _SCENE_HEADER_RE.match(line)
        if m_hdr:
            scene_num_str = (m_hdr.group(1) or "").strip()
            title_raw = (m_hdr.group(2) or m_hdr.group(3) or m_hdr.group(4) or "").strip()
            pacing = ""
            tpl = ""
            loc = ""
            for tag_m in _BRACKET_TAG_RE.finditer(title_raw):
                k = tag_m.group(1).strip().lower()
                v = tag_m.group(2).strip()
                if k in ("pacing", "mood"):
                    pacing = v
                elif k in ("template", "template_id", "layout"):
                    tpl = v
                elif k in ("location", "location_id"):
                    loc = v
            clean_title = _BRACKET_TAG_RE.sub("", title_raw).strip(" -—:")
            default_title = f"Scene {scene_num_str}" if scene_num_str else f"Scene {len(scenes) + 1}"
            cur_scene = _start_scene(clean_title or default_title, pacing, tpl, loc)
            continue

        if cur_scene is None:
            cur_scene = _start_scene("Scene 1")

        # Extract optional inline bracket tags on the beat line ([SFX: ...], [CAST: ...], [SHOT: ...])
        sfx_vals: list[str] = []
        sfx_seen_lower: set[str] = set()
        cast_ids: list[str] = []
        shot_scale = ""
        beat_loc = ""
        for tag_m in _BRACKET_TAG_RE.finditer(line):
            k = tag_m.group(1).strip().lower()
            v = tag_m.group(2).strip()
            if k == "sfx" and v:
                if v.lower() not in sfx_seen_lower:
                    sfx_seen_lower.add(v.lower())
                    sfx_vals.append(v)
            elif k in ("cast", "cast_ids", "characters"):
                cast_ids.extend([c.strip() for c in v.split(",") if c.strip()])
            elif k in ("shot", "shot_scale"):
                shot_scale = v
            elif k in ("location", "location_id"):
                beat_loc = v
        clean_line = _BRACKET_TAG_RE.sub("", line).strip()
        clean_line = _PANEL_PREFIX_RE.sub("", clean_line).strip()
        if not clean_line:
            continue

        segments = [seg.strip() for seg in clean_line.split("|") if seg.strip()]
        desc_parts: list[str] = []
        caption_val = ""
        dialogues: list[dict[str, str]] = []

        for idx, seg in enumerate(segments):
            cap_m = _CAPTION_INLINE_RE.match(seg)
            if cap_m:
                caption_val = cap_m.group(1).strip().strip('"“”')
                continue
            sfx_m = _SFX_INLINE_RE.match(seg)
            if sfx_m:
                sv = sfx_m.group(1).strip().strip('"“”')
                if sv and sv.lower() not in sfx_seen_lower:
                    sfx_seen_lower.add(sv.lower())
                    sfx_vals.append(sv)
                continue
            if idx > 0 or len(segments) == 1:
                dlg_m = _DIALOGUE_INLINE_RE.match(seg)
                if dlg_m and (idx > 0 or '"' in seg or "“" in seg):
                    cand_spk = dlg_m.group(1).strip()
                    if cand_spk.lower() not in ("panel", "beat", "scene", "caption", "sfx"):
                        raw_st = str(dlg_m.group(2) or "speech").strip().lower()
                        dialogues.append(
                            {
                                "speaker": cand_spk,
                                "text": dlg_m.group(3).strip(),
                                "style": _STYLE_SYNONYMS.get(raw_st, "speech"),
                            }
                        )
                        continue
            desc_parts.append(seg)

        first_speaker = dialogues[0]["speaker"] if dialogues else ""
        description = " — ".join(desc_parts).strip() or (
            f"{first_speaker} speaks dramatically" if first_speaker else "Expressive comic panel beat"
        )
        beat_obj: dict[str, Any] = {
            "description": description,
            "subject_pose": description,
        }
        if len(dialogues) == 1:
            beat_obj["speaker"] = dialogues[0]["speaker"] or "Hero"
            beat_obj["dialogue"] = dialogues[0]["text"]
            beat_obj["dialogue_style"] = dialogues[0]["style"]
        elif len(dialogues) > 1:
            beat_obj["speaker"] = dialogues[0]["speaker"] or "Hero"
            beat_obj["balloons"] = dialogues
        if caption_val:
            beat_obj["caption"] = caption_val
        if len(sfx_vals) == 1:
            beat_obj["sfx"] = sfx_vals[0]
        elif len(sfx_vals) > 1:
            beat_obj["sfx"] = sfx_vals
        if cast_ids:
            beat_obj["cast_ids"] = cast_ids
        if shot_scale:
            norm_shot = _normalize_shot_scale(shot_scale)
            if norm_shot:
                beat_obj["shot_scale"] = norm_shot
        if beat_loc:
            beat_obj["location_id"] = beat_loc
        cur_scene["beats"].append(beat_obj)

    # Auto-split overly dense scenes (> 9 beats) into 5-panel pages so parsing never crashes validation
    normalized: list[dict[str, Any]] = []
    for sc in scenes:
        beats = list(sc.get("beats") or [])
        if not beats:
            continue
        if len(beats) <= 9:
            normalized.append(sc)
        else:
            chunk_n = 5
            for part_idx in range(0, len(beats), chunk_n):
                part_num = (part_idx // chunk_n) + 1
                normalized.append(
                    {
                        "title": f"{sc['title']} (Pt. {part_num})",
                        "pacing": sc.get("pacing", ""),
                        "template_id": "",
                        "location_id": sc.get("location_id", ""),
                        "beats": beats[part_idx : part_idx + chunk_n],
                    }
                )
    return normalized[:12]


def validate_and_plan_storyboard(
    raw_scenes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate scenes upfront and resolve each scene's Koma-Wari template & slot mapping."""
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ValueError("scenes must be a non-empty list of scene objects")

    planned: list[dict[str, Any]] = []
    for idx, raw_scene in enumerate(raw_scenes[:12]):
        if not isinstance(raw_scene, dict):
            continue
        beats = [b for b in (raw_scene.get("beats") or []) if isinstance(b, dict)]
        if not beats:
            continue
        tpl_id = choose_storyboard_template(
            len(beats),
            str(raw_scene.get("pacing") or ""),
            str(raw_scene.get("template_id") or "").strip(),
        )
        tpl_meta = KOMA_TEMPLATES.get(tpl_id)
        if not isinstance(tpl_meta, dict):
            raise ValueError(f"Unknown template_id {tpl_id!r} in scene {idx + 1}")
        tpl_slot_ids = list(tpl_meta.get("slot_ids") or [])
        if len(beats) > len(tpl_slot_ids):
            raise ValueError(
                f"Scene {idx + 1} has {len(beats)} beat(s), exceeding template "
                f"{tpl_id!r}'s {len(tpl_slot_ids)} slot(s) ({tpl_slot_ids}). "
                "Split into multiple scenes or pick a larger template (up to 9 panels)."
            )
        planned.append(
            {
                "scene_index": idx + 1,
                "title": str(raw_scene.get("title") or f"Scene {idx + 1}").strip(),
                "pacing": str(raw_scene.get("pacing") or "").strip(),
                "location_id": str(raw_scene.get("location_id") or "").strip() or None,
                "template_id": tpl_id,
                "slot_ids": tpl_slot_ids,
                "slot_count": len(tpl_slot_ids),
                "beats": beats,
            }
        )

    if not planned:
        raise ValueError("scenes must include at least one scene with non-empty beats")
    return planned


def _apply_style_preset_to_project(project: ProjectState, style_preset_id: str) -> str:
    preset = resolve_style_preset(style_preset_id)
    if preset is None:
        raise ValueError(f"Unknown style_preset {style_preset_id!r}")
    project.style_preset = str(preset["id"])
    project.dialogue_font = preset["dialogue_font"]
    project.sfx_font = preset["sfx_font"]
    project.title_font = preset["title_font"]
    project.render_mode = preset["render_mode"]
    project.reading_direction = preset["reading_direction"]
    chrome_data = dict(preset.get("page_chrome") or {})
    if chrome_data:
        project.page_chrome = project.page_chrome.model_validate(chrome_data)
    return str(preset["id"])


def _build_slot_for_beat(
    *,
    slot_id: str,
    page_number: int,
    beat: dict[str, Any],
    scene_loc: str | None,
    cast_ids_known: set[str],
    cast_name_to_id: dict[str, str] | None = None,
    template_id: str = "establishing_5panel",
    slot_beat: SlotBeatSpec | None = None,
    max_balloons_override: int | None = None,
    warnings_out: list[str] | None = None,
) -> Slot:
    desc = str(beat.get("description") or beat.get("prompt") or "").strip()
    chunks = [
        str(beat.get("subject_pose") or desc or "Expressive comic story beat").strip(),
        str(beat.get("wardrobe_props") or "").strip(),
        str(beat.get("lighting_mood") or "dramatic cinematic lighting").strip(),
        str(beat.get("medium_camera") or "clean editorial graphic novel framing").strip(),
    ]
    cast_ids = [
        str(c).strip()
        for c in (beat.get("cast_ids") or [])
        if str(c).strip() and (not cast_ids_known or str(c).strip() in cast_ids_known)
    ]
    if not cast_ids and cast_name_to_id:
        candidate_speakers: list[str] = []
        if beat.get("speaker"):
            candidate_speakers.append(str(beat.get("speaker") or ""))
        if isinstance(beat.get("balloons"), list):
            for rb in beat["balloons"]:
                if isinstance(rb, dict) and rb.get("speaker"):
                    candidate_speakers.append(str(rb.get("speaker") or ""))
        if slot_beat and slot_beat.visible_speakers:
            candidate_speakers.extend(slot_beat.visible_speakers)
        for raw_spk in candidate_speakers:
            spk_low = raw_spk.strip().lower()
            if spk_low and spk_low in cast_name_to_id:
                cid_match = cast_name_to_id[spk_low]
                if cid_match not in cast_ids:
                    cast_ids.append(cid_match)
    raw_pt = str(beat.get("panel_type") or ("character" if cast_ids else "environment")).strip().lower()
    panel_type: Any = raw_pt if raw_pt in {"character", "environment"} else ("character" if cast_ids else "environment")

    is_silent_beat = bool(beat.get("silent") is True or (slot_beat is not None and slot_beat.silent))
    cross_gutter_beat = bool(
        beat.get("cross_gutter") is True
        or (slot_beat is not None and slot_beat.cross_gutter_lettering)
    )

    balloons: list[Balloon] = []
    captions: list[Caption] = []
    if not is_silent_beat:
        raw_balloons = beat.get("balloons")
        if isinstance(raw_balloons, list):
            for raw_b in raw_balloons:
                if isinstance(raw_b, dict) and str(raw_b.get("text") or "").strip():
                    b_style_raw = str(raw_b.get("style") or raw_b.get("dialogue_style") or "speech").strip().lower()
                    balloons.append(
                        Balloon(
                            speaker=str(raw_b.get("speaker") or (cast_ids[0] if cast_ids else "Hero")).strip(),
                            text=str(raw_b["text"]).strip(),
                            style=_STYLE_SYNONYMS.get(b_style_raw, "speech"),
                            position=str(raw_b.get("position") or "auto").strip() or "auto",
                            cross_gutter=bool(raw_b.get("cross_gutter", False)),
                        )
                    )
        dlg = str(beat.get("dialogue") or "").strip()
        if dlg:
            raw_dstyle = str(beat.get("dialogue_style") or beat.get("style") or "speech").strip().lower()
            norm_dstyle: Any = _STYLE_SYNONYMS.get(raw_dstyle, "speech")
            balloons.append(
                Balloon(
                    speaker=str(beat.get("speaker") or (cast_ids[0] if cast_ids else "Hero")).strip(),
                    text=dlg,
                    style=norm_dstyle,
                    position="auto",
                    cross_gutter=cross_gutter_beat,
                )
            )

        # Enforce per-panel balloon cap (<= 2 standard, <= 3 wide dialogue/splash) so layouts stay legible
        balloon_cap = (
            max(1, int(max_balloons_override))
            if max_balloons_override is not None
            else max_balloons_for_slot(template_id, slot_id)
        )
        if len(balloons) > balloon_cap:
            orig_count = len(balloons)
            balloons = balloons[:balloon_cap]
            if warnings_out is not None:
                warnings_out.append(
                    f"p{page_number}_{slot_id}: capped {orig_count} balloons to {balloon_cap} (per-panel readability limit)."
                )

        if cross_gutter_beat and balloons and not any(b.cross_gutter for b in balloons):
            balloons[0].cross_gutter = True

        cap = str(beat.get("caption") or "").strip()
        if cap:
            captions.append(
                Caption(
                    text=cap,
                    position="top",
                    cross_gutter=bool(cross_gutter_beat and not balloons),
                )
            )

    sfx_items: list[SfxItem] = []
    raw_sfx_val = beat.get("sfx")
    if isinstance(raw_sfx_val, (list, tuple)):
        for entry in raw_sfx_val:
            if isinstance(entry, dict):
                txt = str(entry.get("text") or "").strip()
                if txt:
                    sfx_items.append(
                        SfxItem(
                            text=txt,
                            position=str(entry.get("position") or "auto").strip() or "auto",
                        )
                    )
            else:
                txt = str(entry or "").strip()
                if txt:
                    sfx_items.append(SfxItem(text=txt, position="auto"))
    elif raw_sfx_val is not None:
        raw_sfx = str(raw_sfx_val).strip()
        if raw_sfx:
            sfx_items.append(SfxItem(text=raw_sfx, position="auto"))

    raw_breakouts = beat.get("breakout_edges")
    if raw_breakouts is None and slot_beat is not None and slot_beat.breakout_edges:
        raw_breakouts = slot_beat.breakout_edges
    clean_breakouts = [
        str(e).strip().lower()
        for e in (raw_breakouts or [])
        if str(e).strip().lower() in {"top", "bottom", "left", "right"}
    ]

    slot_kwargs: dict[str, Any] = {
        "slot_id": slot_id,
        "panel_id": f"p{page_number}_{slot_id}",
        "panel_type": panel_type,
        "chunks": chunks,
        "character_profile_ids": cast_ids,
        "balloons": balloons,
        "captions": captions,
        "sfx": sfx_items,
        "breakout_edges": clean_breakouts,
        "breakout_strength": 0.72 if clean_breakouts else 0.0,
    }
    if beat.get("shot_scale"):
        norm_shot = _normalize_shot_scale(beat["shot_scale"])
        if norm_shot:
            slot_kwargs["shot_scale"] = norm_shot
    eff_loc = str(beat.get("location_id") or scene_loc or "").strip()
    if eff_loc:
        slot_kwargs["location_id"] = eff_loc
    return Slot.model_validate(slot_kwargs)


def _page_one_is_reusable(project: ProjectState, replace_existing_empty: bool) -> bool:
    if not replace_existing_empty or len(project.pages) != 1:
        return False
    p1_slots = list(project.pages[0].slots.values())
    has_content = any(
        s.active_render_id
        or bool(s.renders)
        or any(str(c or "").strip() for c in (s.chunks or []))
        or bool(s.balloons)
        or bool(s.captions)
        or bool(s.sfx)
        for s in p1_slots
    )
    return not has_content


def scaffold_storyboard_for_project(
    *,
    project_store: ProjectStore,
    slug: str,
    scenes: list[dict[str, Any]] | None = None,
    script_text: str | None = None,
    style_preset: str | None = None,
    story_spine: StorySpine | dict[str, Any] | None = None,
    page_beats: list[PageCausalBeat | dict[str, Any]] | None = None,
    max_balloons_per_slot: int | None = None,
    replace_existing_empty: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate and scaffold multi-page Koma-Wari storyboards honoring StorySpine, PageCausalBeats, and per-panel balloon caps."""
    clean_slug = validate_slug(slug)
    eff_scenes = list(scenes or [])
    if not eff_scenes and script_text and script_text.strip():
        eff_scenes = parse_script_text_to_scenes(script_text)
    planned = validate_and_plan_storyboard(eff_scenes)
    if style_preset and str(style_preset).strip():
        if resolve_style_preset(str(style_preset).strip()) is None:
            raise ValueError(f"Unknown style_preset {style_preset!r}")

    parsed_spine: StorySpine | None = (
        story_spine
        if isinstance(story_spine, StorySpine)
        else (StorySpine.model_validate(story_spine) if isinstance(story_spine, dict) else None)
    )
    parsed_beats: list[PageCausalBeat] | None = (
        [
            b if isinstance(b, PageCausalBeat) else PageCausalBeat.model_validate(b)
            for b in page_beats
            if isinstance(b, (PageCausalBeat, dict))
        ]
        if page_beats is not None
        else None
    )

    def _resolve_page_beat_map(proj: ProjectState) -> dict[int, PageCausalBeat]:
        active = parsed_beats if parsed_beats is not None else list(proj.page_beats or [])
        return {pb.page_number: pb for pb in active}

    if dry_run:
        project = project_store.get_project(clean_slug)
        beats_by_page = _resolve_page_beat_map(project)
        can_reuse_p1 = _page_one_is_reusable(project, replace_existing_empty)
        cast_known = set(project.cast.keys())
        cast_name_to_id: dict[str, str] = {}
        for cid, member in project.cast.items():
            cast_name_to_id[cid.lower()] = cid
            if member.name and member.name.strip():
                cast_name_to_id[member.name.strip().lower()] = cid
                cast_name_to_id.setdefault(member.name.strip().split()[0].lower(), cid)
        next_page_num = max([p.page_number for p in project.pages] + [0]) + 1
        reused_p1 = False
        preview_pages: list[dict[str, Any]] = []
        storyboard_warnings: list[str] = []
        total_slots_preview = 0
        silent_slots_preview = 0
        for item in planned:
            if not reused_p1 and can_reuse_p1:
                reused_p1 = True
                page_num = project.pages[0].page_number
            else:
                page_num = next_page_num
                next_page_num += 1
            pb = beats_by_page.get(page_num)
            scene_hdr = item["title"]
            if pb and pb.scene_location and re.fullmatch(r"Scene \d+", scene_hdr):
                scene_hdr = pb.scene_location
            # Validate every beat against the exact Slot Pydantic schema in dry-run too
            for s_idx, sid in enumerate(item["slot_ids"]):
                total_slots_preview += 1
                if s_idx < len(item["beats"]):
                    slot_preview = _build_slot_for_beat(
                        slot_id=sid,
                        page_number=page_num,
                        beat=item["beats"][s_idx],
                        scene_loc=item["location_id"],
                        cast_ids_known=cast_known,
                        cast_name_to_id=cast_name_to_id,
                        template_id=item["template_id"],
                        slot_beat=(pb.slot_beats.get(sid) if pb else None),
                        max_balloons_override=max_balloons_per_slot,
                        warnings_out=storyboard_warnings,
                    )
                    if not slot_preview.balloons and not slot_preview.captions:
                        silent_slots_preview += 1
                else:
                    silent_slots_preview += 1
            preview_pages.append(
                {
                    "page_number": page_num,
                    "template_id": item["template_id"],
                    "scene_header": scene_hdr,
                    "slot_count": len(item["beats"]),
                    "template_slot_capacity": item["slot_count"],
                    "beats": item["beats"],
                }
            )
        if total_slots_preview >= 6 and (silent_slots_preview / float(total_slots_preview)) < 0.25:
            storyboard_warnings.append(
                f"Low silent-beat breathing room ({silent_slots_preview}/{total_slots_preview} silent slots); "
                "mark pure action/reaction beats silent=true or run Writers' Room Pass 2."
            )
        return {
            "ok": True,
            "slug": clean_slug,
            "dry_run": True,
            "pages_storyboarded": len(preview_pages),
            "pages": preview_pages,
            "storyboard_warnings": storyboard_warnings,
            "honored_story_spine": bool(parsed_spine or project.story_spine),
            "honored_page_beats": len(beats_by_page),
            "silent_slot_count": silent_slots_preview,
        }

    with project_store.get_lock(clean_slug):
        project = project_store.get_project(clean_slug)
        applied_style: str | None = None
        if style_preset and str(style_preset).strip():
            applied_style = _apply_style_preset_to_project(project, str(style_preset).strip())
        if parsed_spine is not None:
            project.story_spine = parsed_spine
        if parsed_beats is not None:
            project.page_beats = list(parsed_beats)

        beats_by_page = _resolve_page_beat_map(project)
        can_reuse_p1 = _page_one_is_reusable(project, replace_existing_empty)

        cast_known = set(project.cast.keys())
        cast_name_to_id: dict[str, str] = {}
        for cid, member in project.cast.items():
            cast_name_to_id[cid.lower()] = cid
            if member.name and member.name.strip():
                cast_name_to_id[member.name.strip().lower()] = cid
                first_tok = member.name.strip().split()[0].lower()
                cast_name_to_id.setdefault(first_tok, cid)
        next_page_num = max([p.page_number for p in project.pages] + [0]) + 1
        reused_p1 = False
        created_summary: list[dict[str, Any]] = []
        storyboard_warnings: list[str] = []
        total_slots_created = 0
        silent_slots_created = 0

        for item in planned:
            tpl_id = item["template_id"]
            scene_title = item["title"]
            scene_loc = item["location_id"]
            tpl_slot_ids: list[str] = item["slot_ids"]
            beats: list[dict[str, Any]] = item["beats"]

            if not reused_p1 and can_reuse_p1:
                reused_p1 = True
                target_page = project.pages[0]
                page_num = target_page.page_number
                target_page.template_id = tpl_id
            else:
                page_num = next_page_num
                next_page_num += 1
                target_page = Page(
                    page_number=page_num,
                    template_id=tpl_id,
                    scene_header=scene_title,
                )
                project.pages.append(target_page)

            pb = beats_by_page.get(page_num)
            if pb and pb.scene_location and re.fullmatch(r"Scene \d+", scene_title):
                scene_title = pb.scene_location
            target_page.scene_header = scene_title

            new_slots: dict[str, Slot] = {}
            any_cross_gutter = False
            for s_idx, sid in enumerate(tpl_slot_ids):
                total_slots_created += 1
                if s_idx < len(beats):
                    sb = pb.slot_beats.get(sid) if pb else None
                    slot_obj = _build_slot_for_beat(
                        slot_id=sid,
                        page_number=page_num,
                        beat=beats[s_idx],
                        scene_loc=scene_loc,
                        cast_ids_known=cast_known,
                        cast_name_to_id=cast_name_to_id,
                        template_id=tpl_id,
                        slot_beat=sb,
                        max_balloons_override=max_balloons_per_slot,
                        warnings_out=storyboard_warnings,
                    )
                    if sb and sb.cross_gutter_lettering:
                        any_cross_gutter = True
                    new_slots[sid] = slot_obj
                else:
                    new_slots[sid] = Slot(slot_id=sid, panel_id=f"p{page_num}_{sid}")
                if not new_slots[sid].balloons and not new_slots[sid].captions:
                    silent_slots_created += 1

            target_page.slots = new_slots
            if any_cross_gutter:
                target_page.dynamic_gutter_crossing = True
            target_page.composite_path = None
            target_page.critic_report = None

            created_summary.append(
                {
                    "page_number": page_num,
                    "template_id": tpl_id,
                    "scene_header": scene_title,
                    "slot_count": len(beats),
                }
            )

        if total_slots_created >= 6 and (silent_slots_created / float(total_slots_created)) < 0.25:
            storyboard_warnings.append(
                f"Low silent-beat breathing room ({silent_slots_created}/{total_slots_created} silent slots); "
                "mark pure action/reaction beats silent=true or run Writers' Room Pass 2."
            )

        saved = project_store.save_project(project)

    return {
        "ok": True,
        "slug": clean_slug,
        "dry_run": False,
        "applied_style_preset": applied_style,
        "pages_storyboarded": len(created_summary),
        "pages": created_summary,
        "storyboard_warnings": storyboard_warnings,
        "honored_story_spine": bool(saved.story_spine),
        "honored_page_beats": len(beats_by_page),
        "silent_slot_count": silent_slots_created,
        "project": saved.model_dump(mode="json"),
    }

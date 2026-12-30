"""Post-composite page-level critic (R2): face collisions, bounds, reading flow, SFX & spread consistency."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from panelpress.adapters.tiiny import TiinyBusyError, is_qwen4_model_id, is_tiiny_art_mode_active
from panelpress.adapters.writer import _encode_image_to_b64_and_data_url, extract_json_object
from panelpress.models import (
    Page,
    PageCriticIssue,
    PageCriticReport,
    ProjectState,
    Slot,
)
from panelpress.project_store import resolve_safe_repo_path
from panelpress.sfx_lexicon import (
    SFX_MOOD_BLACKLIST,
    is_canonical_sfx,
    normalize_sfx_text,
    suggest_canonical_sfx,
)
from panelpress.templates_meta import (
    KOMA_TEMPLATES,
    PAGE_H,
    PAGE_W,
    is_cover_page,
    is_hidden_cover_inset_slot,
    resolve_template_id,
)
from panelpress.waivers import CRITIC_CODE_CATEGORY, apply_critic_waivers

_PAGE_TRIM_BOUNDS: tuple[float, float, float, float] = (
    6.0,
    6.0,
    float(PAGE_W - 6),
    float(PAGE_H - 6),
)
_INTERIOR_SAFE_BOUNDS: tuple[float, float, float, float] = (
    6.0,
    58.0,
    float(PAGE_W - 6),
    float(PAGE_H - 6),
)
_SLOT_CLIP_TOLERANCE_PX = 2.0
_CAPTION_SPEAKERS = frozenset({"caption", "narrator", "system"})
_NON_VLM_QA_MODES = frozenset(
    {
        "",
        "deterministic_local",
        "local_fallback_offline",
        "local_fallback_no_vlm_model",
        "local_fallback_after_vlm_error",
        "deferred_tiiny_art_mode",
    }
)


def _get_active_render(slot: Slot) -> Any | None:
    if not slot.renders:
        return None
    if slot.active_render_id:
        match = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            None,
        )
        if match is not None:
            return match
    return slot.renders[-1]


def _is_vlm_audited_qa(qa: Any) -> bool:
    if qa is None:
        return False
    vmode = str(getattr(qa, "vlm_mode", "") or "").strip().lower()
    if vmode in _NON_VLM_QA_MODES:
        return False
    if vmode in {
        "vision_critic",
        "tiiny_vlm",
        "lmstudio_vlm",
        "mlx_vlm",
        "ollama_vlm",
        "openai_compat_vlm",
        "openrouter_vlm",
        "vlm_hybrid",
    }:
        return True
    return bool(str(getattr(qa, "vlm_model", "") or "").strip())


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return float((ix1 - ix0) * (iy1 - iy0))


def _rect_area(r: tuple[float, float, float, float]) -> float:
    return max(1.0, float(max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])))


def _to_canvas_bbox(
    norm_rect: list[Any] | tuple[Any, ...],
    slot_bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    if not isinstance(norm_rect, (list, tuple)) or len(norm_rect) != 4:
        return None
    try:
        nx0, ny0, nx1, ny1 = (float(norm_rect[0]), float(norm_rect[1]), float(norm_rect[2]), float(norm_rect[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (nx0, ny0, nx1, ny1)):
        return None
    sx0, sy0, sx1, sy1 = slot_bbox
    sw = max(1.0, sx1 - sx0)
    sh = max(1.0, sy1 - sy0)
    # Handle pixel-space fallback cleanly if coordinates exceed normalized range
    if max(abs(nx0), abs(ny0), abs(nx1), abs(ny1)) > 1.5:
        return (sx0 + nx0, sy0 + ny0, sx0 + nx1, sy0 + ny1)
    return (
        sx0 + nx0 * sw,
        sy0 + ny0 * sh,
        sx0 + nx1 * sw,
        sy0 + ny1 * sh,
    )


def _coerce_bbox4(raw: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _expand_box_about_center(
    box: tuple[float, float, float, float],
    scale: float,
) -> tuple[float, float, float, float]:
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    hw = max(1.0, (box[2] - box[0]) * 0.5 * scale)
    hh = max(1.0, (box[3] - box[1]) * 0.5 * scale)
    return (cx - hw, cy - hh, cx + hw, cy + hh)


def _point_outside_bounds(
    pt: tuple[float, float],
    bounds: tuple[float, float, float, float],
    tol: float = 0.0,
) -> bool:
    return (
        pt[0] < bounds[0] - tol
        or pt[1] < bounds[1] - tol
        or pt[0] > bounds[2] + tol
        or pt[1] > bounds[3] + tol
    )


def _box_outside_bounds(
    box: tuple[float, float, float, float],
    bounds: tuple[float, float, float, float],
    tol: float = 0.0,
) -> bool:
    return (
        box[0] < bounds[0] - tol
        or box[1] < bounds[1] - tol
        or box[2] > bounds[2] + tol
        or box[3] > bounds[3] + tol
    )


def _resolve_active_render_path(
    slot: Slot,
    project_dir: Path | None,
) -> Path | None:
    if not slot.renders:
        return None
    active = None
    if slot.active_render_id:
        active = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            None,
        )
    if active is None:
        active = slot.renders[-1]
    rel = str(active.image_path or "").strip()
    if not rel:
        return None
    if project_dir is not None:
        safe = resolve_safe_repo_path(rel, project_dir)
        return safe if (safe is not None and safe.is_file()) else None
    cand = Path(rel)
    return cand if cand.is_file() else None


def _lighting_scene_bucket(slot: Slot, project: ProjectState | None) -> str:
    loc_id = str(slot.location_id or "").strip()
    if not loc_id:
        return "__default_scene__"
    if project is not None and loc_id in project.locations:
        mood = str(project.locations[loc_id].lighting_mood or "").strip().lower()
        if mood:
            return f"mood:{mood}"
    return f"loc:{loc_id}"


_DEFAULT_PATCH_NORM: tuple[float, float, float, float] = (0.22, 0.12, 0.78, 0.72)


def character_patch_norm(slot: Slot) -> tuple[float, float, float, float]:
    """Normalized (x0, y0, x1, y1) face/upper-torso patch for ``slot``'s active render.

    Uses ``qa_report.face_bbox`` (or the first detected face) when known, otherwise the
    centered portrait zone.
    """
    patch_norm = _DEFAULT_PATCH_NORM
    active = None
    if slot.active_render_id:
        active = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            None,
        )
    if active is None and slot.renders:
        active = slot.renders[-1]
    if active is not None and active.qa_report is not None:
        fb = active.qa_report.face_bbox or (
            active.qa_report.all_face_bboxes[0]
            if active.qa_report.all_face_bboxes
            else None
        )
        if fb is not None:
            patch_norm = (
                max(0.0, float(fb[0]) - 0.10),
                max(0.0, float(fb[1]) - 0.06),
                min(1.0, float(fb[2]) + 0.10),
                min(1.0, float(fb[3]) + 0.45),
            )
    return patch_norm


def patch_pixel_box(
    size: tuple[int, int],
    patch_norm: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Pixel crop box for a normalized patch on an image of ``size`` (w, h)."""
    w, h = size
    px0 = max(0, min(w - 4, int(round(patch_norm[0] * w))))
    py0 = max(0, min(h - 4, int(round(patch_norm[1] * h))))
    px1 = max(px0 + 4, min(w, int(round(patch_norm[2] * w))))
    py1 = max(py0 + 4, min(h, int(round(patch_norm[3] * h))))
    return (px0, py0, px1, py1)


def patch_stats_from_rgb(
    rgb: Image.Image,
    patch_norm: tuple[float, float, float, float],
) -> dict[str, Any] | None:
    """Critic patch stats (mean_rgb / mean_luma / mean_sat / hue_angle) for an in-memory RGB image."""
    try:
        w, h = rgb.size
        if w < 16 or h < 16:
            return None
        crop = rgb.crop(patch_pixel_box((w, h), patch_norm))
        try:
            arr = np.asarray(crop, dtype=np.float32)
            hsv = np.asarray(crop.convert("HSV"), dtype=np.float32)
        finally:
            crop.close()
    except Exception:
        return None
    return _stats_from_patch_arrays(arr, hsv)


def _extract_character_patch_stats(
    img_path: Path,
    slot: Slot,
) -> dict[str, Any] | None:
    try:
        with Image.open(img_path) as raw_im:
            rgb = raw_im.convert("RGB")
            return patch_stats_from_rgb(rgb, character_patch_norm(slot))
    except Exception:
        return None


def _stats_from_patch_arrays(arr: Any, hsv: Any) -> dict[str, Any]:
    mean_rgb = arr.mean(axis=(0, 1))
    luma = 0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2]
    sat = hsv[:, :, 1] / 255.0
    mean_sat = float(np.mean(sat))
    hue_rad = (hsv[:, :, 0] / 255.0) * (2.0 * math.pi)
    weights = np.maximum(sat, 0.05)
    cos_mean = float(np.sum(np.cos(hue_rad) * weights) / np.sum(weights))
    sin_mean = float(np.sum(np.sin(hue_rad) * weights) / np.sum(weights))
    hue_angle = math.atan2(sin_mean, cos_mean)
    return {
        "mean_rgb": (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])),
        "mean_luma": float(luma),
        "mean_sat": mean_sat,
        "hue_angle": hue_angle,
    }


def _circular_hue_diff_deg(a_rad: float, b_rad: float) -> float:
    diff = abs(a_rad - b_rad) % (2.0 * math.pi)
    if diff > math.pi:
        diff = 2.0 * math.pi - diff
    return math.degrees(diff)


def scene_drift_metrics(
    stats_list: list[dict[str, Any]],
    is_bw_manga: bool,
) -> dict[str, Any]:
    """Cross-panel tone drift metrics + the critic's ``diverged`` predicate for one scene group.

    ``stats_list`` holds ``_extract_character_patch_stats`` dicts. Groups with fewer than two
    members cannot diverge. This is the single source of truth shared by
    ``audit_composited_page`` and the scene tone matcher.
    """
    if len(stats_list) < 2:
        return {"luma_spread": 0.0, "rgb_spread": 0.0, "max_hue_diff": 0.0, "diverged": False}
    lumas = [s["mean_luma"] for s in stats_list]
    rgbs = [s["mean_rgb"] for s in stats_list]
    sats = [s["mean_sat"] for s in stats_list]
    hues = [s["hue_angle"] for s in stats_list]

    luma_spread = max(lumas) - min(lumas)
    rgb_spread = max(
        max(rgb[ch] for rgb in rgbs) - min(rgb[ch] for rgb in rgbs)
        for ch in range(3)
    )
    max_hue_diff = 0.0
    for i_h in range(len(hues)):
        for j_h in range(i_h + 1, len(hues)):
            max_hue_diff = max(max_hue_diff, _circular_hue_diff_deg(hues[i_h], hues[j_h]))

    tripped = _scene_drift_tripped(luma_spread, rgb_spread, max_hue_diff, min(sats), is_bw_manga)
    return {
        "luma_spread": luma_spread,
        "rgb_spread": rgb_spread,
        "max_hue_diff": max_hue_diff,
        "diverged": bool(tripped),
    }


# Cross-panel drift thresholds (single source of truth for ``scene_drift_metrics``).
DRIFT_LUMA_SPREAD_BW = 95.0
DRIFT_LUMA_SPREAD = 90.0
DRIFT_RGB_SPREAD = 85.0
DRIFT_HUE_MIN_SAT = 0.20
DRIFT_HUE_DIFF_DEG = 95.0
DRIFT_HUE_RGB_SPREAD = 55.0


def _scene_drift_tripped(
    luma_spread: float,
    rgb_spread: float,
    max_hue_diff: float,
    min_sat: float,
    is_bw_manga: bool,
) -> list[str]:
    if is_bw_manga:
        return ["luma"] if luma_spread > DRIFT_LUMA_SPREAD_BW else []
    tripped: list[str] = []
    if luma_spread > DRIFT_LUMA_SPREAD:
        tripped.append("luma")
    if rgb_spread > DRIFT_RGB_SPREAD:
        tripped.append("rgb")
    if min_sat > DRIFT_HUE_MIN_SAT and max_hue_diff > DRIFT_HUE_DIFF_DEG and rgb_spread > DRIFT_HUE_RGB_SPREAD:
        tripped.append("hue")
    return tripped


def scene_drift_tripped(stats_list: list[dict[str, Any]], is_bw_manga: bool) -> list[str]:
    """Which ``scene_drift_metrics`` rules trip for this group: any of ``luma``, ``rgb``, ``hue``.

    ``diverged`` is exactly ``bool(scene_drift_tripped(...))``. ``hue`` means saturated panels
    whose dominant hues are far apart with a meaningful rgb spread (a lighting/colour clash).
    """
    if len(stats_list) < 2:
        return []
    m = scene_drift_metrics(stats_list, is_bw_manga)
    min_sat = min(s["mean_sat"] for s in stats_list)
    return _scene_drift_tripped(m["luma_spread"], m["rgb_spread"], m["max_hue_diff"], min_sat, is_bw_manga)


def collect_scene_groups(
    spread_pages: list[Page],
    project: ProjectState | None,
    project_dir: Path | None,
) -> list[dict[str, Any]]:
    """Group character panels the way the cross-panel critic does.

    Returns ``[{"character_id", "bucket", "items": [(page_number, slot, img_path, stats)]}]`` in
    critic order (character, then scene bucket); only groups with >= 2 measurable members.
    Blueprint-grid renders, environment panels and cast-less panels are skipped exactly as the
    critic skips them.
    """
    char_entries: dict[str, list[tuple[int, Slot, Path]]] = {}
    for spg in spread_pages:
        for sid_sp, slot_obj in spg.slots.items():
            if is_hidden_cover_inset_slot(spg, sid_sp):
                continue
            if slot_obj.panel_type == "environment" or not slot_obj.character_profile_ids:
                continue
            active_ren = _get_active_render(slot_obj)
            if active_ren is None or active_ren.model == "blueprint-grid-v1":
                continue
            img_path = _resolve_active_render_path(slot_obj, project_dir)
            if img_path is None:
                continue
            for cid in slot_obj.character_profile_ids:
                clean_cid = str(cid or "").strip()
                if clean_cid:
                    char_entries.setdefault(clean_cid, []).append((spg.page_number, slot_obj, img_path))

    groups: list[dict[str, Any]] = []
    for cid, entries in char_entries.items():
        if len(entries) < 2:
            continue
        by_scene: dict[str, list[tuple[int, Slot, Path, dict[str, Any]]]] = {}
        for pnum, slot_obj, img_path in entries:
            stats = _extract_character_patch_stats(img_path, slot_obj)
            if stats is None:
                continue
            bucket = _lighting_scene_bucket(slot_obj, project)
            by_scene.setdefault(bucket, []).append((pnum, slot_obj, img_path, stats))
        for bucket, scene_items in by_scene.items():
            if len(scene_items) < 2:
                continue
            groups.append({"character_id": cid, "bucket": bucket, "items": scene_items})
    return groups


def _run_vlm_spread_critic(
    *,
    page: Page,
    page_image_path: Path,
    adjacent_page: Page | None,
    project_dir: Path | None,
    config_manager: Any,
    engine_registry: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        from panelpress.qa_service import _discover_vlm_candidates
    except Exception:
        return None, None

    try:
        candidates, _, status_mode = _discover_vlm_candidates(
            config_manager,
            engine_registry,
        )
    except Exception:
        return None, None

    if status_mode != "ok" or not candidates:
        return None, None

    tpl_id = resolve_template_id(page.template_id)
    tpl_meta = KOMA_TEMPLATES.get(tpl_id, {})
    target_is_cover = bool(tpl_meta.get("is_cover", False))
    cover_role = tpl_meta.get("cover_role")
    adj_is_cover = adjacent_page is not None and is_cover_page(adjacent_page)

    attached: list[Path] = [page_image_path]
    if (
        not target_is_cover
        and not adj_is_cover
        and adjacent_page is not None
        and adjacent_page.composite_path
        and project_dir is not None
    ):
        adj_path = resolve_safe_repo_path(adjacent_page.composite_path, project_dir)
        if adj_path is not None and adj_path.is_file():
            attached.append(adj_path)

    if target_is_cover:
        cover_label = "BACK COVER DOSSIER" if cover_role == "back" else "FRONT COVER"
        sys_prompt = (
            f"You are a fast Post-Composite Comic Cover Critic inspecting a Tankobon {cover_label}. "
            "Covers intentionally include publication masthead typography, issue badges, credits, or "
            "back-cover synopsis/dossier cards and ISBN barcode — do NOT flag those compositor-rendered "
            "cover elements as speech balloons, missing dialogue, or baked text defects. "
            "Inspect ONLY for genuine visual flaws: unintended garbled text inside the artwork itself, "
            "clipped or obscured main character faces behind the masthead, or severe framing/art errors. "
            "Respond ONLY with JSON: "
            '{"cross_panel_consistency_ok": bool, "notes": str, "issues": [{"code": str, "slot_id": str | null, "message": str}]}'
        )
        slot_list_str = ", ".join(
            sorted(sid for sid in page.slots.keys() if not is_hidden_cover_inset_slot(page, sid))
        )
        user_text = (
            f"Image 1 is TARGET {cover_label} (Page {page.page_number}, template={page.template_id}, "
            f"active_slots=[{slot_list_str}]). Verify cover art framing, masthead/dossier readability, "
            "and absence of garbled in-art text."
        )
    else:
        sys_prompt = (
            "You are a fast Post-Composite Comic Page Critic. Inspect ONLY Image 1 (the TARGET PAGE) "
            "for overlapping speech balloons on character eyes/faces, clipped balloon tails/starbursts, "
            "clipped SFX, and reading flow. Intentional cross-gutter speech balloons and recessed-frame "
            "foreground character pop-outs are valid comic craft when faces and page trim stay clear. "
            "If Image 2 (an ADJACENT REFERENCE PAGE) is attached, use Image 2 EXCLUSIVELY to verify "
            "cross-page character continuity (hair/costume/species); NEVER report layout, balloon, "
            "caption, or SFX issues from Image 2 as defects of Image 1. Do NOT penalize intentional "
            "dramatic lighting contrast (e.g. warm amber firelight vs. cool cyan moonlight or chiaroscuro "
            "rim-lighting) as character-model drift when hair, face, and costume design remain consistent. "
            "Respond ONLY with JSON: "
            '{"cross_panel_consistency_ok": bool, "notes": str, "issues": [{"code": str, "slot_id": str | null, "message": str}]}'
        )
        slot_list_str = ", ".join(sorted(page.slots.keys()))
        user_text = (
            f"Image 1 is TARGET PAGE {page.page_number} (template={page.template_id}, slots=[{slot_list_str}])."
            + (
                f" Image 2 is ADJACENT REFERENCE PAGE {adjacent_page.page_number} (continuity reference ONLY — do NOT flag Image 2's layout/lettering)."
                if len(attached) > 1 and adjacent_page is not None
                else ""
            )
            + f" Report ONLY issues present on TARGET PAGE {page.page_number}."
        )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for idx_img, img_p in enumerate(attached):
        if idx_img == 0:
            user_content.append(
                {
                    "type": "text",
                    "text": f"[Image 1: TARGET PAGE {page.page_number} — audit this page]",
                }
            )
        elif adjacent_page is not None:
            user_content.append(
                {
                    "type": "text",
                    "text": (
                        f"[Image 2: ADJACENT REFERENCE PAGE {adjacent_page.page_number} "
                        "— continuity reference ONLY]"
                    ),
                }
            )
        _, data_url = _encode_image_to_b64_and_data_url(img_p)
        user_content.append({"type": "image_url", "image_url": {"url": data_url}})

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    def _parse_spread_critic_json(raw_text: str) -> dict[str, Any] | None:
        parsed = extract_json_object(raw_text)
        if not isinstance(parsed, dict) or not any(
            k in parsed for k in ("cross_panel_consistency_ok", "issues", "notes")
        ):
            return None
        return parsed

    return run_vlm_chat_over_candidates(
        candidates,
        engine_registry,
        messages,
        parse=_parse_spread_critic_json,
        max_tokens=768,
        max_tokens_qwen4_tiiny=2048,
    )


def run_vlm_chat_over_candidates(
    candidates: list[tuple[Any, str]],
    engine_registry: Any,
    messages: list[dict[str, Any]],
    *,
    parse: Callable[[str], Any],
    max_tokens: int,
    max_tokens_qwen4_tiiny: int,
    temperature: float = 0.1,
    errors: list[str] | None = None,
) -> tuple[Any | None, str | None]:
    """Chat with the first VLM candidate that answers and whose reply ``parse`` accepts.

    Shared by the Page Critic spread check and ``ask_vlm_about_image``. Candidates come from
    ``qa_service._discover_vlm_candidates`` (enabled, online, vision-capable writer engines), so
    engine selection, adapter lookup, ``json_mode`` and Tiiny art-mode handling are identical
    for every caller. ``parse`` runs inside the per-candidate ``try`` so a reply it rejects falls
    through to the next candidate. Returns ``(parsed, used_model)`` or ``(None, None)`` when no
    candidate produced a usable reply; ``errors`` (optional) collects ``engine_id: ErrorType``
    breadcrumbs (never exception text) for callers that surface a diagnostic.
    """
    for eng, model_id in candidates:
        if eng.adapter == "tiiny_ai" and is_tiiny_art_mode_active():
            if errors is not None:
                errors.append(f"{eng.id}: tiiny_art_mode_busy")
            continue
        adapter = engine_registry.get_writer_adapter(eng.adapter)
        if adapter is None:
            continue
        try:
            qwen4_tiiny = eng.adapter == "tiiny_ai" and is_qwen4_model_id(model_id)
            chat_kwargs: dict[str, Any] = {
                "model": model_id,
                "temperature": temperature,
                "max_tokens": max_tokens_qwen4_tiiny if qwen4_tiiny else max_tokens,
                "priority": "interactive",
                "json_mode": (eng.adapter in {"ollama", "openai_compat", "openrouter", "mlx_local"}),
            }
            if qwen4_tiiny:
                chat_kwargs["reasoning_effort"] = "low"
            else:
                chat_kwargs["enable_thinking"] = False
            reply = adapter.chat(eng, messages, **chat_kwargs)
            raw_text = str(reply.get("content") or reply.get("raw_content") or "")
            parsed = parse(raw_text)
            if parsed is None:
                continue
            used_model = str(reply.get("model") or model_id)
            return parsed, used_model
        except TiinyBusyError:
            if errors is not None:
                errors.append(f"{eng.id}: TiinyBusyError")
            continue
        except Exception as exc:
            if errors is not None:
                errors.append(f"{eng.id}: {type(exc).__name__}")
            continue
    return None, None


def audit_composited_page(
    page: Page,
    page_image_path: Path,
    meta_out: dict[str, Any],
    *,
    adjacent_page: Page | None = None,
    project: ProjectState | None = None,
    project_dir: Path | None = None,
    config_manager: Any | None = None,
    engine_registry: Any | None = None,
    use_vlm: bool = True,
) -> PageCriticReport:
    """
    Run fast post-composite page-level QA checks across:
      1. Balloon/face & eye-band collisions (`balloon_face_ok`)
      2. Balloon/starburst & tail containment inside slot + trim bounds (`tail_starburst_bounds_ok`)
      3. Multi-balloon reading order flow (`reading_order_ok`)
      4. SFX canonical spelling & mood-blacklist validation (`sfx_spelling_ok`)
      5. Cross-panel character consistency across page/spread (`cross_panel_consistency_ok`)
    """
    page_img_path = Path(page_image_path)
    meta = dict(meta_out or {})
    raw_tpl = str(meta.get("template_id") or page.template_id)
    tpl_id = resolve_template_id(raw_tpl)
    tpl_meta = KOMA_TEMPLATES[tpl_id]
    is_cover = bool(
        getattr(page, "is_cover", False)
        or meta.get("is_cover", False)
        or tpl_meta.get("is_cover", False)
    )
    slot_bbox_map: dict[str, tuple[float, float, float, float]] = {
        str(s["slot_id"]): (
            float(s["bbox"][0]),
            float(s["bbox"][1]),
            float(s["bbox"][2]),
            float(s["bbox"][3]),
        )
        for s in tpl_meta["slots"]
    }

    reading_direction = str(
        (project.reading_direction if project is not None else None)
        or meta.get("reading_direction")
        or "ltr"
    ).strip().lower()
    is_bw_manga = (
        str(
            (project.render_mode if project is not None else None)
            or meta.get("render_mode")
            or "color"
        ).strip().lower()
        == "bw_manga"
    )

    issues: list[PageCriticIssue] = []
    balloon_face_ok = True
    tail_starburst_bounds_ok = True
    reading_order_ok = True
    sfx_spelling_ok = True
    cross_panel_consistency_ok = True

    panel_lettering: list[dict[str, Any]] = [
        entry for entry in (meta.get("panel_lettering") or []) if isinstance(entry, dict)
    ]
    trim_bounds = _PAGE_TRIM_BOUNDS if is_cover else _INTERIOR_SAFE_BOUNDS

    # Pre-collect face & eye canvas boxes across all panels so cross-gutter balloons/SFX
    # are verified against BOTH home and neighbor panels' faces/eyes.
    panel_faces_by_idx: list[list[tuple[float, float, float, float]]] = []
    panel_eyes_by_idx: list[list[tuple[float, float, float, float]]] = []
    for entry in panel_lettering:
        sid_e = str(entry.get("slot_id") or "").strip()
        sbox_e = slot_bbox_map.get(sid_e)
        faces_e: list[tuple[float, float, float, float]] = []
        eyes_e: list[tuple[float, float, float, float]] = []
        if sbox_e is not None:
            raw_faces = list(
                entry.get("detected_face_bboxes")
                or entry.get("detected_all_face_bboxes")
                or ([] if entry.get("detected_face_bbox") is None else [entry.get("detected_face_bbox")])
            )
            for rf in raw_faces:
                cb = _to_canvas_bbox(rf, sbox_e)
                if cb is not None:
                    faces_e.append(cb)

            raw_eyes = list(
                entry.get("detected_eye_band_bboxes")
                or entry.get("detected_all_eye_band_bboxes")
                or ([] if entry.get("detected_eye_band_bbox") is None else [entry.get("detected_eye_band_bbox")])
            )
            for re_box in raw_eyes:
                cb = _to_canvas_bbox(re_box, sbox_e)
                if cb is not None:
                    eyes_e.append(cb)
        panel_faces_by_idx.append(faces_e)
        panel_eyes_by_idx.append(eyes_e)

    # ------------------------------------------------------------------
    # Checks 1, 2, 3, and 4 (per-slot lettering geometry & SFX)
    # ------------------------------------------------------------------
    seen_sfx_keys: set[tuple[str, str]] = set()

    for entry_idx, entry in enumerate(panel_lettering):
        sid = str(entry.get("slot_id") or "").strip()
        slot_bbox = slot_bbox_map.get(sid)
        slot_obj = page.slots.get(sid) if sid in page.slots else None

        face_canvases = panel_faces_by_idx[entry_idx]
        eye_canvases = panel_eyes_by_idx[entry_idx]

        resolved_balloons = [
            b for b in (entry.get("resolved_balloons") or []) if isinstance(b, dict)
        ]
        slot_speech_styles = (
            [str(b.style or "speech").strip().lower() for b in slot_obj.balloons]
            if slot_obj is not None
            else []
        )

        speech_balloons_for_order: list[tuple[dict[str, Any], tuple[float, float, float, float]]] = []
        speech_style_idx = 0

        for idx_b, bal in enumerate(resolved_balloons):
            speaker = str(bal.get("speaker") or "").strip()
            is_caption = speaker.lower() in _CAPTION_SPEAKERS
            cbox = _coerce_bbox4(bal.get("canvas_bbox"))
            if cbox is None:
                continue

            bstyle = str(bal.get("style") or "").strip().lower()
            if not bstyle and not is_caption and speech_style_idx < len(slot_speech_styles):
                bstyle = slot_speech_styles[speech_style_idx]
            if not bstyle:
                bstyle = "speech"
            if not is_caption:
                speech_style_idx += 1
                speech_balloons_for_order.append((bal, cbox))

            intentional_cross_gutter = bool(bal.get("crossed_gutter", False))

            # Check 1: Balloon vs face & eye-band collisions (include neighbor faces when crossed_gutter=True)
            check_eyes = list(eye_canvases)
            check_faces = list(face_canvases)
            if intentional_cross_gutter:
                for other_idx in range(len(panel_lettering)):
                    if other_idx != entry_idx:
                        check_eyes.extend(panel_eyes_by_idx[other_idx])
                        check_faces.extend(panel_faces_by_idx[other_idx])

            max_eye_overlap = 0.0
            for eye_c in check_eyes:
                frac = _rect_intersection_area(cbox, eye_c) / _rect_area(eye_c)
                if frac > max_eye_overlap:
                    max_eye_overlap = frac

            max_face_overlap = 0.0
            for face_c in check_faces:
                frac = _rect_intersection_area(cbox, face_c) / _rect_area(face_c)
                if frac > max_face_overlap:
                    max_face_overlap = frac

            if max_eye_overlap > 0.02 or max_face_overlap > 0.15:
                balloon_face_ok = False
                issues.append(
                    PageCriticIssue(
                        code="balloon_face_collision",
                        severity="error",
                        slot_id=sid or None,
                        message=(
                            f"Balloon {idx_b + 1} in {sid or 'slot'} overlaps face/eye region "
                            f"(eye={max_eye_overlap:.2%}, face={max_face_overlap:.2%})."
                        ),
                        details={
                            "balloon_index": idx_b,
                            "speaker": speaker,
                            "crossed_gutter": intentional_cross_gutter,
                            "eye_overlap_ratio": round(max_eye_overlap, 4),
                            "face_overlap_ratio": round(max_face_overlap, 4),
                            "canvas_bbox": [round(v, 1) for v in cbox],
                        },
                    )
                )

            # Check 2: Starburst / balloon & tail bounds
            eff_box = _expand_box_about_center(cbox, 1.03) if bstyle == "shout" else cbox
            outside_trim = _box_outside_bounds(eff_box, trim_bounds, tol=0.0)
            outside_slot = (
                (not is_cover)
                and (not intentional_cross_gutter)
                and (slot_bbox is not None)
                and _box_outside_bounds(eff_box, slot_bbox, tol=_SLOT_CLIP_TOLERANCE_PX)
            )
            if outside_trim or outside_slot:
                tail_starburst_bounds_ok = False
                issues.append(
                    PageCriticIssue(
                        code="clipped_balloon_or_starburst",
                        severity="error",
                        slot_id=sid or None,
                        message=(
                            f"{'Shout starburst' if bstyle == 'shout' else 'Balloon'} {idx_b + 1} in "
                            f"{sid or 'slot'} extends beyond {'page trim' if outside_trim else 'slot'} bounds."
                        ),
                        details={
                            "balloon_index": idx_b,
                            "style": bstyle,
                            "outside_trim": outside_trim,
                            "outside_slot": outside_slot,
                            "checked_bbox": [round(v, 1) for v in eff_box],
                        },
                    )
                )

            draw_tail = bool(bal.get("draw_tail", True)) and not is_caption
            raw_tail = bal.get("tail_target_canvas")
            if draw_tail and isinstance(raw_tail, (list, tuple)) and len(raw_tail) == 2:
                try:
                    tpt = (float(raw_tail[0]), float(raw_tail[1]))
                except (TypeError, ValueError):
                    tpt = None
                if tpt is not None and all(math.isfinite(v) for v in tpt):
                    tail_outside_trim = _point_outside_bounds(tpt, trim_bounds, tol=0.0)
                    tail_outside_slot = (
                        (not is_cover)
                        and (not intentional_cross_gutter)
                        and (slot_bbox is not None)
                        and _point_outside_bounds(tpt, slot_bbox, tol=_SLOT_CLIP_TOLERANCE_PX)
                    )
                    if tail_outside_trim or tail_outside_slot:
                        tail_starburst_bounds_ok = False
                        issues.append(
                            PageCriticIssue(
                                code="clipped_tail",
                                severity="warning",
                                slot_id=sid or None,
                                message=(
                                    f"Balloon {idx_b + 1} tail target in {sid or 'slot'} falls outside "
                                    f"{'page trim' if tail_outside_trim else 'slot'} bounds."
                                ),
                                details={
                                    "balloon_index": idx_b,
                                    "tail_target_canvas": [round(tpt[0], 1), round(tpt[1], 1)],
                                    "outside_trim": tail_outside_trim,
                                    "outside_slot": tail_outside_slot,
                                },
                            )
                        )

        # Check 3: Multi-balloon reading order flow (interior pages only)
        if not is_cover and len(speech_balloons_for_order) >= 2:
            slot_order_flagged = False
            for idx_i in range(len(speech_balloons_for_order) - 1):
                if slot_order_flagged:
                    break
                _, box_a = speech_balloons_for_order[idx_i]
                cxa = (box_a[0] + box_a[2]) * 0.5
                cya = (box_a[1] + box_a[3]) * 0.5
                for idx_j in range(idx_i + 1, len(speech_balloons_for_order)):
                    _, box_b = speech_balloons_for_order[idx_j]
                    cxb = (box_b[0] + box_b[2]) * 0.5
                    cyb = (box_b[1] + box_b[3]) * 0.5

                    vert_inverted = box_b[1] < (box_a[1] - 24.0)
                    same_row = abs(cya - cyb) < 36.0
                    horiz_inverted = same_row and (
                        (cxb > cxa + 4.0) if reading_direction == "rtl" else (cxb < cxa - 4.0)
                    )
                    if vert_inverted or horiz_inverted:
                        reading_order_ok = False
                        slot_order_flagged = True
                        issues.append(
                            PageCriticIssue(
                                code="reading_order_violation",
                                severity="warning",
                                slot_id=sid or None,
                                message=(
                                    f"Balloon reading order inverted in {sid or 'slot'} "
                                    f"(direction={reading_direction})."
                                ),
                                details={
                                    "reading_direction": reading_direction,
                                    "first_index": idx_i,
                                    "second_index": idx_j,
                                    "vertical_inverted": vert_inverted,
                                    "horizontal_inverted": horiz_inverted,
                                },
                            )
                        )
                        break

        # Check 4A: Resolved SFX spelling & bounds
        for idx_s, rsfx in enumerate(entry.get("resolved_sfx") or []):
            if not isinstance(rsfx, dict):
                continue
            raw_sfx_txt = str(rsfx.get("text") or "").strip()
            if not raw_sfx_txt:
                continue
            sfx_box = _coerce_bbox4(rsfx.get("canvas_bbox"))
            sfx_cross_gutter = bool(rsfx.get("crossed_gutter", False))
            if sfx_box is not None:
                sfx_outside_trim = _box_outside_bounds(sfx_box, trim_bounds, tol=0.0)
                sfx_outside_slot = (
                    (not is_cover)
                    and (not sfx_cross_gutter)
                    and (slot_bbox is not None)
                    and _box_outside_bounds(sfx_box, slot_bbox, tol=_SLOT_CLIP_TOLERANCE_PX)
                )
                if sfx_outside_trim or sfx_outside_slot:
                    tail_starburst_bounds_ok = False
                    issues.append(
                        PageCriticIssue(
                            code="clipped_balloon_or_starburst",
                            severity="warning",
                            slot_id=sid or None,
                            message=(
                                f"SFX {raw_sfx_txt!r} in {sid or 'slot'} extends beyond "
                                f"{'page trim' if sfx_outside_trim else 'slot'} bounds."
                            ),
                            details={
                                "sfx_index": idx_s,
                                "outside_trim": sfx_outside_trim,
                                "outside_slot": sfx_outside_slot,
                                "crossed_gutter": sfx_cross_gutter,
                                "canvas_bbox": [round(v, 1) for v in sfx_box],
                            },
                        )
                    )

                if sfx_cross_gutter:
                    sfx_check_eyes = list(eye_canvases)
                    sfx_check_faces = list(face_canvases)
                    for other_idx in range(len(panel_lettering)):
                        if other_idx != entry_idx:
                            sfx_check_eyes.extend(panel_eyes_by_idx[other_idx])
                            sfx_check_faces.extend(panel_faces_by_idx[other_idx])
                    max_sfx_eye = max(
                        (_rect_intersection_area(sfx_box, ec) / _rect_area(ec) for ec in sfx_check_eyes),
                        default=0.0,
                    )
                    max_sfx_face = max(
                        (_rect_intersection_area(sfx_box, fc) / _rect_area(fc) for fc in sfx_check_faces),
                        default=0.0,
                    )
                    if max_sfx_eye > 0.02 or max_sfx_face > 0.15:
                        balloon_face_ok = False
                        issues.append(
                            PageCriticIssue(
                                code="balloon_face_collision",
                                severity="error",
                                slot_id=sid or None,
                                message=(
                                    f"Cross-gutter SFX {raw_sfx_txt!r} in {sid or 'slot'} overlaps "
                                    f"face/eye region (eye={max_sfx_eye:.2%}, face={max_sfx_face:.2%})."
                                ),
                                details={
                                    "sfx_index": idx_s,
                                    "crossed_gutter": True,
                                    "eye_overlap_ratio": round(max_sfx_eye, 4),
                                    "face_overlap_ratio": round(max_sfx_face, 4),
                                    "canvas_bbox": [round(v, 1) for v in sfx_box],
                                },
                            )
                        )

            norm_sfx = normalize_sfx_text(raw_sfx_txt)
            seen_sfx_keys.add((sid, norm_sfx))
            core_sfx = norm_sfx.strip("!?.~…\"' ")
            if core_sfx in SFX_MOOD_BLACKLIST or norm_sfx in SFX_MOOD_BLACKLIST or not is_canonical_sfx(raw_sfx_txt):
                sfx_spelling_ok = False
                suggestion = suggest_canonical_sfx(raw_sfx_txt)
                issues.append(
                    PageCriticIssue(
                        code="awkward_or_misspelled_sfx",
                        severity="warning",
                        slot_id=sid or None,
                        message=(
                            f"Non-canonical or mood-label SFX {raw_sfx_txt!r} in {sid or 'slot'}"
                            + (f" (suggested: {suggestion!r})" if suggestion else ".")
                        ),
                        details={
                            "raw": raw_sfx_txt,
                            "normalized": norm_sfx,
                            "suggestion": suggestion,
                            "blacklisted_mood": (core_sfx in SFX_MOOD_BLACKLIST or norm_sfx in SFX_MOOD_BLACKLIST),
                        },
                    )
                )

    # Check 4B: Also inspect page.slots[*].sfx for any SFX not present in meta_out
    for sid, slot_obj in page.slots.items():
        for sfx_item in slot_obj.sfx:
            raw_sfx_txt = str(sfx_item.text or "").strip()
            if not raw_sfx_txt:
                continue
            norm_sfx = normalize_sfx_text(raw_sfx_txt)
            if (sid, norm_sfx) in seen_sfx_keys:
                continue
            seen_sfx_keys.add((sid, norm_sfx))
            core_sfx = norm_sfx.strip("!?.~…\"' ")
            if core_sfx in SFX_MOOD_BLACKLIST or norm_sfx in SFX_MOOD_BLACKLIST or not is_canonical_sfx(raw_sfx_txt):
                sfx_spelling_ok = False
                suggestion = suggest_canonical_sfx(raw_sfx_txt)
                issues.append(
                    PageCriticIssue(
                        code="awkward_or_misspelled_sfx",
                        severity="warning",
                        slot_id=sid,
                        message=(
                            f"Non-canonical or mood-label SFX {raw_sfx_txt!r} in {sid}"
                            + (f" (suggested: {suggestion!r})" if suggestion else ".")
                        ),
                        details={
                            "raw": raw_sfx_txt,
                            "normalized": norm_sfx,
                            "suggestion": suggestion,
                            "blacklisted_mood": (core_sfx in SFX_MOOD_BLACKLIST or norm_sfx in SFX_MOOD_BLACKLIST),
                        },
                    )
                )

    # ------------------------------------------------------------------
    # Check 5: Cross-panel character consistency & slot clone propagation
    # ------------------------------------------------------------------
    from panelpress.qa_service import _evaluate_extra_face_clone_gate

    total_rendered_slots = 0
    vlm_audited_slots = 0
    for sid in sorted(page.slots.keys()):
        if is_hidden_cover_inset_slot(page, sid):
            continue
        slot_obj = page.slots[sid]
        active_render = _get_active_render(slot_obj)
        if active_render is None:
            continue
        total_rendered_slots += 1
        qa_rep = active_render.qa_report
        if qa_rep is None:
            continue
        if _is_vlm_audited_qa(qa_rep):
            vlm_audited_slots += 1
        has_clone_defect = "unexpected_extra_faces_cv" in (qa_rep.defects or [])
        clone_triggered, counted_faces, _expected_faces = _evaluate_extra_face_clone_gate(
            slot_obj,
            qa_rep.all_face_bboxes,
            face_detection_method=qa_rep.face_detection_method,
            style_preset=getattr(project, "style_preset", None) if project is not None else None,
        )
        if has_clone_defect or clone_triggered:
            expected = len(slot_obj.character_profile_ids or [])
            detected = (
                counted_faces
                if clone_triggered
                else max(expected + 1, len(qa_rep.all_face_bboxes or []))
            )
            cross_panel_consistency_ok = False
            issues.append(
                PageCriticIssue(
                    code="slot_clone_or_extra_faces",
                    severity="error",
                    slot_id=slot_obj.slot_id,
                    message=(
                        f"Panel {slot_obj.slot_id} shows extra foreground faces "
                        f"({detected} detected vs {expected} expected character(s)); "
                        "likely duplicate character."
                    ),
                    details={"expected_faces": expected, "detected_faces": detected},
                )
            )

        qa_defects_set = set(qa_rep.defects or [])
        if getattr(qa_rep, "ocr_baked_text_detected", False) or (
            "baked_subtitle_ocr" in qa_defects_set or "baked_text_ocr" in qa_defects_set
        ):
            is_sub = "baked_subtitle_ocr" in qa_defects_set
            ocr_code = "baked_subtitle_ocr" if is_sub else "baked_text_ocr"
            ocr_texts = list(getattr(qa_rep, "ocr_detected_texts", None) or [])
            ocr_boxes = [list(b) for b in (getattr(qa_rep, "ocr_boxes", None) or [])]
            sample = ", ".join(repr(t) for t in ocr_texts[:3]) if ocr_texts else "unwanted panel text"
            issues.append(
                PageCriticIssue(
                    code=ocr_code,
                    severity="warning",
                    slot_id=slot_obj.slot_id,
                    message=(
                        f"Panel {slot_obj.slot_id} contains OCR-detected baked "
                        f"{'subtitle' if is_sub else 'text'} artifacts ({sample})."
                    ),
                    details={
                        "source": "tiiny_ocr",
                        "ocr_model": getattr(qa_rep, "ocr_model", None),
                        "ocr_detected_texts": ocr_texts,
                        "ocr_boxes": ocr_boxes,
                    },
                )
            )

    adj_for_consistency = (
        adjacent_page
        if (not is_cover and adjacent_page is not None and not is_cover_page(adjacent_page))
        else None
    )
    spread_pages = [page] + ([adj_for_consistency] if adj_for_consistency is not None else [])
    for group in collect_scene_groups(spread_pages, project, project_dir):
        cid = group["character_id"]
        bucket = group["bucket"]
        scene_items = [(pnum, sl, stats) for pnum, sl, _img, stats in group["items"]]
        if not any(pnum == page.page_number for pnum, _, _ in scene_items):
            continue
        metrics = scene_drift_metrics([item[2] for item in scene_items], is_bw_manga)
        luma_spread = metrics["luma_spread"]
        rgb_spread = metrics["rgb_spread"]
        max_hue_diff = metrics["max_hue_diff"]
        if metrics["diverged"]:
            cross_panel_consistency_ok = False
            slot_refs = [f"p{pnum}_{sl.slot_id}" for pnum, sl, _ in scene_items]
            display_refs = ", ".join(
                f"P{pnum} {sl.slot_id.upper()}" for pnum, sl, _ in scene_items
            )
            cast_member = (project.cast or {}).get(cid) if project is not None else None
            display_name = cast_member.name if cast_member is not None and cast_member.name else cid
            scene_suffix = (
                f" in {bucket.replace('_', ' ')}"
                if bucket and bucket != "__default_scene__"
                else ""
            )
            target_slot_id = next(
                (sl.slot_id for pnum, sl, _ in scene_items if pnum == page.page_number),
                scene_items[0][1].slot_id,
            )
            issues.append(
                PageCriticIssue(
                    code="cross_panel_consistency_drift",
                    severity="warning",
                    slot_id=target_slot_id,
                    message=(
                        f"{display_name} looks noticeably brighter, darker, or differently colored across "
                        f"panels {display_refs}{scene_suffix}."
                    ),
                    details={
                        "character_id": cid,
                        "scene_bucket": bucket,
                        "slots": slot_refs,
                        "luma_spread": round(luma_spread, 2),
                        "rgb_spread": round(rgb_spread, 2),
                        "max_hue_diff_deg": round(max_hue_diff, 1),
                    },
                )
            )

    mode = "deterministic_local"
    vlm_model: str | None = None
    notes_parts: list[str] = []

    if (
        use_vlm
        and config_manager is not None
        and engine_registry is not None
        and page_img_path.is_file()
    ):
        vlm_parsed, used_vlm_model = _run_vlm_spread_critic(
            page=page,
            page_image_path=page_img_path,
            adjacent_page=adjacent_page,
            project_dir=project_dir,
            config_manager=config_manager,
            engine_registry=engine_registry,
        )
        if (
            isinstance(vlm_parsed, dict)
            and any(k in vlm_parsed for k in ("cross_panel_consistency_ok", "issues", "notes"))
            and used_vlm_model
        ):
            mode = "vlm_hybrid"
            vlm_model = used_vlm_model
            raw_vlm_issues = vlm_parsed.get("issues")
            parsed_vlm_issues: list[PageCriticIssue] = []
            if isinstance(raw_vlm_issues, list):
                for raw_iss in raw_vlm_issues[:6]:
                    if isinstance(raw_iss, dict) and str(raw_iss.get("message") or "").strip():
                        parsed_vlm_issues.append(
                            PageCriticIssue(
                                code=str(raw_iss.get("code") or "vlm_spread_note"),
                                severity="warning",
                                slot_id=raw_iss.get("slot_id"),
                                message=str(raw_iss["message"]).strip(),
                                details={"source": "vlm_hybrid", "vlm_model": used_vlm_model},
                            )
                        )
            vlm_flagged_drift = any(
                iss.code == "cross_panel_consistency_drift" for iss in parsed_vlm_issues
            )
            vlm_cons = vlm_parsed.get("cross_panel_consistency_ok")
            if (isinstance(vlm_cons, bool) and not vlm_cons) or vlm_flagged_drift:
                cross_panel_consistency_ok = False
                if not vlm_flagged_drift and not any(
                    iss.code == "cross_panel_consistency_drift" for iss in issues
                ):
                    issues.append(
                        PageCriticIssue(
                            code="cross_panel_consistency_drift",
                            severity="warning",
                            slot_id=None,
                            message=str(
                                vlm_parsed.get("notes")
                                or "VLM spread critic detected cross-panel character consistency drift."
                            ),
                            details={"source": "vlm_hybrid", "vlm_model": used_vlm_model},
                        )
                    )
            elif vlm_cons is True and not cross_panel_consistency_ok:
                # Reconcile crude pre-VLM RGB-patch lighting variance heuristics when the VLM
                # visually inspected the composited spread and confirmed character identity holds.
                filtered_issues = [
                    iss
                    for iss in issues
                    if not (
                        iss.code == "cross_panel_consistency_drift"
                        and (iss.details or {}).get("source") != "vlm_hybrid"
                    )
                ]
                if len(filtered_issues) != len(issues):
                    issues = filtered_issues
                    cross_panel_consistency_ok = True
                    notes_parts.append(
                        "VLM spread inspection confirmed character continuity across dramatic lighting contrast."
                    )
            if parsed_vlm_issues:
                issues.extend(parsed_vlm_issues)
            vlm_note = str(vlm_parsed.get("notes") or "").strip()
            if vlm_note:
                notes_parts.append(vlm_note)

    waived_issues: list[PageCriticIssue] = []
    if project is not None and project.waivers:
        issues, waived_issues = apply_critic_waivers(
            issues, project.waivers, page_number=page.page_number
        )
        if waived_issues:
            category_flags = {
                "balloon_face_ok": balloon_face_ok,
                "tail_starburst_bounds_ok": tail_starburst_bounds_ok,
                "reading_order_ok": reading_order_ok,
                "sfx_spelling_ok": sfx_spelling_ok,
                "cross_panel_consistency_ok": cross_panel_consistency_ok,
            }
            still_failing = {
                CRITIC_CODE_CATEGORY[iss.code] for iss in issues if iss.code in CRITIC_CODE_CATEGORY
            }
            for waived_iss in waived_issues:
                category = CRITIC_CODE_CATEGORY.get(waived_iss.code)
                if category is not None and category not in still_failing:
                    category_flags[category] = True
            balloon_face_ok = category_flags["balloon_face_ok"]
            tail_starburst_bounds_ok = category_flags["tail_starburst_bounds_ok"]
            reading_order_ok = category_flags["reading_order_ok"]
            sfx_spelling_ok = category_flags["sfx_spelling_ok"]
            cross_panel_consistency_ok = category_flags["cross_panel_consistency_ok"]
            notes_parts.append(
                f"{len(waived_issues)} issue(s) waived by project waiver(s): "
                + ", ".join(sorted({str(w.details.get('waiver_id')) for w in waived_issues}))
                + "."
            )

    passed = (
        balloon_face_ok
        and tail_starburst_bounds_ok
        and reading_order_ok
        and sfx_spelling_ok
        and cross_panel_consistency_ok
    )
    err_count = sum(1 for iss in issues if iss.severity == "error")
    warn_count = sum(1 for iss in issues if iss.severity != "error")
    score = max(0, min(100, 100 - err_count * 18 - warn_count * 8))
    if not issues and not notes_parts:
        notes_parts.append("All post-composite page checks passed.")

    if mode == "vlm_hybrid":
        coverage_note = (
            f"Full-page visual review (VLM) completed ({vlm_model or 'VLM'}); "
            f"per-panel VLM coverage: {vlm_audited_slots}/{total_rendered_slots} "
            "rendered panel(s) individually VLM-audited."
        )
        if total_rendered_slots > 0 and vlm_audited_slots < total_rendered_slots:
            coverage_note += (
                " Unaudited individual panels received basic local checks prior to full-page review."
            )
    else:
        coverage_note = (
            f"Visual review (VLM) coverage: {vlm_audited_slots}/{total_rendered_slots} "
            "rendered panel(s) VLM-audited."
        )
        if total_rendered_slots > 0 and vlm_audited_slots < total_rendered_slots:
            coverage_note += " Remaining panels received basic local checks only."
    notes_parts.append(coverage_note)

    return PageCriticReport(
        passed=passed,
        score=score,
        mode=mode,
        vlm_model=vlm_model,
        balloon_face_ok=balloon_face_ok,
        tail_starburst_bounds_ok=tail_starburst_bounds_ok,
        reading_order_ok=reading_order_ok,
        sfx_spelling_ok=sfx_spelling_ok,
        cross_panel_consistency_ok=cross_panel_consistency_ok,
        issues=issues,
        waived_issues=waived_issues,
        waived_count=len(waived_issues),
        notes=" ".join(notes_parts),
    )


def classify_polish_issue(iss: PageCriticIssue) -> str:
    """Classify a PageCriticIssue into 'baked_text_ocr', 'sfx_spell', 'sfx_bounds', 'balloon', 'caption', or 'visual'."""
    code_low = str(iss.code or "").strip().lower()
    msg_low = str(iss.message or "").strip().lower()
    if "baked_subtitle" in code_low or "baked_text_ocr" in code_low:
        return "baked_text_ocr"
    if "sfx" in code_low and ("spell" in code_low or "awkward" in code_low or "mood" in msg_low):
        return "sfx_spell"
    if (
        "sfx" in code_low
        or "clipped_sfx" in code_low
        or "sfx_clip" in code_low
        or "sfx_overlap" in code_low
        or "sfx_placement" in code_low
    ):
        return "sfx_bounds"
    if any(
        tok in code_low
        for tok in (
            "balloon",
            "bubble",
            "speech",
            "tail",
            "starburst",
            "reading_order",
            "gutter",
            "face_collision",
            "face_overlap",
            "overlaps_face",
        )
    ) or (
        ("balloon" in msg_low or "bubble" in msg_low)
        and any(tok in msg_low for tok in ("face", "eye", "overlap", "clip", "gutter", "reading order", "chin"))
    ):
        return "balloon"
    if "caption" in code_low:
        return "caption"
    return "visual"


def build_ocr_erase_mask_png(
    image_path: Path,
    ocr_boxes: list[tuple[float, float, float, float] | list[float]],
    out_path: Path,
    *,
    pad_norm: float = 0.032,
    min_pad_px: int = 16,
    max_inpaint_coverage: float = 0.38,
) -> dict[str, Any]:
    """
    Create a Directive-5-compliant 64px-aligned binary inpaint mask covering normalized OCR text boxes.
    Returns mask metadata including `active_pixels`, `coverage_ratio`, and `inpaint_viable`.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Panel image not found for OCR erase mask: {image_path}")
    if not ocr_boxes:
        raise ValueError("Cannot build OCR erase mask from empty ocr_boxes")

    with Image.open(image_path) as im:
        raw_w, raw_h = im.size
    w = max(64, (int(raw_w) // 64) * 64)
    h = max(64, (int(raw_h) // 64) * 64)
    mask = Image.new("L", (w, h), 0)
    try:
        draw = ImageDraw.Draw(mask)
        px_pad_x = max(int(min_pad_px), int(round(w * pad_norm)))
        px_pad_y = max(int(min_pad_px), int(round(h * pad_norm)))
        drawn = 0
        for box in ocr_boxes:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                nx0, ny0, nx1, ny1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (nx0, ny0, nx1, ny1)) or nx0 >= nx1 or ny0 >= ny1:
                continue
            x0 = max(0, int(math.floor(nx0 * w)) - px_pad_x)
            y0 = max(0, int(math.floor(ny0 * h)) - px_pad_y)
            x1 = min(w - 1, int(math.ceil(nx1 * w)) + px_pad_x)
            y1 = min(h - 1, int(math.ceil(ny1 * h)) + px_pad_y)
            # Guarantee at least a 20x20 patch (>= 400 active pixels > Directive 5 >= 100 floor),
            # clamping back inward when the box hugs the right/bottom panel edges.
            if (x1 - x0 + 1) < 20:
                cx = (x0 + x1) // 2
                x0 = max(0, cx - 10)
                x1 = min(w - 1, x0 + 19)
                if (x1 - x0 + 1) < 20:
                    x0 = max(0, x1 - 19)
            if (y1 - y0 + 1) < 20:
                cy = (y0 + y1) // 2
                y0 = max(0, cy - 10)
                y1 = min(h - 1, y0 + 19)
                if (y1 - y0 + 1) < 20:
                    y0 = max(0, y1 - 19)
            draw.rectangle([x0, y0, x1, y1], fill=255)
            drawn += 1

        if drawn == 0:
            raise ValueError("No valid normalized OCR boxes provided for erase mask")

        arr = np.asarray(mask, dtype=np.uint8)
        active_pixels = int(np.count_nonzero(arr > 127))
        if active_pixels < 100:
            raise ValueError(f"OCR erase mask has fewer than 100 active pixels ({active_pixels})")
        coverage_ratio = active_pixels / float(max(1, w * h))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(out_path, format="PNG")
    finally:
        mask.close()

    return {
        "mask_path": str(out_path),
        "width": w,
        "height": h,
        "active_pixels": active_pixels,
        "coverage_ratio": round(coverage_ratio, 4),
        "inpaint_viable": bool(0.0 < coverage_ratio <= float(max_inpaint_coverage)),
    }


def _pick_face_avoiding_balloon_position(slot: Slot) -> str:
    """Pick the corner farthest from the slot's detected face center for face-overlap repair."""
    fx, fy = 0.5, 0.36
    active_ren = _get_active_render(slot)
    if active_ren is not None and active_ren.qa_report is not None:
        fb = active_ren.qa_report.face_bbox or (
            active_ren.qa_report.all_face_bboxes[0]
            if active_ren.qa_report.all_face_bboxes
            else None
        )
        if fb is not None and len(fb) == 4:
            fx = (float(fb[0]) + float(fb[2])) * 0.5
            fy = (float(fb[1]) + float(fb[3])) * 0.5
    horiz = "right" if fx < 0.5 else "left"
    vert = "bottom" if fy < 0.48 else "top"
    return f"{vert}_{horiz}"


def auto_polish_page_state(
    page: Page,
    critic_report: PageCriticReport,
) -> list[dict[str, Any]]:
    """
    Deterministically repair lettering/layout/SFX defects flagged by Page Critic in-place on `page`.
    Returns a structured list of applied fixes so callers can snapshot, re-composite, and audit delta.
    """
    fixes: list[dict[str, Any]] = []
    balloon_fix_slots: set[str] = set()
    balloon_face_slots: set[str] = set()
    sfx_bounds_fix_slots: set[str] = set()
    caption_fix_slots: set[str] = set()
    sfx_spell_slots: set[str] = set()

    for iss in critic_report.issues or []:
        code_low = str(iss.code or "").strip().lower()
        msg_low = str(iss.message or "").strip().lower()
        sid = str(iss.slot_id or "").strip()
        target_sids = [sid] if (sid and sid in page.slots) else list(page.slots.keys())
        cat = classify_polish_issue(iss)

        if cat == "sfx_spell":
            sfx_spell_slots.update(target_sids)
        elif cat == "sfx_bounds":
            sfx_bounds_fix_slots.update(target_sids)
        elif cat == "balloon":
            balloon_fix_slots.update(target_sids)
            if any(tok in code_low or tok in msg_low for tok in ("face", "eye", "overlap", "chin")):
                balloon_face_slots.update(target_sids)
        elif cat == "caption":
            caption_fix_slots.update(target_sids)

    # 1. Fix non-canonical / mood-blacklisted SFX spelling across flagged slots (or all slots if any exist)
    for sid in sorted(page.slots.keys()):
        slot = page.slots[sid]
        for sfx_item in slot.sfx or []:
            raw_txt = str(sfx_item.text or "").strip()
            if not raw_txt:
                continue
            norm = normalize_sfx_text(raw_txt)
            core = norm.strip("!?.~…\"' ")
            needs_spell = (
                sid in sfx_spell_slots
                or core in SFX_MOOD_BLACKLIST
                or norm in SFX_MOOD_BLACKLIST
                or not is_canonical_sfx(raw_txt)
            )
            if needs_spell:
                cand = suggest_canonical_sfx(raw_txt)
                suggestion = cand if (cand and is_canonical_sfx(cand)) else "CRACK!"
                if suggestion != raw_txt:
                    sfx_item.text = suggestion
                    fixes.append(
                        {
                            "slot_id": sid,
                            "action": "canonicalize_sfx",
                            "before": raw_txt,
                            "after": suggestion,
                            "reason": "Replaced non-canonical or mood-label SFX with canonical comic onomatopoeia.",
                        }
                    )

    # 2. Repair colliding / out-of-bounds / inverted-reading-order balloons
    for sid in sorted(balloon_fix_slots):
        slot = page.slots.get(sid)
        if slot is None:
            continue
        for idx_b, bal in enumerate(slot.balloons or []):
            before_state = {
                "position": bal.position,
                "coords": list(bal.coords) if bal.coords is not None else None,
                "lock_coords": bal.lock_coords,
                "tail_target": list(bal.tail_target) if bal.tail_target is not None else None,
            }
            if bal.coords is not None or bal.lock_coords or bal.position != "auto" or bal.tail_target is not None:
                bal.coords = None
                bal.lock_coords = False
                bal.position = "auto"
                bal.tail_target = None
                fixes.append(
                    {
                        "slot_id": sid,
                        "action": "reset_balloon_auto_layout",
                        "balloon_index": idx_b,
                        "before": before_state,
                        "after": {"position": "auto", "coords": None, "lock_coords": False, "tail_target": None},
                        "reason": "Unlocked balloon coordinates so collision-free compositor auto-layout avoids faces, gutters, and reading-order inversions.",
                    }
                )
            elif sid in balloon_face_slots:
                safe_pos = _pick_face_avoiding_balloon_position(slot)
                if safe_pos != bal.position:
                    bal.position = safe_pos
                    fixes.append(
                        {
                            "slot_id": sid,
                            "action": "relocate_balloon_away_from_face",
                            "balloon_index": idx_b,
                            "before": before_state,
                            "after": {"position": safe_pos, "coords": None, "lock_coords": False, "tail_target": None},
                            "reason": f"Moved auto-placed balloon to '{safe_pos}' away from detected face zone to resolve VLM face-overlap warning.",
                        }
                    )

    # 3. Clamp edge-hugging / oversized / overlapping SFX back inside safe panel bounds
    for sid in sorted(page.slots.keys()):
        slot = page.slots[sid]
        for idx_s, sfx_item in enumerate(slot.sfx or []):
            coords = sfx_item.coords
            edge_risk = (
                coords is not None
                and (coords[0] < 0.16 or coords[0] > 0.84 or coords[1] < 0.16 or coords[1] > 0.84)
            )
            cur_scale = float(sfx_item.scale or 1.0)
            oversized = cur_scale > 1.25
            if sid in sfx_bounds_fix_slots or edge_risk:
                before_s = {
                    "position": sfx_item.position,
                    "coords": list(coords) if coords is not None else None,
                    "scale": cur_scale,
                }
                changed_s = False
                if coords is not None:
                    nx = round(max(0.20, min(0.80, float(coords[0]))), 4)
                    ny = round(max(0.20, min(0.80, float(coords[1]))), 4)
                    if (nx, ny) != coords:
                        sfx_item.coords = (nx, ny)
                        changed_s = True
                elif sid in sfx_bounds_fix_slots and sfx_item.position != "auto":
                    sfx_item.position = "auto"
                    changed_s = True
                if oversized and sid in sfx_bounds_fix_slots:
                    sfx_item.scale = 1.1
                    changed_s = True
                elif sid in sfx_bounds_fix_slots and not changed_s and cur_scale > 0.95:
                    sfx_item.scale = 0.9
                    changed_s = True
                if changed_s:
                    fixes.append(
                        {
                            "slot_id": sid,
                            "action": "clamp_sfx_safe_bounds",
                            "sfx_index": idx_s,
                            "before": before_s,
                            "after": {
                                "position": sfx_item.position,
                                "coords": list(sfx_item.coords) if sfx_item.coords is not None else None,
                                "scale": float(sfx_item.scale or 1.0),
                            },
                            "reason": "Clamped SFX placement/scale inside safe interior margin to prevent panel-edge clipping or subject overlap.",
                        }
                    )

    # 4. Unlock out-of-bounds captions
    for sid in sorted(caption_fix_slots):
        slot = page.slots.get(sid)
        if slot is None:
            continue
        for idx_c, cap in enumerate(slot.captions or []):
            if cap.coords is not None or cap.lock_coords or cap.position != "auto":
                before_c = {
                    "position": cap.position,
                    "coords": list(cap.coords) if cap.coords is not None else None,
                    "lock_coords": cap.lock_coords,
                }
                cap.coords = None
                cap.lock_coords = False
                cap.position = "auto"
                fixes.append(
                    {
                        "slot_id": sid,
                        "action": "reset_caption_auto_layout",
                        "caption_index": idx_c,
                        "before": before_c,
                        "after": {"position": "auto", "coords": None, "lock_coords": False},
                        "reason": "Reset caption geometry to safe auto-placement.",
                    }
                )

    return fixes

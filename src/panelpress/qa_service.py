"""Deterministic CV + 6-point multimodal VLM Panel QA & bounded auto-reroll service."""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import TiinyBusyError, is_qwen4_model_id, is_tiiny_art_mode_active
from panelpress.adapters.writer import (
    VLM_HEURISTIC_TOKENS,
    _encode_image_to_b64_and_data_url,
    _parse_openai_model_vision,
    extract_json_object,
)
from panelpress.charsheet_kit import _MONOCHROME_STYLE_TOKENS
from panelpress.compositor.lettering import detect_face_and_eye_regions as _detect_faces_rgb
from panelpress.config import ConfigManager
from panelpress.models import (
    CastMember,
    EngineConfig,
    ProjectState,
    RenderRequest,
    Slot,
    SlotQaRequest,
    VlmQaReport,
)
from panelpress.project_store import ProjectStore, resolve_safe_repo_path, validate_slug
from panelpress.render_service import (
    EngineUnavailableError,
    RenderCancelledError,
    SlotLockedError,
    UnknownEngineError,
    extract_512_audit_crop,
    fresh_face_detection_panel_data,
    resolve_slot_cast_members,
    resolve_slot_reference_images,
)

if TYPE_CHECKING:
    from panelpress.render_service import RenderService

_VLM_MODE_BY_ADAPTER: dict[str, str] = {
    "tiiny_ai": "tiiny_vlm",
    "lm_studio": "lmstudio_vlm",
    "mlx_local": "mlx_vlm",
    "ollama": "ollama_vlm",
    "openai_compat": "openai_compat_vlm",
    "openrouter": "openrouter_vlm",
}

_PREFIX_TO_ADAPTER: dict[str, str] = {
    "tiiny": "tiiny_ai",
    "tiiny_ai": "tiiny_ai",
    "lmstudio": "lm_studio",
    "lm_studio": "lm_studio",
    "mlx": "mlx_local",
    "mlx_local": "mlx_local",
    "ollama": "ollama",
    "openai_compat": "openai_compat",
    "openrouter": "openrouter",
}

_ADAPTER_PRIORITY: dict[str, int] = {
    "tiiny_ai": 0,
    "mlx_local": 1,
    "lm_studio": 1,
    "ollama": 2,
    "openai_compat": 3,
    "openrouter": 3,
}

_FALLBACK_VLM_VISION_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *VLM_HEURISTIC_TOKENS,
            "gpt-4o",
            "claude",
            "llama-4",
            "pixtral",
            "qwen2.5-vl",
            "qwen3-vl",
        ]
    )
)


class QaImageValidationError(ValueError):
    """Raised when a panel image is unreadable or smaller than 512x512 (maps to HTTP 422)."""


def is_qwen21_model(model_name: str | None) -> bool:
    low = (model_name or "").strip().lower()
    return "qwen_image_2.1" in low or "qwen-image-2.1" in low


def _is_default_crop_center(crop_center: tuple[float, float] | list[float] | None) -> bool:
    if not crop_center or len(crop_center) < 2:
        return True
    return (round(float(crop_center[0]), 2), round(float(crop_center[1]), 2)) == (0.5, 0.35)


def _crop_center_from_bbox(face_bbox: list[float] | tuple[float, ...]) -> tuple[float, float]:
    cx = (float(face_bbox[0]) + float(face_bbox[2])) * 0.5
    cy = (float(face_bbox[1]) + float(face_bbox[3])) * 0.5
    return (
        round(max(0.10, min(0.90, cx)), 2),
        round(max(0.10, min(0.90, cy)), 2),
    )


def _infer_vlm_bbox_scale_hint(parsed: dict[str, Any]) -> float | None:
    """Detect whether a VLM JSON reply uses native 0..1000 bbox coordinates across sibling boxes."""
    candidates: list[Any] = []
    if parsed.get("face_bbox") is not None:
        candidates.append(parsed.get("face_bbox"))
    for key in ("face_bboxes", "all_face_bboxes"):
        raw = parsed.get(key)
        if isinstance(raw, list):
            candidates.extend(raw)
    for key in ("speaker_faces", "speaker_face_bboxes"):
        raw = parsed.get(key)
        if isinstance(raw, dict):
            candidates.extend(raw.values())
    max_seen = 0.0
    for box in candidates:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            vals = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(v) for v in vals):
            max_seen = max(max_seen, max(vals))
    if 100.0 < max_seen <= 1000.0:
        return 1000.0
    return None


def _parse_valid_norm_rect(
    raw: Any,
    img_size: tuple[int, int] | None = None,
    scale_hint: float | None = None,
) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x0 < 0.0 or y0 < 0.0 or x0 >= x1 or y0 >= y1:
        return None
    max_val = max(x0, y0, x1, y1)
    if max_val <= 1.02:
        # Normalized 0..1 coordinates (clamping minor <=2% VLM edge overshoot to 1.0)
        x0, y0, x1, y1 = min(1.0, x0), min(1.0, y0), min(1.0, x1), min(1.0, y1)
    elif max_val <= 1.5:
        # Invalid overshoot beyond normalized 0..1 — never fall through to pixel division
        return None
    elif scale_hint is not None and scale_hint > 1.0 and max_val <= scale_hint * 1.02:
        # Batch-inferred scale (e.g. Qwen-VL 0..1000 where a small top-left face is <= 100)
        x0, y0, x1, y1 = (
            min(1.0, x0 / scale_hint),
            min(1.0, y0 / scale_hint),
            min(1.0, x1 / scale_hint),
            min(1.0, y1 / scale_hint),
        )
    elif max_val > 100.0 and max_val <= 1000.0:
        # Qwen-VL / Huihui-Ornith native 0..1000 normalized bounding boxes
        x0, y0, x1, y1 = x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0
    elif max_val > 1.5 and max_val <= 100.0:
        # Percentage-space 0..100 boxes
        x0, y0, x1, y1 = x0 / 100.0, y0 / 100.0, x1 / 100.0, y1 / 100.0
    elif img_size is not None and img_size[0] > 0 and img_size[1] > 0:
        iw, ih = float(img_size[0]), float(img_size[1])
        if x1 <= iw * 1.02 and y1 <= ih * 1.02:
            x0, y0, x1, y1 = (
                min(1.0, x0 / iw),
                min(1.0, y0 / ih),
                min(1.0, x1 / iw),
                min(1.0, y1 / ih),
            )
        else:
            return None
    else:
        return None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return None
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def _parse_valid_norm_point(raw: Any) -> tuple[float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        x, y = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return (round(x, 4), round(y, 4))


def _coerce_vlm_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"false", "0", "no", "off"}:
            return False
        if low in {"true", "1", "yes", "on"}:
            return True
        return default
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        return bool(raw)
    return bool(raw)


def compute_image_cv_metrics(
    image_path: Path,
    slot_or_data: Slot | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic pixel stats, 64px alignment, and 6-tier face/eye regions."""
    try:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise QaImageValidationError(
            f"Corrupt or unreadable panel image {image_path}: {exc}"
        ) from exc

    try:
        w, h = rgb.size
        if w < 512 or h < 512:
            raise QaImageValidationError(
                f"Panel {w}x{h} is smaller than 512x512 minimum for QA audit"
            )

        arr = np.asarray(rgb, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mean_luma = round(float(np.mean(luma)), 2)
        std_luma = round(float(np.std(luma)), 2)
        gx = float(np.mean(np.abs(np.diff(arr, axis=1)))) if arr.shape[1] > 1 else 0.0
        gy = float(np.mean(np.abs(np.diff(arr, axis=0)))) if arr.shape[0] > 1 else 0.0
        edge_energy = round((gx + gy) / 255.0, 4)

        latent_aligned_64px = (w % 64 == 0) and (h % 64 == 0)
        defects: list[str] = []
        if not latent_aligned_64px:
            defects.append(f"non_64px_dimensions_{w}x{h}")
        if std_luma < 3.5 or mean_luma < 3.5 or mean_luma > 251.5:
            defects.append("blank_or_flat_canvas")

        det = _detect_faces_rgb(rgb, fresh_face_detection_panel_data(slot_or_data))
    finally:
        rgb.close()

    face_bbox = _parse_valid_norm_rect(det.get("face_bbox"))
    eye_band_bbox = _parse_valid_norm_rect(det.get("eye_band_bbox"))
    all_face_bboxes = [
        r for item in (det.get("all_face_bboxes") or []) if (r := _parse_valid_norm_rect(item)) is not None
    ]
    all_eye_band_bboxes = [
        r for item in (det.get("all_eye_band_bboxes") or []) if (r := _parse_valid_norm_rect(item)) is not None
    ]
    tail_target = _parse_valid_norm_point(det.get("tail_target"))
    face_method = str(det.get("method") or "") or None
    raw_conf = det.get("confidence")
    face_confidence = (
        round(max(0.0, min(1.0, float(raw_conf))), 2)
        if raw_conf is not None
        else None
    )

    if face_bbox is not None:
        recommended_crop_center = _crop_center_from_bbox(face_bbox)
    elif isinstance(slot_or_data, Slot):
        recommended_crop_center = slot_or_data.crop_center
    elif isinstance(slot_or_data, dict) and _parse_valid_norm_point(slot_or_data.get("crop_center")):
        recommended_crop_center = _parse_valid_norm_point(slot_or_data.get("crop_center")) or (0.5, 0.35)
    else:
        recommended_crop_center = (0.5, 0.35)

    return {
        "width": w,
        "height": h,
        "latent_aligned_64px": latent_aligned_64px,
        "mean_luma": mean_luma,
        "std_luma": std_luma,
        "edge_energy": edge_energy,
        "defects": defects,
        "face_bbox": face_bbox,
        "eye_band_bbox": eye_band_bbox,
        "all_face_bboxes": all_face_bboxes,
        "all_eye_band_bboxes": all_eye_band_bboxes,
        "tail_target": tail_target,
        "face_detection_method": face_method,
        "face_confidence": face_confidence,
        "recommended_crop_center": recommended_crop_center,
    }


def _resolve_cast_reference_sheet(
    slot: Slot | None,
    project: ProjectState | None,
    project_dir: Path | None,
) -> Path | None:
    refs = _resolve_cast_reference_sheets(slot, project, project_dir, max_sheets=1)
    return refs[0][0] if refs else None


def _resolve_cast_reference_sheets(
    slot: Slot | None,
    project: ProjectState | None,
    project_dir: Path | None,
    *,
    max_sheets: int = 3,
) -> list[tuple[Path, str]]:
    """Return up to `max_sheets` `(path, label)` cast reference sheets for a character panel."""
    if slot is None or project is None or project_dir is None:
        return []
    if slot.panel_type == "environment":
        return []
    ref_paths, ref_labels = resolve_slot_reference_images(slot, project, project_dir)
    out: list[tuple[Path, str]] = []
    for idx, p in enumerate(ref_paths):
        if p.is_file():
            lbl = ref_labels[idx] if idx < len(ref_labels) else p.stem
            out.append((p, lbl))
            if len(out) >= max_sheets:
                break
    return out


_CRITICAL_ADHERENCE_DEFECT_RE = re.compile(
    r"(?:"
    r"\btwo\s+identical\b|\bduplicate(?:d)?\s+(?:character|subject|figure|person|cat|wolf|bear)\b|"
    r"\bsplit[- ]?screen\b|\bupper\s+panel\b|\blower\s+panel\b|\btwo\s+panels\b|\bmulti[- ]?panel\b|"
    r"\bturnaround\s+(?:sheet|grid|bleed)\b|\bwrong\s+species\b|\bdeep[- ]?fried\b|"
    r"\bseverely\s+over[- ]?saturated\b|\bstained[- ]?glass\s+artifact\b|\bmelted\s+(?:face|hands?|background)\b"
    r")",
    re.IGNORECASE,
)


def _format_cast_bible_context(slot: Slot | None, project: ProjectState | None) -> str:
    if slot is None or project is None or slot.panel_type == "environment":
        return ""
    members = resolve_slot_cast_members(slot, project, has_explicit_refs=bool(slot.reference_images))
    if not members:
        return ""
    lines = ["Canonical Cast Bible (ground truth for characters expected in this panel):"]
    for m in members[:4]:
        parts = [f"- {m.name} (id={m.id})"]
        if m.canonical_hair_lock:
            parts.append(f"Appearance: {m.canonical_hair_lock}")
        if m.default_wardrobe:
            parts.append(f"Wardrobe: {m.default_wardrobe}")
        if m.accessories:
            parts.append(f"Accessories: {m.accessories}")
        if m.negative_hair_bans:
            parts.append(f"Forbidden traits: {', '.join(m.negative_hair_bans)}")
        lines.append(" | ".join(parts))
    return "\n".join(lines) + "\n"


def build_vlm_critic_messages(
    panel_path: Path,
    crop_path: Path | None,
    slot: Slot | None,
    reference_sheet_path: Path | None = None,
    *,
    reference_sheets: list[tuple[Path, str]] | None = None,
    project: ProjectState | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build calibrated 6-point multimodal VLM critic messages `[panel, 512_crop, cast_sheets...]`."""
    panel_type = slot.panel_type if slot is not None else "character"
    shot_scale = slot.shot_scale if slot is not None else "medium_shot"
    chunks = [c.strip() for c in (slot.chunks if slot is not None else []) if c and c.strip()]
    prompt_summary = ", ".join(chunks) if chunks else "(no prompt chunks specified)"

    eff_refs: list[tuple[Path, str]] = []
    if panel_type != "environment":
        if reference_sheets:
            eff_refs = [(p, lbl) for p, lbl in reference_sheets if p is not None and p.is_file()][:3]
        elif reference_sheet_path is not None and reference_sheet_path.is_file():
            eff_refs = [(reference_sheet_path, "Primary Cast Member")]

    sys_prompt = (
        "You are an Adversarial Comic Art Quality Critic. Do NOT rubber-stamp scores around 92. "
        "Inspect the provided panel images critically across all 6 checkpoints and respond ONLY with a single JSON object:\n"
        "1. finger_anatomy_ok (bool): Check hands and fingers for extra/fused/missing/deformed digits or mangled grips.\n"
        "2. facial_coherence_ok (bool): Check eyes, pupils, nose, mouth alignment, and expression.\n"
        "3. face_bbox ([x0, y0, x1, y1] | null), face_bboxes ([[x0, y0, x1, y1], ...]), and speaker_faces ({name: [x0, y0, x1, y1]}): "
        "Normalized 0..1 bounding box of the primary character face, ALL visible character faces ordered left-to-right in Image 1, "
        "AND a map from each visible character's name (matching the Cast Bible / Balloon speakers) to their exact face [x0, y0, x1, y1] "
        "(empty object / null for pure environment / no-character scenes).\n"
        "4. style & visual quality (score 0..100, defects list[str]): Calibrated scoring bands:\n"
        "   - 90..100: Print-ready comic panel faithful to the requested art style (painted realism, gouache, bande dessinée, cel-shaded, photoreal, or inked — never penalize painted/editorial styles for lacking ink outlines), with clean anatomy, zero artifacts, exact prompt & cast match.\n"
        "   - 75..89: Good usable panel with only minor cosmetic quirks.\n"
        "   - 50..74: Noticeable defect (CFG burn/over-saturation, stained-glass/melted diffusion noise, wardrobe color drift, missing prop, or minor anatomy glitch) -> set pass=false and reroll_recommended=true.\n"
        "   - 0..49: Severe failure (split-screen/two-panel bleed, duplicated/cloned character, wrong species, deep-fried contrast, garbled baked text, or severely broken hands/face) -> set pass=false and reroll_recommended=true.\n"
        "   Do NOT mistake intentional decorative patterns (e.g. patterned porcelain bowls, checkered curtains, plaid fabrics) for rendering glitches.\n"
        "5. prompt_adherence_ok (bool): Verify the rendered composition is ONE unified single comic panel matching the prompt, "
        "shot scale, exact character/creature count, species, and key subjects — AND when dialogue/captions/SFX are listed, verify "
        "speaker expressions, pose/action, and negative space support those lines (dialogue is composited separately afterward; "
        "penalize garbled AI-baked text or baked speech bubbles). You MUST set prompt_adherence_ok=false, pass=false, and "
        "reroll_recommended=true if:\n"
        "   - The image is split into multiple panels / diptych / split-screen / horizontal or vertical divider bars,\n"
        "   - Any requested character/creature is duplicated/cloned, missing, extra, or rendered as the wrong species (e.g. human with cat ears instead of an actual cat),\n"
        "   - Severe diffusion fry, stained-glass melting, or nuclear over-saturation corrupts the image.\n"
        "6. identity_match_ok (bool): When cast reference sheet(s) and/or Cast Bible entries are supplied, verify EVERY visible "
        "character's species, face, hairstyle, hair color, signature wardrobe colors, and asymmetric features (e.g. left-only cybernetic arm, scars, goggles) "
        "match their cast sheet (set true for environment panels or when no reference sheet is supplied). "
        "IMPORTANT — Mid-Story Wardrobe Swaps: If the Panel Prompt explicitly requests a different outfit/costume/garment than the character's "
        "Cast Bible default_wardrobe (for example, swapping a gown/apron for a jumpsuit, armor, tuxedo, or spacesuit), the Panel Prompt's requested "
        "outfit takes precedence over the cast sheet's default outfit — verify the character wears the Panel Prompt's outfit while keeping their face, "
        "hair, eyes, and species locked to the cast sheet (do NOT fail identity_match_ok or prompt_adherence_ok merely because an intentional wardrobe swap differs from default_wardrobe). "
        "Likewise, dramatic scene lighting (warm amber firelight, cool cyan moonlight, noir rim-light, or sunset glow) shifts surface tints intentionally; evaluate underlying hair, face, and outfit design rather than penalizing cinematic lighting contrast as identity drift.\n\n"
        "Required JSON schema:\n"
        '{"pass": bool, "score": int, "subject_count": int, "twin_clone_detected": bool, '
        '"finger_anatomy_ok": bool, "facial_coherence_ok": bool, '
        '"prompt_adherence_ok": bool, "identity_match_ok": bool, '
        '"face_bbox": [x0, y0, x1, y1] | null, "face_bboxes": [[x0, y0, x1, y1]], "speaker_faces": {"CharacterName": [x0, y0, x1, y1]}, "defects": [str], '
        '"reroll_recommended": bool, "notes": str}'
    )

    image_descriptions = ["Image 1: Full rendered comic panel."]
    attached_paths: list[Path] = [panel_path]
    if crop_path is not None and crop_path.is_file():
        image_descriptions.append("Image 2: 512x512 native-resolution detail audit crop.")
        attached_paths.append(crop_path)
    for ref_p, ref_lbl in eff_refs:
        image_descriptions.append(
            f"Image {len(attached_paths) + 1}: Character cast reference sheet for {ref_lbl} (verify identity & wardrobe)."
        )
        attached_paths.append(ref_p)

    cast_line = ""
    expected_speaker_keys: list[str] = []
    if slot is not None and slot.character_profile_ids:
        cast_line = f"Expected cast IDs in frame: {', '.join(slot.character_profile_ids)}\n"
        for cid in slot.character_profile_ids:
            cname = (
                project.cast[cid].name.strip()
                if (project is not None and cid in project.cast and project.cast[cid].name.strip())
                else cid
            )
            if cname and cname not in expected_speaker_keys:
                expected_speaker_keys.append(cname)
    cast_bible_block = _format_cast_bible_context(slot, project)

    lettering_lines: list[str] = []
    if slot is not None:
        for b in (slot.balloons or [])[:6]:
            txt = str(b.text or "").strip()
            if txt:
                spk = str(b.speaker or "Character").strip() or "Character"
                lettering_lines.append(f'Balloon ({spk}): "{txt}"')
                if spk.lower() not in {"narrator", "caption", "system"} and spk not in expected_speaker_keys:
                    expected_speaker_keys.append(spk)
        for c in (slot.captions or [])[:4]:
            txt = str(c.text or "").strip()
            if txt:
                lettering_lines.append(f'Caption: "{txt}"')
        for sfx in (slot.sfx or [])[:4]:
            txt = str(sfx.text or "").strip()
            if txt:
                lettering_lines.append(f'SFX: "{txt}"')
    lettering_block = ""
    if lettering_lines:
        lettering_block = (
            "Panel lettering (composited later — check visual/emotional/negative-space coherence, not baked text):\n"
            + "\n".join(f"- {ln}" for ln in lettering_lines)
            + "\n"
        )
    multi_speaker_req = ""
    if panel_type != "environment" and len(expected_speaker_keys) >= 2:
        keys_json = json.dumps(expected_speaker_keys)
        multi_speaker_req = (
            f"Multi-character panel — REQUIRED: populate \"speaker_faces\" using exact keys {keys_json} "
            "mapping EVERY visible character to their normalized face [x0, y0, x1, y1] in Image 1.\n"
        )

    user_text = (
        f"Panel type: {panel_type}\n"
        f"Shot scale: {shot_scale}\n"
        f"{cast_line}"
        f"{cast_bible_block}"
        f"Expected prompt: {prompt_summary}\n"
        f"{lettering_block}"
        f"{multi_speaker_req}"
        f"Attached images:\n- " + "\n- ".join(image_descriptions) + "\n"
        "Evaluate all 6 points strictly and return valid JSON only."
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for img_path in attached_paths:
        _, data_url = _encode_image_to_b64_and_data_url(img_path)
        user_content.append({"type": "image_url", "image_url": {"url": data_url}})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]
    return messages, len(attached_paths)


def _discover_vlm_candidates(
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    *,
    requested_engine_id: str | None = None,
    vlm_model: str | None = None,
) -> tuple[list[tuple[EngineConfig, str]], str | None, str]:
    """
    Discover online enabled writer/both VLM candidates in priority order.
    Returns `(candidates, vlm_warning, status_mode)`.
    """
    cfg = config_manager.load()
    art_mode_active = is_tiiny_art_mode_active()

    raw_req = (vlm_model or "").strip()
    prefix_adapter: str | None = None
    requested_clean = raw_req
    if ":" in raw_req:
        prefix, rest = raw_req.split(":", 1)
        mapped = _PREFIX_TO_ADAPTER.get(prefix.strip().lower())
        if mapped:
            prefix_adapter = mapped
            requested_clean = rest.strip()

    all_writer_engines = [
        eng
        for eng in cfg.engines
        if eng.enabled
        and eng.role in {"writer", "both"}
        and engine_registry.get_writer_adapter(eng.adapter) is not None
    ]

    if requested_engine_id:
        req_eng = config_manager.get_engine(requested_engine_id)
        if req_eng is None:
            raise UnknownEngineError(f"Unknown VLM engine: {requested_engine_id!r}")
        if not req_eng.enabled:
            raise EngineUnavailableError(f"Engine {requested_engine_id!r} is disabled")
        if req_eng.role not in {"writer", "both"}:
            raise EngineUnavailableError(
                f"Engine {requested_engine_id!r} has role={req_eng.role!r} and cannot run VLM QA"
            )
        if req_eng.adapter == "tiiny_ai" and art_mode_active:
            return (
                [],
                "Local NPU is busy generating artwork; AI visual check deferred until artwork finishes.",
                "deferred_tiiny_art_mode",
            )
        all_writer_engines = [req_eng] + [
            e for e in all_writer_engines if e.id != req_eng.id
        ]

    tiiny_skipped_due_to_art_mode = False
    online_writers = 0
    exact_matches: list[tuple[EngineConfig, str]] = []
    req_loaded: list[tuple[EngineConfig, str]] = []
    req_unloaded: list[tuple[EngineConfig, str]] = []
    other_loaded: list[tuple[EngineConfig, str]] = []
    other_unloaded: list[tuple[EngineConfig, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _ordered_engines() -> list[EngineConfig]:
        def _rank(eng: EngineConfig) -> tuple[int, int]:
            pref_rank = 0 if (requested_engine_id and eng.id == requested_engine_id) else 1
            prefix_rank = 0 if (prefix_adapter and eng.adapter == prefix_adapter) else 1
            adapter_rank = _ADAPTER_PRIORITY.get(eng.adapter, 99)
            return (pref_rank, prefix_rank * 10 + adapter_rank)

        return sorted(all_writer_engines, key=_rank)

    for eng in _ordered_engines():
        if eng.adapter == "tiiny_ai" and art_mode_active:
            tiiny_skipped_due_to_art_mode = True
            continue
        try:
            probe = engine_registry.probe(eng)
        except Exception:
            continue
        if not probe.online:
            continue
        online_writers += 1

        extra_vlms = [
            str(m).strip()
            for m in ((eng.extra or {}).get("vlm_models") or [])
            if str(m or "").strip()
        ]
        vlm_models: list[str] = []
        for m in [*(probe.vlm_models or []), *extra_vlms]:
            if m and m not in vlm_models:
                vlm_models.append(m)

        if not vlm_models and requested_clean:
            if any(tok in requested_clean.lower() for tok in _FALLBACK_VLM_VISION_TOKENS) and (
                not probe.models or requested_clean in probe.models
            ):
                vlm_models.append(requested_clean)

        if not vlm_models and eng.default_model:
            default_mid = str(eng.default_model).strip()
            if default_mid and _parse_openai_model_vision(None, default_mid) and (
                not probe.models or default_mid in probe.models
            ):
                vlm_models.append(default_mid)

        if not vlm_models:
            continue

        running_set = set(probe.loaded_models or [])
        details = probe.details or {}
        for key in ("running_vlm_models", "running_chat_models", "running_models"):
            raw_list = details.get(key)
            if isinstance(raw_list, list):
                running_set.update(str(m) for m in raw_list if m)

        if requested_clean and requested_clean in vlm_models:
            pair = (eng.id, requested_clean)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                exact_matches.append((eng, requested_clean))

        is_requested_engine = bool(requested_engine_id and eng.id == requested_engine_id)
        # Prioritize engine.default_model (e.g. abliterated VLM) before other models on the same engine
        ordered_vlm_models = list(vlm_models)
        if eng.default_model and eng.default_model in ordered_vlm_models:
            ordered_vlm_models.remove(eng.default_model)
            ordered_vlm_models.insert(0, eng.default_model)
        for mid in ordered_vlm_models:
            pair = (eng.id, mid)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            is_abliterated_default = bool(
                eng.default_model
                and mid == eng.default_model
                and "abliterated" in mid.lower()
            )
            if mid in running_set or is_abliterated_default:
                if is_requested_engine:
                    req_loaded.append((eng, mid))
                else:
                    other_loaded.append((eng, mid))
            else:
                if is_requested_engine:
                    req_unloaded.append((eng, mid))
                else:
                    other_unloaded.append((eng, mid))

    candidates = [
        *exact_matches,
        *req_loaded,
        *req_unloaded,
        *other_loaded,
        *other_unloaded,
    ]
    if not candidates:
        if art_mode_active and tiiny_skipped_due_to_art_mode:
            return (
                [],
                "Local NPU is busy generating artwork and no other vision engine is available; AI visual check deferred.",
                "deferred_tiiny_art_mode",
            )
        if online_writers == 0:
            return (
                [],
                "No vision-capable AI engine is online; ran basic local image checks only.",
                "local_fallback_offline",
            )
        return (
            [],
            "Connected AI engines do not support vision; ran basic local image checks only.",
            "local_fallback_no_vlm_model",
        )

    warning: str | None = None
    if requested_clean and not exact_matches:
        chosen_model = candidates[0][1]
        warning = (
            f"Model '{requested_clean}' is text-only or unavailable for vision; "
            f"using '{chosen_model}' instead."
        )
    return candidates, warning, "ok"


_CROWD_EXEMPTION_RE = re.compile(
    r"\b(?:"
    r"crowd|crowded|bystander|bystanders|spectator|spectators|audience|"
    r"pedestrian|pedestrians|passerby|passersby|onlooker|onlookers|"
    r"background\s+people|background\s+figures|extras|group\s+of"
    r")\b",
    re.IGNORECASE,
)


_SKIN_CLONE_EXEMPT_STYLE_RE = re.compile(
    r"\b(?:"
    r"pixel\s*art|pixel_art|16[- ]?bit|8[- ]?bit|snes|nes\s+sprite|pixelated|"
    r"stained[- ]?glass|stained_glass|vitrail|mosaic|"
    r"cyanotype|blueprint|technical\s+manual|schematic|"
    r"papercut|paper[- ]?cut|origami|shadowbox|"
    r"ukiyo[- ]?e|woodblock|woodcut|linocut|risograph|sumi[- ]?e|"
    r"art[- _]?deco|art[- _]?nouveau|gilded|gold[- ]?leaf|champagne\s+brass|"
    r"botanical[- _]?illuminated|illuminated\s+codex|parchment|vellum|charcoal|"
    r"claymation|stop[- ]?motion|polymer\s+clay"
    r")\b",
    re.IGNORECASE,
)


def _evaluate_extra_face_clone_gate(
    slot: Slot | None,
    face_bboxes: list[tuple[float, float, float, float]] | None,
    *,
    face_detection_method: str | None = None,
    style_preset: str | None = None,
) -> tuple[bool, int, int]:
    """
    Deterministic check for unexpected extra foreground faces (character clones) on bound slots.
    Returns `(triggered, counted_faces, expected_count)`.
    """
    if slot is None or slot.panel_type == "environment":
        return False, 0, 0
    expected_count = len(slot.character_profile_ids or [])
    if expected_count < 1:
        return False, 0, expected_count
    boxes = list(face_bboxes or [])
    if face_detection_method == "stylized_head_eye_cluster":
        return False, len(boxes), expected_count
    if len(boxes) <= expected_count:
        return False, len(boxes), expected_count

    prompt_parts = [
        *(str(c or "") for c in (slot.chunks or [])),
        str(slot.panel_id or ""),
        str(getattr(slot, "scene_description", "") or ""),
        str(style_preset or ""),
    ]
    prompt_blob = " ".join(p for p in prompt_parts if p.strip())
    if prompt_blob and _CROWD_EXEMPTION_RE.search(prompt_blob):
        return False, len(boxes), expected_count
    # Noisy HSV skin-blob heuristics false-fire on blocky pixel sprites, glowing fire/stone,
    # stained-glass tesserae, and craft cardstock; real Haar/YuNet/VLM face boxes still gate clones.
    if face_detection_method == "skin_focal_cluster" and prompt_blob and _SKIN_CLONE_EXEMPT_STYLE_RE.search(prompt_blob):
        return False, len(boxes), expected_count

    areas = sorted(
        (
            max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
            for b in boxes
        ),
        reverse=True,
    )
    primary_area = areas[expected_count - 1]
    is_skin_heuristic = face_detection_method == "skin_focal_cluster"
    counted_faces = expected_count + sum(
        1
        for area in areas[expected_count:]
        if not (
            (area < 0.25 * primary_area and area < 0.015)
            or (is_skin_heuristic and area < 0.028)
        )
    )
    return counted_faces > expected_count, counted_faces, expected_count


_INTENTIONAL_SIGNAGE_RE = re.compile(
    r"\b(?:sign\s+reading|neon\s+sign|street\s+sign|marquee|plaque|billboard|"
    r"newspaper|headline|poster|banner\s+reading|book\s+cover|nameplate|"
    r"license\s+plate|scoreboard|storefront\s+sign|menu\s+board|clock\s+face)\b",
    re.IGNORECASE,
)


def _slot_expects_diegetic_signage(slot: Slot | None) -> bool:
    if slot is None:
        return False
    blob = " ".join(str(c or "") for c in (slot.chunks or []))
    return bool(_INTENTIONAL_SIGNAGE_RE.search(blob))


_BLUEPRINT_SCHEMATIC_STYLE_RE = re.compile(
    r"\b(?:blueprint|cyanotype|schematic|technical\s+manual|cutaway|diagram|cad|architectural\s+plan)\b",
    re.IGNORECASE,
)

_HIGH_CONTRAST_PRINT_STYLE_RE = re.compile(
    r"\b(?:woodcut|linocut|relief\s+print|block\s+print|engraving|charcoal|crosshatch|etching|sumi-e)\b",
    re.IGNORECASE,
)


def _slot_is_blueprint_schematic(slot: Slot | None, style_preset: str | None = None) -> bool:
    preset_low = str(style_preset or "").strip().lower()
    if preset_low in {"blueprint_cyber_manual", "blueprint", "cyanotype"}:
        return True
    if slot is None:
        return False
    blob = " ".join(str(c or "") for c in (slot.chunks or []))
    return bool(_BLUEPRINT_SCHEMATIC_STYLE_RE.search(blob))


def _slot_is_high_contrast_carved_print(slot: Slot | None, style_preset: str | None = None) -> bool:
    preset_low = str(style_preset or "").strip().lower()
    if preset_low in {
        "woodcut_linocut_noir",
        "woodcut",
        "linocut",
        "chiaroscuro_charcoal_sketch",
        "charcoal",
        "sumie_brush_scroll",
    }:
        return True
    if slot is None:
        return False
    blob = " ".join(str(c or "") for c in (slot.chunks or []))
    return bool(_HIGH_CONTRAST_PRINT_STYLE_RE.search(blob))


def _run_panel_ocr_audit(
    *,
    image_path: Path,
    slot: Slot | None,
    config_manager: ConfigManager | None,
    engine_registry: EngineRegistry | None,
    priority: Literal["interactive", "background"] = "interactive",
    style_preset: str | None = None,
) -> dict[str, Any]:
    """Run optional resident Tiiny PP-OCRv6 baked-text/subtitle inspection on a raw panel."""
    empty: dict[str, Any] = {
        "ran": False,
        "ocr_model": None,
        "detected_texts": [],
        "boxes": [],
        "has_bottom_subtitle": False,
        "has_baked_text": False,
    }
    if config_manager is None or engine_registry is None:
        return empty
    if is_tiiny_art_mode_active():
        return empty

    tiiny_engines = [
        e for e in config_manager.load().engines if e.enabled and e.adapter == "tiiny_ai"
    ]
    if not tiiny_engines:
        return empty

    ocr_adapter = engine_registry.get_writer_adapter("tiiny_ai") or engine_registry.get_image_adapter("tiiny_ai")
    if ocr_adapter is None or not hasattr(ocr_adapter, "ocr_image"):
        return empty

    res: dict[str, Any] | None = None
    for eng in tiiny_engines:
        try:
            res = ocr_adapter.ocr_image(eng, image_path, priority=priority, timeout=20.0)
            break
        except Exception:
            continue
    if not isinstance(res, dict):
        return empty

    allows_signage = _slot_expects_diegetic_signage(slot)
    is_blueprint_style = _slot_is_blueprint_schematic(slot, style_preset=style_preset)
    is_carved_print_style = _slot_is_high_contrast_carved_print(slot, style_preset=style_preset)
    img_w = max(1, int(res.get("width") or 1))
    img_h = max(1, int(res.get("height") or 1))
    detected_texts: list[str] = []
    boxes: list[tuple[float, float, float, float]] = []
    has_bottom_subtitle = False
    has_baked_text = False

    for line in list(res.get("lines") or []):
        if not isinstance(line, dict):
            continue
        raw_txt = str(line.get("text") or "").strip()
        alnum = re.sub(r"[^A-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]+", "", raw_txt)
        if len(alnum) < 2:
            continue
        try:
            conf = float(line.get("score") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        norm_box = line.get("norm_box")
        valid_box: tuple[float, float, float, float] | None = None
        if isinstance(norm_box, (list, tuple)) and len(norm_box) == 4:
            try:
                bx0, by0, bx1, by1 = (float(norm_box[0]), float(norm_box[1]), float(norm_box[2]), float(norm_box[3]))
                if 0.0 <= bx0 < bx1 <= 1.0 and 0.0 <= by0 < by1 <= 1.0:
                    valid_box = (round(bx0, 4), round(by0, 4), round(bx1, 4), round(by1, 4))
            except (TypeError, ValueError):
                valid_box = None

        norm_w = (valid_box[2] - valid_box[0]) if valid_box is not None else 0.0
        norm_h = (valid_box[3] - valid_box[1]) if valid_box is not None else 0.0
        px_aspect = ((norm_w * img_w) / max(1.0, norm_h * img_h)) if valid_box is not None else 0.0

        # Reject tall vertical clothing-fold / crosshatch blobs (e.g. 2-letter 'WO' over 30% panel height)
        is_tall_vertical_glyph_noise = bool(
            valid_box is not None and norm_h >= 0.22 and px_aspect < 1.2 and len(alnum) <= 3
        )
        # On carved woodcut/charcoal prints, reject razor-thin bottom-edge corner gouge slivers (<=2.4% height at y0>=0.965)
        is_carved_edge_sliver = bool(
            is_carved_print_style
            and valid_box is not None
            and valid_box[1] >= 0.965
            and norm_h <= 0.025
            and norm_w <= 0.16
            and (valid_box[0] >= 0.72 or valid_box[2] <= 0.28)
        )
        if is_tall_vertical_glyph_noise or is_carved_edge_sliver:
            continue

        is_bottom_band = bool(
            valid_box is not None
            and (valid_box[1] >= 0.72 or (valid_box[3] >= 0.84 and norm_w >= 0.14 and norm_h <= 0.22))
        )
        # Standard high-confidence bottom subtitles OR lower-confidence horizontal pseudo-glyph
        # banners/subtitles (4+ glyphs spanning >=14% width with horizontal text-strip aspect >=2.0).
        is_bottom_pseudo_strip = bool(
            is_bottom_band
            and len(alnum) >= 4
            and conf >= 0.25
            and norm_w >= 0.14
            and px_aspect >= 2.0
        )
        if is_bottom_band and (conf >= 0.55 or is_bottom_pseudo_strip):
            has_bottom_subtitle = True
            has_baked_text = True
            detected_texts.append(raw_txt)
            if valid_box is not None:
                boxes.append(valid_box)
        elif not allows_signage and conf >= 0.62 and len(alnum) >= 3:
            if is_blueprint_style:
                # Blueprint/cyanotype drafting linework frequently produces short callout fragments
                # (e.g. "FIG 1", "MK-IV", "A1", "04") or grid-line hallucinations; only flag genuine
                # high-confidence multi-word prose blocks (>= 2 words, >= 8 alnum chars, conf >= 0.86).
                word_tokens = [w for w in re.findall(r"[A-Za-z]{2,}", raw_txt)]
                if not (conf >= 0.86 and len(alnum) >= 8 and len(word_tokens) >= 2):
                    continue
            elif is_carved_print_style:
                # High-contrast woodcut/linocut/charcoal crosshatching occasionally produces short
                # 2-4 char pseudo-glyph detections; require either >= 4 alnum chars with conf >= 0.80
                # or multi-word text to avoid false-positive inpainting over clean carved art.
                word_tokens = [w for w in re.findall(r"[A-Za-z]{2,}", raw_txt)]
                if not ((conf >= 0.80 and len(alnum) >= 4) or (conf >= 0.72 and len(word_tokens) >= 2)):
                    continue
            has_baked_text = True
            detected_texts.append(raw_txt)
            if valid_box is not None:
                boxes.append(valid_box)

    return {
        "ran": True,
        "ocr_model": str(res.get("model") or "") or None,
        "detected_texts": detected_texts[:12],
        "boxes": boxes[:12],
        "has_bottom_subtitle": has_bottom_subtitle,
        "has_baked_text": has_baked_text,
    }


def audit_panel_image(
    *,
    image_path: Path,
    crop_path: Path | None = None,
    slot: Slot | None = None,
    project: ProjectState | None = None,
    project_dir: Path | None = None,
    config_manager: ConfigManager | None = None,
    engine_registry: EngineRegistry | None = None,
    use_vlm: bool = True,
    vlm_model: str | None = None,
    vlm_engine_id: str | None = None,
    priority: Literal["interactive", "background"] = "interactive",
    defer_vlm: bool = False,
    use_ocr: bool = True,
) -> VlmQaReport:
    """Run deterministic CV checks + optional 6-point multimodal VLM QA audit."""
    cv = compute_image_cv_metrics(image_path, slot)
    defects: list[str] = list(cv["defects"])
    passed = len(defects) == 0
    score = 92 if passed else 20
    reroll_recommended = not passed
    notes = ""

    finger_anatomy_ok = True
    facial_coherence_ok = True
    prompt_adherence_ok = True
    identity_match_ok = True

    face_bbox = cv["face_bbox"]
    eye_band_bbox = cv["eye_band_bbox"]
    all_face_bboxes = cv["all_face_bboxes"]
    all_eye_band_bboxes = cv["all_eye_band_bboxes"]
    speaker_face_bboxes: dict[str, tuple[float, float, float, float]] = {}
    tail_target = cv["tail_target"]
    face_method = cv["face_detection_method"]
    face_confidence = cv["face_confidence"]
    recommended_crop_center = cv["recommended_crop_center"]

    proj_style_preset = getattr(project, "style_preset", None) if project is not None else None
    cv_clone_triggered, cv_counted_faces, cv_expected_faces = _evaluate_extra_face_clone_gate(
        slot,
        all_face_bboxes,
        face_detection_method=face_method,
        style_preset=proj_style_preset,
    )
    if cv_clone_triggered:
        if "unexpected_extra_faces_cv" not in defects:
            defects.append("unexpected_extra_faces_cv")
        passed = False
        facial_coherence_ok = False
        reroll_recommended = True
        score = min(score, 48)
        notes = (
            f"Detected {cv_counted_faces} prominent face(s) for {cv_expected_faces} "
            "expected character(s); possible duplicate character or extra foreground figure."
        )

    vlm_mode = "deterministic_local"
    chosen_vlm_model: str | None = None
    vlm_warning: str | None = None

    if use_vlm:
        if defer_vlm:
            vlm_mode = "deferred_tiiny_art_mode"
            vlm_warning = "AI visual check deferred while local NPU is generating artwork; ran basic local image checks only."
        elif config_manager is None or engine_registry is None:
            vlm_mode = "local_fallback_offline"
            vlm_warning = "AI vision engine unavailable; ran basic local image checks only."
        else:
            candidates, disc_warning, status_mode = _discover_vlm_candidates(
                config_manager,
                engine_registry,
                requested_engine_id=vlm_engine_id,
                vlm_model=vlm_model,
            )
            vlm_warning = disc_warning
            if status_mode != "ok":
                vlm_mode = status_mode
            else:
                ref_sheets = _resolve_cast_reference_sheets(slot, project, project_dir, max_sheets=3)
                messages, _ = build_vlm_critic_messages(
                    panel_path=image_path,
                    crop_path=crop_path,
                    slot=slot,
                    reference_sheets=ref_sheets,
                    project=project,
                )
                last_err: Exception | None = None
                parsed_vlm: dict[str, Any] | None = None
                used_engine: EngineConfig | None = None
                used_model_id: str | None = None

                for eng, model_id in candidates:
                    if eng.adapter == "tiiny_ai" and is_tiiny_art_mode_active():
                        continue
                    adapter = engine_registry.get_writer_adapter(eng.adapter)
                    if adapter is None:
                        continue
                    try:
                        qwen4_tiiny = eng.adapter == "tiiny_ai" and is_qwen4_model_id(model_id)
                        chat_call_kwargs: dict[str, Any] = {
                            "model": model_id,
                            "temperature": 0.15,
                            "max_tokens": 2048 if qwen4_tiiny else 1536,
                            "priority": priority,
                            "json_mode": (eng.adapter in {"ollama", "openai_compat", "openrouter", "mlx_local"}),
                        }
                        if qwen4_tiiny:
                            chat_call_kwargs["reasoning_effort"] = "low"
                        else:
                            chat_call_kwargs["enable_thinking"] = False
                        reply = adapter.chat(
                            eng,
                            messages,
                            **chat_call_kwargs,
                        )
                        raw_text = str(reply.get("content") or reply.get("raw_content") or "")
                        parsed_vlm = extract_json_object(raw_text)
                        used_engine = eng
                        used_model_id = str(reply.get("model") or model_id)
                        break
                    except TiinyBusyError as exc:
                        last_err = exc
                        continue
                    except Exception as exc:
                        last_err = exc
                        continue

                if parsed_vlm is None or used_engine is None:
                    if is_tiiny_art_mode_active() and isinstance(last_err, TiinyBusyError):
                        vlm_mode = "deferred_tiiny_art_mode"
                        vlm_warning = str(last_err)
                    else:
                        vlm_mode = "local_fallback_after_vlm_error"
                        vlm_warning = (
                            f"AI visual check failed ({last_err}); ran basic local image checks only."
                            if last_err
                            else "AI visual check failed; ran basic local image checks only."
                        )
                else:
                    vlm_mode = _VLM_MODE_BY_ADAPTER.get(used_engine.adapter, "openai_compat_vlm")
                    chosen_vlm_model = used_model_id

                    finger_anatomy_ok = _coerce_vlm_bool(parsed_vlm.get("finger_anatomy_ok"), True)
                    facial_coherence_ok = _coerce_vlm_bool(parsed_vlm.get("facial_coherence_ok"), True)
                    prompt_adherence_ok = _coerce_vlm_bool(parsed_vlm.get("prompt_adherence_ok"), True)
                    identity_match_ok = _coerce_vlm_bool(parsed_vlm.get("identity_match_ok"), True)
                    twin_clone_detected = _coerce_vlm_bool(parsed_vlm.get("twin_clone_detected"), False)

                    raw_vlm_defects = parsed_vlm.get("defects")
                    if isinstance(raw_vlm_defects, list):
                        for item in raw_vlm_defects:
                            s = str(item or "").strip()
                            if s and s not in defects:
                                defects.append(s)

                    if twin_clone_detected:
                        prompt_adherence_ok = False
                        if "duplicate_character_clone_detected" not in defects:
                            defects.append("duplicate_character_clone_detected")

                    # Catch VLM self-contradictions (e.g., citing split-screen or cloned characters while returning pass=true)
                    if prompt_adherence_ok and any(
                        _CRITICAL_ADHERENCE_DEFECT_RE.search(d) for d in defects
                    ):
                        prompt_adherence_ok = False

                    if not prompt_adherence_ok and "prompt_adherence_mismatch" not in defects:
                        defects.append("prompt_adherence_mismatch")
                    if not identity_match_ok and "character_identity_drift" not in defects:
                        defects.append("character_identity_drift")

                    raw_score = parsed_vlm.get("score")
                    if raw_score is None or isinstance(raw_score, bool):
                        vlm_score = score
                    else:
                        try:
                            raw_score_float = float(raw_score)
                            if not math.isfinite(raw_score_float):
                                vlm_score = score
                            else:
                                vlm_score = int(round(raw_score_float))
                        except (TypeError, ValueError, OverflowError, ArithmeticError):
                            vlm_score = score
                    vlm_score = max(0, min(100, vlm_score))
                    if "blank_or_flat_canvas" in cv["defects"]:
                        score = min(vlm_score, 20)
                    elif not cv["latent_aligned_64px"]:
                        score = min(vlm_score, 45)
                    else:
                        score = vlm_score

                    raw_pass = parsed_vlm.get("pass")
                    if raw_pass is None:
                        raw_pass = parsed_vlm.get("passed")
                    passed = _coerce_vlm_bool(raw_pass, True) and (len(cv["defects"]) == 0)
                    raw_notes = parsed_vlm.get("notes")
                    notes = "" if raw_notes is None else str(raw_notes).strip()

                    panel_img_size = (int(cv.get("width") or 0), int(cv.get("height") or 0))
                    vlm_scale_hint = _infer_vlm_bbox_scale_hint(parsed_vlm)
                    raw_vlm_fb = parsed_vlm.get("face_bbox")
                    valid_vlm_fb = _parse_valid_norm_rect(
                        raw_vlm_fb, img_size=panel_img_size, scale_hint=vlm_scale_hint
                    )
                    raw_vlm_fbs = parsed_vlm.get("face_bboxes") or parsed_vlm.get("all_face_bboxes")
                    valid_vlm_fbs: list[tuple[float, float, float, float]] = []
                    if isinstance(raw_vlm_fbs, list):
                        for item in raw_vlm_fbs:
                            parsed_r = _parse_valid_norm_rect(
                                item, img_size=panel_img_size, scale_hint=vlm_scale_hint
                            )
                            if parsed_r is not None and parsed_r not in valid_vlm_fbs:
                                valid_vlm_fbs.append(parsed_r)
                    raw_spk_faces = parsed_vlm.get("speaker_faces") or parsed_vlm.get("speaker_face_bboxes")
                    if isinstance(raw_spk_faces, dict):
                        for spk_k, spk_v in raw_spk_faces.items():
                            clean_sk = str(spk_k or "").strip()
                            parsed_sr = _parse_valid_norm_rect(
                                spk_v, img_size=panel_img_size, scale_hint=vlm_scale_hint
                            )
                            if clean_sk and parsed_sr is not None:
                                speaker_face_bboxes[clean_sk] = parsed_sr
                                if parsed_sr not in valid_vlm_fbs:
                                    valid_vlm_fbs.append(parsed_sr)
                    if valid_vlm_fb is not None and valid_vlm_fb not in valid_vlm_fbs:
                        valid_vlm_fbs.insert(0, valid_vlm_fb)

                    # Targeted 1-retry when a multi-character VLM audit omits speaker_faces or misses a face
                    if (
                        slot is not None
                        and slot.panel_type != "environment"
                        and len(slot.character_profile_ids) >= 2
                        and (not speaker_face_bboxes or len(valid_vlm_fbs) < len(slot.character_profile_ids))
                        and used_engine is not None
                        and used_model_id is not None
                        and not (used_engine.adapter == "tiiny_ai" and is_tiiny_art_mode_active())
                    ):
                        retry_adp = engine_registry.get_writer_adapter(used_engine.adapter)
                        if retry_adp is not None:
                            expected_names = [
                                (
                                    project.cast[cid].name.strip()
                                    if (project is not None and cid in project.cast and project.cast[cid].name.strip())
                                    else cid
                                )
                                for cid in slot.character_profile_ids
                            ]
                            try:
                                _, panel_data_url = _encode_image_to_b64_and_data_url(image_path)
                                retry_msgs = [
                                    {
                                        "role": "system",
                                        "content": (
                                            "Locate every visible character's face in this comic panel. "
                                            'Respond ONLY with JSON: {"face_bboxes": [[x0, y0, x1, y1], ...], '
                                            '"speaker_faces": {"CharacterName": [x0, y0, x1, y1]}} '
                                            "with normalized 0..1 coordinates."
                                        ),
                                    },
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": (
                                                    f"Expected characters in frame: {json.dumps(expected_names)}. "
                                                    "Return exact normalized [x0, y0, x1, y1] face boxes for every visible character."
                                                ),
                                            },
                                            {"type": "image_url", "image_url": {"url": panel_data_url}},
                                        ],
                                    },
                                ]
                                retry_reply = retry_adp.chat(
                                    used_engine,
                                    retry_msgs,
                                    model=used_model_id,
                                    temperature=0.1,
                                    max_tokens=512,
                                    priority=priority,
                                    json_mode=(used_engine.adapter in {"ollama", "openai_compat", "openrouter", "mlx_local"}),
                                    enable_thinking=False,
                                )
                                retry_parsed = extract_json_object(
                                    str(retry_reply.get("content") or retry_reply.get("raw_content") or "")
                                )
                                if isinstance(retry_parsed, dict):
                                    retry_scale_hint = _infer_vlm_bbox_scale_hint(retry_parsed)
                                    r_spk = retry_parsed.get("speaker_faces") or retry_parsed.get("speaker_face_bboxes")
                                    if isinstance(r_spk, dict):
                                        for sk, sv in r_spk.items():
                                            clean_sk = str(sk or "").strip()
                                            pr = _parse_valid_norm_rect(
                                                sv, img_size=panel_img_size, scale_hint=retry_scale_hint
                                            )
                                            if clean_sk and pr is not None:
                                                speaker_face_bboxes[clean_sk] = pr
                                                if pr not in valid_vlm_fbs:
                                                    valid_vlm_fbs.append(pr)
                                    r_fbs = retry_parsed.get("face_bboxes") or retry_parsed.get("all_face_bboxes")
                                    if isinstance(r_fbs, list):
                                        for item in r_fbs:
                                            pr = _parse_valid_norm_rect(
                                                item, img_size=panel_img_size, scale_hint=retry_scale_hint
                                            )
                                            if pr is not None and pr not in valid_vlm_fbs:
                                                valid_vlm_fbs.append(pr)
                            except Exception:
                                pass

                    # On multi-character panels, preserve non-overlapping secondary CV faces if VLM only returned 1 face
                    if (
                        len(valid_vlm_fbs) == 1
                        and slot is not None
                        and len(slot.character_profile_ids) >= 2
                        and len(all_face_bboxes) >= 2
                    ):
                        primary_fb = valid_vlm_fbs[0]
                        for cv_fb in all_face_bboxes:
                            ix0 = max(primary_fb[0], cv_fb[0])
                            iy0 = max(primary_fb[1], cv_fb[1])
                            ix1 = min(primary_fb[2], cv_fb[2])
                            iy1 = min(primary_fb[3], cv_fb[3])
                            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                            cv_area = max(1e-6, (cv_fb[2] - cv_fb[0]) * (cv_fb[3] - cv_fb[1]))
                            if inter / cv_area < 0.25:
                                valid_vlm_fbs.append(cv_fb)
                                if len(valid_vlm_fbs) >= len(slot.character_profile_ids):
                                    break

                    if valid_vlm_fbs:
                        try:
                            with Image.open(image_path) as im:
                                rgb = im.convert("RGB")
                            try:
                                vlm_det = _detect_faces_rgb(
                                    rgb,
                                    {
                                        "face_bbox": list(valid_vlm_fbs[0]),
                                        "face_bboxes": [list(r) for r in valid_vlm_fbs],
                                    },
                                )
                            finally:
                                rgb.close()
                            face_bbox = _parse_valid_norm_rect(vlm_det.get("face_bbox")) or valid_vlm_fbs[0]
                            eye_band_bbox = _parse_valid_norm_rect(vlm_det.get("eye_band_bbox"))
                            all_face_bboxes = [
                                r
                                for item in (vlm_det.get("all_face_bboxes") or valid_vlm_fbs)
                                if (r := _parse_valid_norm_rect(item)) is not None
                            ]
                            all_eye_band_bboxes = [
                                r
                                for item in (vlm_det.get("all_eye_band_bboxes") or [])
                                if (r := _parse_valid_norm_rect(item)) is not None
                            ]
                            tail_target = _parse_valid_norm_point(vlm_det.get("tail_target"))
                            face_method = "vlm_critic"
                            face_confidence = 0.96
                            recommended_crop_center = _crop_center_from_bbox(face_bbox)
                        except Exception:
                            pass

                    reroll_recommended = (
                        _coerce_vlm_bool(parsed_vlm.get("reroll_recommended"), False)
                        or (not passed)
                        or (not finger_anatomy_ok)
                        or (not facial_coherence_ok)
                        or (not prompt_adherence_ok)
                        or (not identity_match_ok)
                        or (score < 70)
                    )

    post_clone_triggered, post_counted_faces, post_expected_faces = _evaluate_extra_face_clone_gate(
        slot,
        all_face_bboxes,
        face_detection_method=face_method,
        style_preset=proj_style_preset,
    )
    if post_clone_triggered and "unexpected_extra_faces_cv" not in defects:
        defects.append("unexpected_extra_faces_cv")
    if "unexpected_extra_faces_cv" in defects:
        passed = False
        facial_coherence_ok = False
        reroll_recommended = True
        score = min(score, 48)
        eff_counted = post_counted_faces if post_clone_triggered else cv_counted_faces
        eff_expected = post_expected_faces if post_clone_triggered else cv_expected_faces
        if "prominent face(s)" not in notes:
            clone_diag = (
                f"Detected {eff_counted} prominent face(s) for {eff_expected} "
                "expected character(s); possible duplicate character or extra foreground figure."
            )
            notes = f"{notes} {clone_diag}".strip() if notes else clone_diag

    ocr_baked_text_detected = False
    ocr_detected_texts: list[str] = []
    ocr_boxes: list[tuple[float, float, float, float]] = []
    ocr_model: str | None = None

    if use_ocr and not defer_vlm:
        ocr_res = _run_panel_ocr_audit(
            image_path=image_path,
            slot=slot,
            config_manager=config_manager,
            engine_registry=engine_registry,
            priority=priority,
            style_preset=proj_style_preset,
        )
        if ocr_res.get("ran"):
            ocr_model = ocr_res.get("ocr_model")
            ocr_detected_texts = list(ocr_res.get("detected_texts") or [])
            ocr_boxes = list(ocr_res.get("boxes") or [])
            if ocr_res.get("has_bottom_subtitle"):
                ocr_baked_text_detected = True
                if "baked_subtitle_ocr" not in defects:
                    defects.append("baked_subtitle_ocr")
                passed = False
                reroll_recommended = True
                score = min(score, 58)
                sample_txt = ", ".join(repr(t) for t in ocr_detected_texts[:3])
                ocr_note = f"OCR ({ocr_model or 'PP-OCR'}) detected unwanted bottom subtitle text: {sample_txt}."
                notes = f"{notes} {ocr_note}".strip() if notes else ocr_note
            elif ocr_res.get("has_baked_text"):
                ocr_baked_text_detected = True
                if "baked_text_ocr" not in defects:
                    defects.append("baked_text_ocr")
                passed = False
                reroll_recommended = True
                score = min(score, 64)
                sample_txt = ", ".join(repr(t) for t in ocr_detected_texts[:3])
                ocr_note = f"OCR ({ocr_model or 'PP-OCR'}) detected baked-in panel text/gibberish: {sample_txt}."
                notes = f"{notes} {ocr_note}".strip() if notes else ocr_note

    return VlmQaReport(
        passed=passed,
        score=score,
        vlm_mode=vlm_mode,
        vlm_model=chosen_vlm_model,
        vlm_warning=vlm_warning,
        finger_anatomy_ok=finger_anatomy_ok,
        facial_coherence_ok=facial_coherence_ok,
        prompt_adherence_ok=prompt_adherence_ok,
        identity_match_ok=identity_match_ok,
        width=cv["width"],
        height=cv["height"],
        latent_aligned_64px=cv["latent_aligned_64px"],
        mean_luma=cv["mean_luma"],
        std_luma=cv["std_luma"],
        edge_energy=cv["edge_energy"],
        face_bbox=face_bbox,
        eye_band_bbox=eye_band_bbox,
        all_face_bboxes=all_face_bboxes,
        all_eye_band_bboxes=all_eye_band_bboxes,
        speaker_face_bboxes=speaker_face_bboxes,
        tail_target=tail_target,
        face_detection_method=face_method,
        face_confidence=face_confidence,
        recommended_crop_center=recommended_crop_center,
        ocr_baked_text_detected=ocr_baked_text_detected,
        ocr_detected_texts=ocr_detected_texts,
        ocr_boxes=ocr_boxes,
        ocr_model=ocr_model,
        defects=defects,
        reroll_recommended=reroll_recommended,
        notes=notes,
    )


def run_slot_qa(
    *,
    slug: str,
    slot_id_or_panel_id: str,
    req: SlotQaRequest,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    engine_registry: EngineRegistry,
    render_service: RenderService,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Audit active render on a slot and optionally execute bounded auto-rerolls."""
    clean_slug = validate_slug(slug)
    project = project_store.get_project(clean_slug)
    page, slot = project_store.resolve_slot(
        project, slot_id_or_panel_id, page_number=req.page_number
    )
    target_rid = str(getattr(req, "render_id", None) or "").strip() or slot.active_render_id
    active_render = next(
        (r for r in slot.renders if r.render_id == target_rid),
        slot.renders[-1] if slot.renders else None,
    )
    if active_render is None:
        raise FileNotFoundError(
            f"Slot {slot.panel_id} has no rendered image to audit."
        )

    pdir = project_store.project_dir(clean_slug)
    active_img_path = resolve_safe_repo_path(active_render.image_path, pdir)
    if active_img_path is None:
        raise PermissionError("Active render image path escapes project root")
    if not active_img_path.is_file():
        raise FileNotFoundError(
            f"Active render image not found: {active_render.image_path}"
        )

    if req.auto_reroll and (slot.locked or slot.approval_state == "approved") and not req.override_locked:
        raise SlotLockedError(
            f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to auto-reroll."
        )

    vlm_engine_id: str | None = None
    image_engine_id: str | None = None
    if req.engine_id:
        req_eng = config_manager.get_engine(req.engine_id)
        if req_eng is None:
            raise UnknownEngineError(f"Unknown engine: {req.engine_id!r}")
        if req_eng.role == "image":
            if req.auto_reroll and not req_eng.enabled:
                raise EngineUnavailableError(f"Engine {req.engine_id!r} is disabled")
            image_engine_id = req_eng.id
        elif req_eng.role == "writer":
            if req.use_vlm and not req_eng.enabled:
                raise EngineUnavailableError(f"Engine {req.engine_id!r} is disabled")
            vlm_engine_id = req_eng.id
        else:
            if (req.auto_reroll or req.use_vlm) and not req_eng.enabled:
                raise EngineUnavailableError(f"Engine {req.engine_id!r} is disabled")
            vlm_engine_id = req_eng.id
            image_engine_id = req_eng.id

    crop_path = (
        resolve_safe_repo_path(active_render.crop_512_path, pdir)
        if active_render.crop_512_path
        else None
    )
    if crop_path is None:
        crop_path = pdir / "crops" / f"{slot.panel_id}_crop_{active_render.render_id}.png"

    staged_crop_tmp_paths: list[Path] = []
    init_tmp_crop: Path | None = None
    staged_crop_path: Path | None = None
    try:
        if crop_path.is_file():
            audit_crop_path = crop_path
        else:
            init_tmp_crop = pdir / "crops" / f".tmp_{slot.panel_id}_{uuid4().hex[:8]}.png"
            staged_crop_tmp_paths.append(init_tmp_crop)
            try:
                extract_512_audit_crop(active_img_path, slot.crop_center, init_tmp_crop)
            except (ValueError, UnidentifiedImageError, OSError) as exc:
                raise QaImageValidationError(str(exc)) from exc
            audit_crop_path = init_tmp_crop

        qa_report = audit_panel_image(
            image_path=active_img_path,
            crop_path=audit_crop_path,
            slot=slot,
            project=project,
            project_dir=pdir,
            config_manager=config_manager,
            engine_registry=engine_registry,
            use_vlm=req.use_vlm,
            vlm_model=req.vlm_model,
            vlm_engine_id=vlm_engine_id,
        )

        can_update_crop = (not slot.locked and slot.approval_state != "approved") or req.override_locked
        best_crop_center = slot.crop_center
        crop_auto_aligned = False
        if qa_report.face_bbox is not None and _is_default_crop_center(slot.crop_center) and can_update_crop:
            best_crop_center = qa_report.recommended_crop_center
            crop_auto_aligned = True
            staged_crop_path = pdir / "crops" / f".staged_{slot.panel_id}_{uuid4().hex[:8]}.png"
            staged_crop_tmp_paths.append(staged_crop_path)
            try:
                extract_512_audit_crop(active_img_path, best_crop_center, staged_crop_path)
            except (ValueError, UnidentifiedImageError, OSError) as exc:
                raise QaImageValidationError(str(exc)) from exc

        reroll_history: list[dict[str, Any]] = [
            {
                "attempt": 1,
                "render_id": active_render.render_id,
                "seed": active_render.seed,
                "score": qa_report.score,
                "passed": qa_report.passed,
                "reroll_recommended": qa_report.reroll_recommended,
                "defects": list(qa_report.defects),
                "vlm_mode": qa_report.vlm_mode,
            }
        ]

        best_score = qa_report.score
        best_report = qa_report
        best_candidate: dict[str, Any] | None = None
        rerolled = False
        clamped_max_rerolls = max(0, min(3, int(req.max_rerolls)))

        if (
            req.auto_reroll
            and (not qa_report.passed or qa_report.reroll_recommended)
            and clamped_max_rerolls > 0
        ):
            img_engine, img_adapter = render_service._resolve_engine(image_engine_id, slot, project)
            explicit_img_model = slot.model
            chosen_img_model = explicit_img_model or img_engine.default_model
            if (
                img_engine.adapter == "tiiny_ai"
                and chosen_img_model
                and not render_service._is_tiiny_image_model_name(chosen_img_model)
            ):
                chosen_img_model = None
            chosen_img_model = render_service._resolve_auto_reference_model(
                engine=img_engine,
                slot=slot,
                project=project,
                pdir=pdir,
                chosen_model=chosen_img_model,
                explicit_model=explicit_img_model,
            )
            max_total_attempts = (
                min(1 + clamped_max_rerolls, 2)
                if is_qwen21_model(chosen_img_model)
                else (1 + clamped_max_rerolls)
            )
            base_seed = (
                active_render.seed
                if active_render.seed is not None
                else (slot.seed if slot.seed is not None else 888201)
            )
            temp_paths: list[Path] = []
            executed_protected_render = False
            try:
                for attempt_idx in range(1, max_total_attempts):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RenderCancelledError("Auto-reroll cancelled")

                    cand_seed = int(base_seed) + attempt_idx * int(req.seed_bump)
                    tmp_tag = uuid4().hex[:6]
                    cand_render_id = f"ren_{uuid4().hex[:10]}"
                    cand_job_id = f"qa_{uuid4().hex[:8]}"
                    cand_panel_path = pdir / "panels" / f"{slot.panel_id}_try_{attempt_idx}_{tmp_tag}.png"
                    cand_crop_path = pdir / "crops" / f"{slot.panel_id}_crop_try_{attempt_idx}_{tmp_tag}.png"
                    temp_paths.extend([cand_panel_path, cand_crop_path])

                    cand_result = render_service._execute_candidate_render(
                        slug=clean_slug,
                        page=page,
                        slot=slot,
                        project=project,
                        pdir=pdir,
                        engine=img_engine,
                        adapter=img_adapter,
                        chosen_model=chosen_img_model,
                        model_explicit=bool(explicit_img_model),
                        render_id=cand_render_id,
                        job_id=cand_job_id,
                        out_path=cand_panel_path,
                        seed=cand_seed,
                        cancel_event=cancel_event,
                    )
                    executed_protected_render = True

                    try:
                        extract_512_audit_crop(cand_result.image_path, slot.crop_center, cand_crop_path)
                    except (ValueError, UnidentifiedImageError, OSError) as exc:
                        raise QaImageValidationError(str(exc)) from exc
                    cand_report = audit_panel_image(
                        image_path=cand_result.image_path,
                        crop_path=cand_crop_path,
                        slot=slot,
                        project=project,
                        project_dir=pdir,
                        config_manager=config_manager,
                        engine_registry=engine_registry,
                        use_vlm=req.use_vlm,
                        vlm_model=req.vlm_model,
                        vlm_engine_id=vlm_engine_id,
                    )

                    cand_crop_center = slot.crop_center
                    if (
                        cand_report.face_bbox is not None
                        and _is_default_crop_center(slot.crop_center)
                        and can_update_crop
                    ):
                        cand_crop_center = cand_report.recommended_crop_center

                    reroll_history.append(
                        {
                            "attempt": attempt_idx + 1,
                            "render_id": cand_render_id,
                            "seed": cand_seed,
                            "score": cand_report.score,
                            "passed": cand_report.passed,
                            "reroll_recommended": cand_report.reroll_recommended,
                            "defects": list(cand_report.defects),
                            "vlm_mode": cand_report.vlm_mode,
                        }
                    )

                    if (cand_report.passed, cand_report.score) >= (
                        best_report.passed,
                        best_score,
                    ):
                        best_score = cand_report.score
                        best_report = cand_report
                        best_candidate = {
                            "result": cand_result,
                            "panel_path": cand_result.image_path,
                            "render_id": cand_render_id,
                            "job_id": cand_job_id,
                            "crop_center": cand_crop_center,
                            "report": cand_report,
                        }

                    if cand_report.passed and not cand_report.reroll_recommended:
                        break

                if best_candidate is not None:
                    final_panel_path = (
                        pdir / "panels" / f"{slot.panel_id}_{best_candidate['render_id']}.png"
                    )
                    final_panel_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_candidate["panel_path"], final_panel_path)
                    best_result = best_candidate["result"].model_copy(
                        update={"image_path": final_panel_path}
                    )
                    updated_slot, final_render = render_service._finalize_and_persist(
                        slug=clean_slug,
                        pdir=pdir,
                        page_number=page.page_number,
                        slot_id=slot.slot_id,
                        panel_id=slot.panel_id,
                        render_id=best_candidate["render_id"],
                        job_id=best_candidate["job_id"],
                        out_path=final_panel_path,
                        crop_center=best_candidate["crop_center"],
                        result=best_result,
                        engine=img_engine,
                        slot=slot,
                        project=project,
                        precomputed_qa_report=best_candidate["report"],
                        override_locked=req.override_locked,
                    )
                    saved_project = project_store.get_project(clean_slug)
                    final_report = final_render.qa_report or best_candidate["report"]
                    rerolled = True
            finally:
                if (
                    executed_protected_render
                    and img_engine.guard_policy
                    and img_engine.guard_policy.require_human_approval
                ):
                    engine_registry.approval_gate.consume_panel_approval(
                        img_engine.id, slot.panel_id
                    )
                for tp in temp_paths:
                    try:
                        tp.unlink(missing_ok=True)
                    except OSError:
                        pass

        if not rerolled:
            with project_store.get_lock(clean_slug):
                fresh = project_store.get_project(clean_slug)
                _, target_slot = project_store.resolve_slot(
                    fresh, slot.slot_id, page_number=page.page_number
                )
                if not target_slot.renders:
                    raise FileNotFoundError(
                        f"Slot {target_slot.panel_id} has no rendered image to update."
                    )
                target_render = (
                    next(
                        (r for r in target_slot.renders if r.render_id == active_render.render_id),
                        None,
                    )
                    or target_slot.renders[-1]
                )
                allow_crop_commit = (
                    (not target_slot.locked and target_slot.approval_state != "approved")
                    or req.override_locked
                )
                if crop_auto_aligned and allow_crop_commit and staged_crop_path is not None and staged_crop_path.is_file():
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged_crop_path, crop_path)
                    target_slot.crop_center = best_crop_center
                elif not crop_path.is_file() and init_tmp_crop is not None and init_tmp_crop.is_file():
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(init_tmp_crop, crop_path)
                target_render.qa_report = best_report
                target_render.crop_512_path = str(crop_path.resolve().relative_to(pdir.resolve()))
                saved_project = project_store.save_project(fresh)
                updated_page = next(p for p in saved_project.pages if p.page_number == page.page_number)
                updated_slot = updated_page.slots[target_slot.slot_id]
                if not updated_slot.renders:
                    raise FileNotFoundError(
                        f"Slot {updated_slot.panel_id} has no rendered image to update."
                    )
                final_render = (
                    next(
                        (r for r in updated_slot.renders if r.render_id == active_render.render_id),
                        None,
                    )
                    or updated_slot.renders[-1]
                )
                final_report = final_render.qa_report or best_report
    finally:
        for tp in staged_crop_tmp_paths:
            try:
                tp.unlink(missing_ok=True)
            except OSError:
                pass

    return {
        "ok": True,
        "page_number": page.page_number,
        "slot_id": updated_slot.slot_id,
        "render_id": final_render.render_id,
        "qa_report": final_report.model_dump(mode="json"),
        "rerolled": rerolled,
        "attempts": len(reroll_history),
        "reroll_history": reroll_history,
        "slot": updated_slot.model_dump(mode="json"),
        "project": saved_project.model_dump(mode="json"),
    }


def _infer_cast_sheet_layout(
    sheet_path: Path,
    width: int,
    height: int,
    expected_layout: str = "auto",
) -> str:
    """
    Resolve effective cast-sheet layout (`turnaround`, `portrait`, or `auto_square`).
    Unambiguous sheet geometry/filename (landscape >=1.45 or portrait h/w >=1.2) takes precedence
    over potentially stale member metadata; `expected_layout` disambiguates near-square sheets.
    """
    layout_clean = str(expected_layout or "auto").strip().lower()
    name_low = sheet_path.name.lower()
    ratio = width / float(max(1, height))
    inv_ratio = height / float(max(1, width))
    if "turnaround" in name_low or ratio >= 1.45:
        return "turnaround"
    if inv_ratio >= 1.2:
        return "portrait"
    if layout_clean == "turnaround":
        return "turnaround"
    if layout_clean == "portrait":
        return "portrait"
    return "auto_square"


def _count_studio_sheet_figures(
    arr: np.ndarray,
    *,
    studio_bg_cv_ok: bool,
) -> tuple[int, int] | None:
    """
    Deterministically count horizontal figure clusters and rows on a studio-white cast sheet.
    Returns `(row_count, total_figure_count)` or `None` when the background is not studio-white.
    """
    if not studio_bg_cv_ok or arr.ndim != 3:
        return None
    h, w, _ = arr.shape
    if w < 256 or h < 256:
        return None
    patch = 16
    corners = [
        arr[:patch, :patch],
        arr[:patch, -patch:],
        arr[-patch:, :patch],
        arr[-patch:, -patch:],
    ]
    light = [c for c in corners if float(c.mean()) >= 195.0 and float(c.std()) <= 28.0]
    if len(light) < 3:
        return None
    bg = np.median(np.concatenate([c.reshape(-1, 3) for c in light], axis=0), axis=0)
    ink = np.max(np.abs(arr - bg), axis=2) > 28.0
    # Exclude top/bottom label strips on wide stitched turnarounds
    y0 = int(0.06 * h) if (w / float(h)) >= 1.65 else 0
    y1 = int(0.94 * h) if (w / float(h)) >= 1.65 else h
    body = ink[y0:y1, :]
    if body.size == 0:
        return None
    row_ink = body.mean(axis=1)
    bh = body.shape[0]
    mid_lo, mid_hi = int(0.28 * bh), int(0.72 * bh)
    empty_rows = row_ink < 0.015
    row_count = 1
    run = 0
    gutter_y: int | None = None
    min_gutter_h = max(8, int(0.015 * bh))
    for y in range(mid_lo, mid_hi):
        if empty_rows[y]:
            run += 1
            if (
                run >= min_gutter_h
                and float(row_ink[: max(1, y - run + 1)].max()) > 0.08
                and float(row_ink[min(bh - 1, y + 1) :].max()) > 0.08
            ):
                row_count = 2
                gutter_y = y
                break
        else:
            run = 0
    band = body[:gutter_y, :] if gutter_y is not None else body
    col_ink = band.mean(axis=0)
    active = col_ink > 0.025
    gap_tol = max(4, int(0.012 * w))
    min_fig_w = max(24, int(0.07 * w))
    clusters = 0
    i = 0
    while i < w:
        if active[i]:
            start = i
            last = i
            while i < w:
                if active[i]:
                    last = i
                elif i - last > gap_tol:
                    break
                i += 1
            if (last - start + 1) >= min_fig_w:
                clusters += 1
        else:
            i += 1
    if clusters <= 0:
        return None
    return (row_count, clusters * row_count)


_SHEET_COLOR_WORD_RE = re.compile(
    r"\b(red|crimson|scarlet|ruby|maroon|burgundy|auburn|chestnut|copper|rust|ginger|"
    r"orange|amber|coral|yellow|gold|golden|blonde|blond|mustard|ochre|"
    r"green|emerald|jade|olive|mint|forest|teal|cyan|aqua|turquoise|"
    r"blue|navy|cobalt|sapphire|sky|indigo|slate|"
    r"purple|violet|lavender|magenta|lilac|plum|pink|rose|"
    r"brown|tan|khaki|beige|black|onyx|obsidian|jet|charcoal|"
    r"white|ivory|cream|pearl|silver|gray|grey)\b",
    re.IGNORECASE,
)
_EYE_PHRASE_RE = re.compile(r"\b(?:eyes?|pupils?|irises?|lashes)\b", re.IGNORECASE)


def _detect_sheet_artifact_blotches(
    arr: np.ndarray,
    *,
    studio_bg_cv_ok: bool,
    defects: list[str],
) -> bool:
    """
    Detect isolated stray ink blotches or floating color-swatch blobs in outer margins
    or empty studio regions outside the primary character figure(s).
    Returns True if clean, False if stray blotches (area >= 48px) are found.
    """
    if not studio_bg_cv_ok or "blank_or_flat_canvas" in defects or arr.ndim != 3:
        return True
    h, w, _ = arr.shape
    if w < 256 or h < 256:
        return True

    patch = 16
    corners = [
        arr[:patch, :patch],
        arr[:patch, -patch:],
        arr[-patch:, :patch],
        arr[-patch:, -patch:],
    ]
    light = [c for c in corners if float(c.mean()) >= 195.0 and float(c.std()) <= 28.0]
    if len(light) < 3:
        return True

    bg = np.median(np.concatenate([c.reshape(-1, 3) for c in light], axis=0), axis=0)
    fg = (np.max(np.abs(arr - bg), axis=2) > 28.0).astype(np.uint8)

    is_wide_turnaround = (w / float(h)) >= 1.65
    y0 = int(0.06 * h) if is_wide_turnaround else 0
    y1 = int(0.94 * h) if is_wide_turnaround else h
    body = fg[y0:y1, :].copy()
    if body.size == 0:
        return True

    if is_wide_turnaround:
        slot_w = w // 3
        for idx in (1, 2):
            cx = idx * slot_w
            body[:, max(0, cx - 3) : min(w, cx + 4)] = 0

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(body, connectivity=8)
    if num_labels <= 1:
        return True

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if areas.size > 0 else 0
    if max_area <= 0:
        return True

    primary_min_area = max(350, int(0.12 * max_area))
    pad_x = max(14, int(0.025 * w))
    pad_y = max(14, int(0.025 * h))
    primary_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= primary_min_area:
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            primary_boxes.append(
                (
                    max(0, bx - pad_x),
                    max(0, by - pad_y),
                    min(w, bx + bw + pad_x),
                    min(body.shape[0], by + bh + pad_y),
                )
            )

    if not primary_boxes:
        return True

    body_h = body.shape[0]
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 48 or area >= primary_min_area:
            continue
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bw <= 3 and bh >= int(0.6 * body_h):
            continue
        cx = float(centroids[lbl][0])
        cy = float(centroids[lbl][1])
        inside_primary = any(
            x0 <= cx <= x1 and y0_b <= cy <= y1_b
            for x0, y0_b, x1, y1_b in primary_boxes
        )
        if not inside_primary:
            return False

    return True


def _color_family_mask(
    color_word: str,
    h_deg: np.ndarray,
    sat: np.ndarray,
    val: np.ndarray,
) -> np.ndarray:
    c = color_word.strip().lower()
    if c in {"red", "crimson", "scarlet", "ruby", "maroon", "burgundy", "rose"}:
        return (
            ((sat >= 85) | ((val <= 155) & (sat >= 55)))
            & (val >= 30)
            & ((h_deg <= 18) | (h_deg >= 332))
        )
    if c in {"auburn", "chestnut", "copper", "rust", "ginger"}:
        return (
            ((sat >= 70) | ((val <= 165) & (sat >= 45)))
            & (val >= 28)
            & ((h_deg <= 38) | (h_deg >= 332))
        )
    if c in {"orange", "amber", "coral"}:
        return (sat >= 45) & (val >= 45) & (h_deg >= 6) & (h_deg <= 44)
    if c in {"yellow", "gold", "golden", "blonde", "blond", "mustard", "ochre"}:
        return (sat >= 35) & (val >= 55) & (h_deg >= 20) & (h_deg <= 70)
    if c in {"green", "emerald", "jade", "olive", "mint", "forest"}:
        return (sat >= 30) & (val >= 30) & (h_deg >= 68) & (h_deg <= 168)
    if c in {"teal", "cyan", "aqua", "turquoise"}:
        return (sat >= 30) & (val >= 35) & (h_deg >= 148) & (h_deg <= 208)
    if c in {"blue", "navy", "cobalt", "sapphire", "sky", "indigo", "slate"}:
        return (sat >= 28) & (val >= 22) & (h_deg >= 182) & (h_deg <= 262)
    if c in {"purple", "violet", "lavender", "magenta", "lilac", "plum"}:
        return (sat >= 30) & (val >= 30) & (h_deg >= 252) & (h_deg <= 328)
    if c == "pink":
        return (sat >= 25) & (val >= 75) & ((h_deg >= 288) | (h_deg <= 14))
    if c in {"brown", "tan", "khaki", "beige"}:
        return (sat >= 20) & (val >= 25) & (val <= 220) & (h_deg >= 6) & (h_deg <= 48)
    if c in {"black", "onyx", "obsidian", "jet", "charcoal"}:
        return (val <= 82) & (sat <= 95)
    if c in {"white", "ivory", "cream", "pearl"}:
        return (val >= 195) & (sat <= 50)
    if c in {"silver", "gray", "grey"}:
        return (val >= 65) & (val <= 220) & (sat <= 50)
    return np.ones_like(h_deg, dtype=bool)


def _verify_sheet_palette_locks(
    arr: np.ndarray,
    member: CastMember,
    *,
    render_mode: str = "color",
    studio_bg_cv_ok: bool = True,
    defects: list[str] = (),
) -> tuple[bool, bool]:
    """
    Verify deterministic hue/luma support for `canonical_hair_lock` and `palette_locks`.
    Skips cleanly on monochrome modes/styles, flat/blank canvases, <100 foreground pixels,
    or single-color uniform synthetic blocks (`<= 1` uniform foreground color).
    """
    if "blank_or_flat_canvas" in defects or arr.ndim != 3:
        return True, True
    if str(render_mode or "color").strip().lower() == "bw_manga":
        return True, True
    style_low = str(member.art_style or "").strip().lower()
    if style_low and any(tok in style_low for tok in _MONOCHROME_STYLE_TOKENS):
        return True, True

    h, w, _ = arr.shape
    if studio_bg_cv_ok and w >= 64 and h >= 64:
        patch = 16
        corners = [
            arr[:patch, :patch],
            arr[:patch, -patch:],
            arr[-patch:, :patch],
            arr[-patch:, -patch:],
        ]
        light = [c for c in corners if float(c.mean()) >= 195.0 and float(c.std()) <= 28.0]
        if len(light) >= 3:
            bg = np.median(np.concatenate([c.reshape(-1, 3) for c in light], axis=0), axis=0)
            fg = np.max(np.abs(arr - bg), axis=2) > 28.0
            if (w / float(h)) >= 1.65:
                y0, y1 = int(0.06 * h), int(0.94 * h)
                fg[:y0, :] = False
                fg[y1:, :] = False
        else:
            fg = np.ones((h, w), dtype=bool)
    else:
        fg = np.ones((h, w), dtype=bool)

    n_fg = int(fg.sum())
    if n_fg < 100:
        return True, True

    fg_rgb = arr[fg]
    if float(fg_rgb.std(axis=0).max()) < 2.5:
        return True, True

    if n_fg > 160000:
        step = max(1, n_fg // 160000)
        fg_rgb = fg_rgb[::step]

    rgb_u8 = np.clip(fg_rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    if not studio_bg_cv_ok:
        flat = rgb_u8.reshape(-1, 3).astype(np.uint32)
        packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        if int(np.unique(packed).size) <= 8:
            return True, True
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h_deg = hsv[:, 0].astype(np.float32) * 2.0
    sat = hsv[:, 1].astype(np.float32)
    val = hsv[:, 2].astype(np.float32)
    min_support = max(16, int(0.004 * len(h_deg)))

    def _has_color(cw: str) -> bool:
        return int(_color_family_mask(cw, h_deg, sat, val).sum()) >= min_support

    # 1. Hair lock color check (ignore tiny eye phrases when hair colors are present)
    hair_lock_ok = True
    hair_raw = str(member.canonical_hair_lock or "").strip()
    if hair_raw:
        hair_clauses = [c.strip() for c in re.split(r"[,;]+", hair_raw) if c.strip()]
        non_eye_clauses = [c for c in hair_clauses if not _EYE_PHRASE_RE.search(c)]
        target_hair_text = " ".join(non_eye_clauses) if non_eye_clauses else hair_raw
        hair_colors = list(dict.fromkeys(m.group(1).lower() for m in _SHEET_COLOR_WORD_RE.finditer(target_hair_text)))
        if hair_colors:
            hair_lock_ok = all(_has_color(cw) for cw in hair_colors)

    # 2. Palette lock color check
    palette_lock_ok = True
    pal_tokens = [str(p).strip() for p in (member.palette_locks or []) if str(p or "").strip()]
    if not pal_tokens and member.default_wardrobe:
        pal_tokens = [member.default_wardrobe.strip()]
    if pal_tokens:
        non_eye_pal = [p for p in pal_tokens if not _EYE_PHRASE_RE.search(p)]
        check_tokens = non_eye_pal if non_eye_pal else pal_tokens
        pal_colors: list[str] = []
        for tok in check_tokens:
            for m in _SHEET_COLOR_WORD_RE.finditer(tok):
                cw = m.group(1).lower()
                if cw not in pal_colors:
                    pal_colors.append(cw)
        if pal_colors:
            palette_lock_ok = all(_has_color(cw) for cw in pal_colors)

    return hair_lock_ok, palette_lock_ok


def build_cast_sheet_vlm_messages(
    sheet_path: Path,
    member: CastMember,
    *,
    expected_layout: str = "auto",
) -> list[dict[str, Any]]:
    """Build 6-point multimodal VLM critic messages specifically tailored to Cast Sheet quality."""
    with Image.open(sheet_path) as im:
        w, h = im.size
    effective_layout = _infer_cast_sheet_layout(
        sheet_path, w, h, expected_layout=expected_layout
    )
    if effective_layout == "turnaround":
        layout_expectation = (
            "3-view turnaround sheet: strictly 3 consistent full-body views (Front, Side, Back) in ONE horizontal row at identical height — "
            "FAIL if there are 4 or 5 views, 2 rows (e.g. 6 figures), floating heads, or color swatches."
        )
    elif effective_layout == "portrait":
        layout_expectation = (
            "1-view Hero Portrait sheet: strictly ONE centered full-body front view — "
            "FAIL if duplicated into multiple figures, split screen, or cropped above the knees."
        )
    else:
        layout_expectation = (
            "Square character sheet: EITHER strictly 1 centered full-body front view OR strictly 3 consistent full-body views (Front, Side, Back) in ONE horizontal row — "
            "FAIL if duplicated into 2 rows (e.g. 6 figures), 4-5 views, floating heads, or color swatches."
        )

    sys_prompt = (
        "You are an Adversarial Character Model Sheet Critic for a comic production studio. "
        "A flawed cast sheet corrupts every downstream comic panel, so grade STRICTLY (do NOT rubber-stamp 92). "
        "FIRST count the exact number of full/partial character figures (`figure_count`) and horizontal rows (`row_count`) visible in the image, then grade all 6 checkpoints. "
        "Respond ONLY with a single JSON object:\n"
        "1. layout_ok (bool): Exact requested view count & clean composition (no extra views, no 4-view/5-view drift, no 2-row duplication, no floating heads/swatches).\n"
        "2. studio_background_ok (bool): Clean solid white or neutral studio background with zero cluttered room/scenery or garbled AI text.\n"
        "3. full_body_ok (bool): Full head-to-toe character visible inside frame without cropped head or feet/paws.\n"
        "4. trait_adherence_ok (bool): Matches Cast Bible species (e.g. real animal vs human with animal ears), hair/fur, wardrobe colors, "
        "accessories, asymmetric details (e.g. left-only cybernetic arm), and forbidden bans.\n"
        "   Also grade these three strict sub-checks:\n"
        "   - hair_color_streak_ok (bool): Hair color, streaks, highlights, and hairstyle match `canonical_hair_lock`.\n"
        "   - costume_palette_ok (bool): Outfit/costume colors match every entry in `palette_locks` / Wardrobe.\n"
        "   - artifact_blotches_free_ok (bool): Studio background and margins are completely free of stray ink blotches, smudges, or floating color swatches.\n"
        "5. view_consistency_ok (bool): For multi-view turnarounds, 100% consistent outfit, colors, hair, anatomy (no extra noses/faces/missing tails), and asymmetric details across every view (true for 1-view portraits).\n"
        "6. art_quality_ok (bool): Crisp linework, coherent hands/face/anatomy, zero CFG fry or melted artifacts.\n\n"
        "Scoring rubric: 90-100 = production-ready sheet; 75-89 = usable with minor quirks; 50-74 = noticeable drift/flaw (pass=false, reroll_recommended=true); "
        "0-49 = broken layout/wrong species/severe artifact (pass=false, reroll_recommended=true).\n\n"
        "Required JSON schema:\n"
        '{"pass": bool, "score": int, "figure_count": int, "row_count": int, "layout_ok": bool, "studio_background_ok": bool, '
        '"full_body_ok": bool, "trait_adherence_ok": bool, "hair_color_streak_ok": bool, "costume_palette_ok": bool, '
        '"artifact_blotches_free_ok": bool, "view_consistency_ok": bool, '
        '"art_quality_ok": bool, "defects": [str], "reroll_recommended": bool, "notes": str}'
    )

    bible_parts = [f"Character Name: {member.name} (id={member.id})"]
    if member.canonical_hair_lock:
        bible_parts.append(f"Canonical Hair / Species Lock: {member.canonical_hair_lock}")
    if member.palette_locks:
        bible_parts.append(f"Canonical Palette Locks: {', '.join(member.palette_locks)}")
    if member.default_wardrobe:
        bible_parts.append(f"Wardrobe: {member.default_wardrobe}")
    if member.accessories:
        bible_parts.append(f"Accessories: {member.accessories}")
    if member.negative_hair_bans:
        bible_parts.append(f"Forbidden traits: {', '.join(member.negative_hair_bans)}")
    if member.art_style:
        bible_parts.append(f"Art style: {member.art_style}")

    user_text = (
        f"Expected sheet layout: {layout_expectation}\n"
        f"Image dimensions: {w}x{h}\n"
        + "\n".join(bible_parts)
        + "\nEvaluate all 6 cast-sheet checkpoints strictly and return valid JSON only."
    )
    _, data_url = _encode_image_to_b64_and_data_url(sheet_path)
    return [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]


def audit_cast_sheet_image(
    *,
    sheet_path: Path,
    member: CastMember,
    config_manager: ConfigManager | None = None,
    engine_registry: EngineRegistry | None = None,
    use_vlm: bool = True,
    vlm_model: str | None = None,
    vlm_engine_id: str | None = None,
    expected_layout: str = "auto",
    render_mode: str = "color",
    project: ProjectState | None = None,
) -> dict[str, Any]:
    """Audit a generated character cast sheet with deterministic studio-bg CV checks + 6-point VLM critic."""
    try:
        with Image.open(sheet_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w < 512 or h < 512:
                raise QaImageValidationError(
                    f"Cast sheet {w}x{h} is smaller than 512x512 minimum for QA audit"
                )
            arr = np.asarray(rgb, dtype=np.float32)
            luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            std_luma = round(float(np.std(luma)), 2)
            mean_luma = round(float(np.mean(luma)), 2)
            patch = 16
            corners = [
                arr[:patch, :patch],
                arr[:patch, -patch:],
                arr[-patch:, :patch],
                arr[-patch:, -patch:],
            ]
            light_corners = sum(
                1 for c in corners if float(c.mean()) >= 195.0 and float(c.std()) <= 28.0
            )
            studio_bg_cv_ok = light_corners >= 3
    except (UnidentifiedImageError, OSError) as exc:
        raise QaImageValidationError(f"Unreadable cast sheet {sheet_path}: {exc}") from exc

    effective_layout = _infer_cast_sheet_layout(
        sheet_path, w, h, expected_layout=expected_layout
    )
    cv_counts = _count_studio_sheet_figures(arr, studio_bg_cv_ok=studio_bg_cv_ok)
    cv_row_count = cv_counts[0] if cv_counts is not None else None
    cv_figure_count = cv_counts[1] if cv_counts is not None else None

    defects: list[str] = []
    if std_luma < 3.5 or mean_luma < 3.5 or mean_luma > 253.5:
        defects.append("blank_or_flat_canvas")
    if not studio_bg_cv_ok:
        defects.append("non_studio_background_corners")

    layout_ok = True
    if cv_row_count is not None and cv_row_count >= 2:
        layout_ok = False
        defects.append(f"duplicate_rows_detected_cv ({cv_row_count} rows, {cv_figure_count} figures)")
    elif cv_figure_count is not None:
        if effective_layout == "turnaround" and cv_figure_count != 3:
            layout_ok = False
            defects.append(f"unexpected_view_count_cv (expected 3 turnaround views, detected {cv_figure_count})")
        elif effective_layout == "portrait" and cv_figure_count != 1:
            layout_ok = False
            defects.append(f"unexpected_view_count_cv (expected 1 portrait view, detected {cv_figure_count})")
        elif effective_layout == "auto_square" and cv_figure_count not in (1, 3):
            layout_ok = False
            defects.append(f"unexpected_view_count_cv (expected 1 or 3 views, detected {cv_figure_count})")

    studio_background_ok = studio_bg_cv_ok
    full_body_ok = True
    effective_render_mode = (project.render_mode if project is not None else render_mode) or "color"
    artifact_blotch_free_ok = _detect_sheet_artifact_blotches(
        arr,
        studio_bg_cv_ok=studio_bg_cv_ok,
        defects=defects,
    )
    if not artifact_blotch_free_ok:
        defects.append("stray_artifact_blotches_cv")

    hair_lock_ok, palette_lock_ok = _verify_sheet_palette_locks(
        arr,
        member,
        render_mode=effective_render_mode,
        studio_bg_cv_ok=studio_bg_cv_ok,
        defects=defects,
    )
    if not hair_lock_ok:
        defects.append("hair_lock_color_mismatch_cv")
    if not palette_lock_ok:
        defects.append("palette_lock_color_mismatch_cv")

    trait_checklist: dict[str, bool] = {
        "hair_color_streak_ok": hair_lock_ok,
        "costume_palette_ok": palette_lock_ok,
        "artifact_blotches_free_ok": artifact_blotch_free_ok,
    }
    trait_adherence_ok = all(trait_checklist.values())
    view_consistency_ok = True
    art_quality_ok = True
    figure_count: int | None = cv_figure_count
    row_count: int | None = cv_row_count
    score = 90 if not defects else 50
    passed = len(defects) == 0 and layout_ok and trait_adherence_ok
    reroll_recommended = not passed
    notes = ""
    vlm_mode = "deterministic_local"
    chosen_vlm_model: str | None = None
    vlm_warning: str | None = None

    if use_vlm and config_manager is not None and engine_registry is not None:
        candidates, disc_warning, status_mode = _discover_vlm_candidates(
            config_manager,
            engine_registry,
            requested_engine_id=vlm_engine_id,
            vlm_model=vlm_model,
        )
        vlm_warning = disc_warning
        if status_mode != "ok":
            vlm_mode = status_mode
        else:
            messages = build_cast_sheet_vlm_messages(
                sheet_path, member, expected_layout=expected_layout
            )
            parsed_vlm: dict[str, Any] | None = None
            used_engine: EngineConfig | None = None
            used_model_id: str | None = None
            last_err: Exception | None = None
            for eng, model_id in candidates:
                if eng.adapter == "tiiny_ai" and is_tiiny_art_mode_active():
                    continue
                adapter = engine_registry.get_writer_adapter(eng.adapter)
                if adapter is None:
                    continue
                try:
                    qwen4_tiiny = eng.adapter == "tiiny_ai" and is_qwen4_model_id(model_id)
                    sheet_chat_kwargs: dict[str, Any] = {
                        "model": model_id,
                        "temperature": 0.15,
                        "max_tokens": 2048 if qwen4_tiiny else 1536,
                        "priority": "interactive",
                        "json_mode": (eng.adapter in {"ollama", "openai_compat", "openrouter", "mlx_local"}),
                    }
                    if qwen4_tiiny:
                        sheet_chat_kwargs["reasoning_effort"] = "low"
                    else:
                        sheet_chat_kwargs["enable_thinking"] = False
                    reply = adapter.chat(
                        eng,
                        messages,
                        **sheet_chat_kwargs,
                    )
                    raw_text = str(reply.get("content") or reply.get("raw_content") or "")
                    parsed_vlm = extract_json_object(raw_text)
                    used_engine = eng
                    used_model_id = str(reply.get("model") or model_id)
                    break
                except Exception as exc:
                    last_err = exc
                    continue

            if parsed_vlm is None or used_engine is None:
                vlm_mode = "local_fallback_after_vlm_error"
                vlm_warning = (
                    f"Character sheet visual check failed ({last_err}); ran basic local image checks only."
                    if last_err
                    else "Character sheet visual check failed; ran basic local image checks only."
                )
            else:
                vlm_mode = _VLM_MODE_BY_ADAPTER.get(used_engine.adapter, "openai_compat_vlm")
                chosen_vlm_model = used_model_id
                vlm_layout_ok = _coerce_vlm_bool(parsed_vlm.get("layout_ok"), True)
                studio_background_ok = _coerce_vlm_bool(
                    parsed_vlm.get("studio_background_ok"), studio_bg_cv_ok
                )
                full_body_ok = _coerce_vlm_bool(parsed_vlm.get("full_body_ok"), True)
                vlm_trait_ok = _coerce_vlm_bool(parsed_vlm.get("trait_adherence_ok"), True)
                vlm_hair_ok = _coerce_vlm_bool(parsed_vlm.get("hair_color_streak_ok"), True)
                vlm_palette_ok = _coerce_vlm_bool(parsed_vlm.get("costume_palette_ok"), True)
                vlm_blotch_ok = _coerce_vlm_bool(parsed_vlm.get("artifact_blotches_free_ok"), True)
                hair_lock_ok = hair_lock_ok and vlm_hair_ok
                palette_lock_ok = palette_lock_ok and vlm_palette_ok
                artifact_blotch_free_ok = artifact_blotch_free_ok and vlm_blotch_ok
                if not vlm_hair_ok and "hair_color_streak_mismatch_vlm" not in defects:
                    defects.append("hair_color_streak_mismatch_vlm")
                if not vlm_palette_ok and "costume_palette_mismatch_vlm" not in defects:
                    defects.append("costume_palette_mismatch_vlm")
                if not vlm_blotch_ok and "stray_artifact_blotches_vlm" not in defects:
                    defects.append("stray_artifact_blotches_vlm")
                trait_checklist = {
                    "hair_color_streak_ok": hair_lock_ok,
                    "costume_palette_ok": palette_lock_ok,
                    "artifact_blotches_free_ok": artifact_blotch_free_ok,
                }
                trait_adherence_ok = vlm_trait_ok and all(trait_checklist.values())
                view_consistency_ok = _coerce_vlm_bool(parsed_vlm.get("view_consistency_ok"), True)
                art_quality_ok = _coerce_vlm_bool(parsed_vlm.get("art_quality_ok"), True)

                raw_fc = parsed_vlm.get("figure_count")
                vlm_figure_count: int | None = None
                if raw_fc is not None and not isinstance(raw_fc, bool):
                    try:
                        vlm_figure_count = int(round(float(raw_fc)))
                    except (TypeError, ValueError):
                        vlm_figure_count = None
                raw_rc = parsed_vlm.get("row_count")
                vlm_row_count: int | None = None
                if raw_rc is not None and not isinstance(raw_rc, bool):
                    try:
                        vlm_row_count = int(round(float(raw_rc)))
                    except (TypeError, ValueError):
                        vlm_row_count = None

                if vlm_figure_count is not None:
                    figure_count = vlm_figure_count
                if vlm_row_count is not None:
                    row_count = vlm_row_count

                # Combine deterministic CV layout gate with VLM layout & figure_count gates
                layout_ok = layout_ok and vlm_layout_ok
                if vlm_row_count is not None and vlm_row_count > 1:
                    layout_ok = False
                    msg = f"duplicate_rows_detected_vlm ({vlm_row_count} rows)"
                    if msg not in defects:
                        defects.append(msg)
                if vlm_figure_count is not None:
                    if effective_layout == "turnaround" and vlm_figure_count != 3:
                        layout_ok = False
                        msg = f"unexpected_view_count_vlm (expected 3 turnaround views, VLM counted {vlm_figure_count})"
                        if msg not in defects:
                            defects.append(msg)
                    elif effective_layout == "portrait" and vlm_figure_count != 1:
                        layout_ok = False
                        msg = f"unexpected_view_count_vlm (expected 1 portrait view, VLM counted {vlm_figure_count})"
                        if msg not in defects:
                            defects.append(msg)
                    elif effective_layout == "auto_square" and vlm_figure_count not in (1, 3):
                        layout_ok = False
                        msg = f"unexpected_view_count_vlm (expected 1 or 3 views, VLM counted {vlm_figure_count})"
                        if msg not in defects:
                            defects.append(msg)

                raw_vlm_defects = parsed_vlm.get("defects")
                if isinstance(raw_vlm_defects, list):
                    for item in raw_vlm_defects:
                        s = str(item or "").strip()
                        if s and s not in defects:
                            defects.append(s)

                raw_score = parsed_vlm.get("score")
                try:
                    vlm_score = (
                        int(round(float(raw_score)))
                        if raw_score is not None and not isinstance(raw_score, bool)
                        else score
                    )
                except (TypeError, ValueError):
                    vlm_score = score
                score = max(0, min(100, vlm_score))
                raw_pass = parsed_vlm.get("pass")
                if raw_pass is None:
                    raw_pass = parsed_vlm.get("passed")
                all_checks_ok = all(
                    (
                        layout_ok,
                        studio_background_ok,
                        full_body_ok,
                        trait_adherence_ok,
                        view_consistency_ok,
                        art_quality_ok,
                    )
                )
                passed = (
                    _coerce_vlm_bool(raw_pass, True)
                    and all_checks_ok
                    and score >= 75
                    and "blank_or_flat_canvas" not in defects
                )
                if not passed and score >= 75:
                    score = 58 if not layout_ok else 65
                reroll_recommended = (
                    _coerce_vlm_bool(parsed_vlm.get("reroll_recommended"), False)
                    or not passed
                )
                raw_notes = parsed_vlm.get("notes")
                notes = "" if raw_notes is None else str(raw_notes).strip()

    return {
        "passed": passed,
        "score": score,
        "vlm_mode": vlm_mode,
        "vlm_model": chosen_vlm_model,
        "vlm_warning": vlm_warning,
        "effective_layout": effective_layout,
        "figure_count": figure_count,
        "row_count": row_count,
        "cv_figure_count": cv_figure_count,
        "cv_row_count": cv_row_count,
        "layout_ok": layout_ok,
        "studio_background_ok": studio_background_ok,
        "full_body_ok": full_body_ok,
        "trait_adherence_ok": trait_adherence_ok,
        "hair_lock_ok": hair_lock_ok,
        "palette_lock_ok": palette_lock_ok,
        "artifact_blotch_free_ok": artifact_blotch_free_ok,
        "trait_checklist": trait_checklist,
        "view_consistency_ok": view_consistency_ok,
        "art_quality_ok": art_quality_ok,
        "width": w,
        "height": h,
        "studio_bg_cv_ok": studio_bg_cv_ok,
        "defects": defects,
        "reroll_recommended": reroll_recommended,
        "notes": notes,
    }


def _build_autofix_patch_from_qa(
    slot: Slot,
    project: ProjectState,
    report: VlmQaReport,
) -> tuple[list[str], str, list[str]]:
    """Translate VLM QA defect signals into targeted positive/negative prompt repairs."""
    chunks = list(slot.chunks)
    while len(chunks) < 4:
        chunks.append("")
    neg_parts = [p.strip() for p in str(slot.negative_prompt or "").split(",") if p.strip()]
    neg_low = {p.lower() for p in neg_parts}
    applied: list[str] = []

    def _add_neg(*terms: str) -> bool:
        added = False
        for t in terms:
            if t.lower() not in neg_low:
                neg_parts.append(t)
                neg_low.add(t.lower())
                added = True
        return added

    defect_blob = " | ".join(list(report.defects or []) + [report.notes or ""]).lower()

    if getattr(report, "ocr_baked_text_detected", False) or any(
        w in defect_blob for w in ("baked text", "baked_text", "baked_subtitle", "subtitle", "signage", "garbled", "lettering", "text")
    ):
        _add_neg(
            "subtitles",
            "anime subtitles",
            "english text",
            "japanese text",
            "bottom caption",
            "garbled text",
            "readable signage",
            "speech bubbles",
            "speech bubble",
            "comic text boxes",
            "watermark",
            "signature",
        )
        # Strip subtitle-inducing dialogue phrasing from action chunk on SDXL/Illustrious retries
        if re.search(r"\bmid[- ]dialogue\b", chunks[2], flags=re.IGNORECASE):
            chunks[2] = re.sub(
                r"\bmid[- ]dialogue\b",
                "expressive parted lips, silent dramatic intensity",
                chunks[2],
                flags=re.IGNORECASE,
            )
        if "text-free" not in chunks[3].lower():
            chunks[3] = f"{chunks[3].rstrip(', ')}, clean text-free art with zero subtitles or captions".lstrip(", ")
        applied.append("Suppressed baked signage, subtitles & text artifacts")

    if not report.finger_anatomy_ok or any(w in defect_blob for w in ("finger", "hand", "digit", "grip")):
        _add_neg("extra fingers", "fused fingers", "mutated hands", "deformed grip")
        if "coherent hands" not in chunks[2].lower():
            chunks[2] = f"{chunks[2].rstrip(', ')}, anatomically clean five-finger hand pose".lstrip(", ")
        applied.append("Reinforced hand & finger anatomy constraints")

    if not report.facial_coherence_ok or any(w in defect_blob for w in ("eye", "pupil", "face", "cross-eyed")):
        _add_neg("asymmetrical eyes", "distorted face", "melted facial features")
        if "crisp symmetrical eyes" not in chunks[0].lower():
            chunks[0] = f"{chunks[0].rstrip(', ')}, crisp symmetrical eyes and clear facial expression".lstrip(", ")
        applied.append("Reinforced facial symmetry & eye coherence")

    if (not report.identity_match_ok) or any(
        w in defect_blob for w in ("hair", "helmet", "wardrobe", "outfit", "drift", "species")
    ):
        for cid in slot.character_profile_ids[:2]:
            member = project.cast.get(cid)
            if member is None:
                continue
            if member.canonical_hair_lock and member.canonical_hair_lock.lower() not in chunks[0].lower():
                chunks[0] = f"{member.name}, {member.canonical_hair_lock}, {chunks[0]}".strip(", ")
            if member.default_wardrobe and member.default_wardrobe.lower() not in chunks[1].lower():
                chunks[1] = f"{member.default_wardrobe}, {chunks[1]}".strip(", ")
            for ban in member.negative_hair_bans:
                if ban and ban.strip():
                    _add_neg(ban.strip())
        applied.append("Re-locked Cast Bible hair, species, and wardrobe bans")

    if getattr(report, "twin_clone_detected", False) or any(
        w in defect_blob for w in ("split", "diptych", "divider", "clone", "duplicat", "collage")
    ):
        _add_neg("split screen", "diptych", "comic grid", "multiple panels", "twin clone", "duplicate character")
        if "single unified comic frame" not in chunks[3].lower():
            chunks[3] = f"{chunks[3].rstrip(', ')}, single unified comic frame".lstrip(", ")
        applied.append("Banned split-screen & duplicated character layouts")

    if not applied:
        _add_neg("stained glass melting", "over-saturated burn")
        style_blob = " ".join(
            [
                str(chunks[3] or ""),
                *(
                    str(project.cast[cid].art_style or "")
                    for cid in (slot.character_profile_ids or [])
                    if cid in project.cast
                ),
            ]
        ).lower()
        explicit_ink_style = bool(
            re.search(
                r"\b(?:ink|inked|inking|lineart|line\s+art|ligne\s+claire|bande\s+dessin[eé]e|cel[- ]?shad(?:ed|ing))\b",
                style_blob,
            )
        )
        anime_ink_style = bool(re.search(r"\b(?:anime|manga)\b", style_blob)) and not bool(
            re.search(r"\b(?:not|no|non)[- ]+anime\b", style_blob)
        )
        wants_ink = explicit_ink_style or anime_ink_style
        cleanup_phrase = "clean ink linework" if wants_ink else "crisp refined rendering and clean texture detail"
        if cleanup_phrase not in chunks[3].lower():
            chunks[3] = f"{chunks[3].rstrip(', ')}, {cleanup_phrase}".lstrip(", ")
        applied.append("Applied seed variation + rendering cleanup")

    return chunks[:4], ", ".join(neg_parts), applied


def autofix_slot_from_qa(
    *,
    slug: str,
    slot_id_or_panel_id: str,
    page_number: int | None,
    engine_id: str | None,
    override_locked: bool,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    engine_registry: EngineRegistry,
    render_service: RenderService,
) -> dict[str, Any]:
    """Repair a slot using VLM QA defects, render a candidate take, and keep it only if QA improves."""
    clean_slug = validate_slug(slug)
    with project_store.get_lock(clean_slug):
        project = project_store.get_project(clean_slug)
        page, slot = project_store.resolve_slot(
            project, slot_id_or_panel_id, page_number=page_number
        )
        if slot.locked and not override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked; set override_locked=True to auto-fix."
            )
        if not slot.renders:
            raise FileNotFoundError(
                f"Slot {slot.panel_id} has no rendered image to auto-fix."
            )
        active_render = (
            next((r for r in slot.renders if r.render_id == slot.active_render_id), None)
            or slot.renders[-1]
        )
        prev_render_id = active_render.render_id
        orig_chunks = list(slot.chunks)
        orig_negative = str(slot.negative_prompt or "")
        orig_report = active_render.qa_report

    if orig_report is None:
        base_qa = run_slot_qa(
            slug=clean_slug,
            slot_id_or_panel_id=slot.slot_id,
            req=SlotQaRequest(
                page_number=page.page_number,
                use_vlm=True,
                engine_id=engine_id,
                auto_reroll=False,
                override_locked=override_locked,
            ),
            config_manager=config_manager,
            project_store=project_store,
            engine_registry=engine_registry,
            render_service=render_service,
        )
        orig_report = VlmQaReport.model_validate(base_qa["qa_report"])
        with project_store.get_lock(clean_slug):
            project = project_store.get_project(clean_slug)
            _, slot = project_store.resolve_slot(
                project, slot.slot_id, page_number=page.page_number
            )
            active_render = (
                next((r for r in slot.renders if r.render_id == prev_render_id), None)
                or slot.renders[-1]
            )

    prev_score = int(orig_report.score)
    prev_pass = bool(orig_report.passed)
    repaired_chunks, repaired_neg, applied_fixes = _build_autofix_patch_from_qa(
        slot, project, orig_report
    )
    resolved_engine_id = engine_id or active_render.engine_id or slot.engine_id or project.default_image_engine_id
    next_seed = (int(active_render.seed) + 29) if active_render.seed is not None else None

    # Persist prompt repair before candidate render
    with project_store.get_lock(clean_slug):
        fresh = project_store.get_project(clean_slug)
        _, edit_slot = project_store.resolve_slot(fresh, slot.slot_id, page_number=page.page_number)
        edit_slot.chunks = repaired_chunks
        edit_slot.negative_prompt = repaired_neg
        project_store.save_project(fresh)

    try:
        render_out = render_service.render_slot(
            clean_slug,
            slot.slot_id,
            RenderRequest(
                page_number=page.page_number,
                engine_id=resolved_engine_id,
                model=active_render.model or slot.model,
                seed=next_seed,
                override_locked=override_locked,
                run_qa=False,
            ),
        )
    except Exception:
        with project_store.get_lock(clean_slug):
            rollback = project_store.get_project(clean_slug)
            _, rb_slot = project_store.resolve_slot(rollback, slot.slot_id, page_number=page.page_number)
            rb_slot.chunks = orig_chunks
            rb_slot.negative_prompt = orig_negative
            rb_slot.active_render_id = prev_render_id
            project_store.save_project(rollback)
        raise

    cand_render_id = str(
        (render_out.get("render") or {}).get("render_id")
        or render_out.get("render_id")
        or ""
    )
    cand_qa = run_slot_qa(
        slug=clean_slug,
        slot_id_or_panel_id=slot.slot_id,
        req=SlotQaRequest(
            page_number=page.page_number,
            use_vlm=True,
            engine_id=resolved_engine_id,
            auto_reroll=False,
            override_locked=override_locked,
        ),
        config_manager=config_manager,
        project_store=project_store,
        engine_registry=engine_registry,
        render_service=render_service,
    )
    cand_report = VlmQaReport.model_validate(cand_qa["qa_report"])
    new_score = int(cand_report.score)
    new_pass = bool(cand_report.passed)
    improved = (new_pass and not prev_pass) or (new_score > prev_score)

    with project_store.get_lock(clean_slug):
        final_proj = project_store.get_project(clean_slug)
        f_page, f_slot = project_store.resolve_slot(final_proj, slot.slot_id, page_number=page.page_number)
        if not improved:
            f_slot.active_render_id = prev_render_id
            f_slot.chunks = orig_chunks
            f_slot.negative_prompt = orig_negative
            final_proj = project_store.save_project(final_proj)
            f_page, f_slot = project_store.resolve_slot(final_proj, slot.slot_id, page_number=page.page_number)
        recomp_needed = bool(f_page.composite_path)
    if not improved and recomp_needed:
        render_service._refresh_existing_page_composite(clean_slug, page.page_number)
        final_proj = project_store.get_project(clean_slug)
        _, f_slot = project_store.resolve_slot(final_proj, slot.slot_id, page_number=page.page_number)

    chosen_report = cand_report if improved else orig_report
    return {
        "ok": True,
        "page_number": page.page_number,
        "slot_id": f_slot.slot_id,
        "kept_candidate": improved,
        "previous_score": prev_score,
        "new_score": new_score,
        "previous_render_id": prev_render_id,
        "candidate_render_id": cand_render_id,
        "final_render_id": f_slot.active_render_id,
        "applied_fixes": applied_fixes,
        "qa_report": chosen_report.model_dump(mode="json"),
        "slot": f_slot.model_dump(mode="json"),
        "project": final_proj.model_dump(mode="json"),
    }

"""Slot render & inpaint orchestration, Directive 5 pre-queue validation, and SSE telemetry."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, NamedTuple
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, UnidentifiedImageError

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    extract_mask_luma,
)
from panelpress.adapters.cloud_image import (
    MaskValidationError,
    RenderCancelledError,
    resolve_effective_max_refs,
)
from panelpress.adapters.drawthings_client import (
    _strip_layout_meta_phrases,
    acquire_drawthings_render_lock,
    compile_drawthings_prompt,
    is_drawthings_wedge_error,
    strip_negated_photoreal_phrases,
)
from panelpress.adapters.drawthings_grpc import (
    _KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS,
    _KONTEXT_ORDINARY_WARDROBE_TOKENS,
    _count_wardrobe_token,
    _extract_character_prompt_clauses,
    _has_wardrobe_token,
    is_video_model_spec,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import (
    TIINY_QWEN_IMAGE_MODEL,
    TIINY_ZIMAGE_MODEL,
)
from panelpress.approval_gate import (
    ApprovalRequiredError,
    HeadroomIneligibleError,
)
from panelpress.charsheet_kit import (
    QWEN_21_CHARSHEET_MODEL,
    apply_bw_manga_prompt_directives,
    classify_charsheet_model,
    craft_charsheet_prompts,
    detect_charsheet_warnings,
    is_non_human_subject,
    prefers_portrait_charsheet,
    render_openpose_sheet_guide,
    stitch_turnaround_sheet,
)
from panelpress.config import ConfigManager
from panelpress.mac_memory import prepare_unified_memory_for_image_render
from panelpress.model_registry import recommend_models, resolve_model_capability
from panelpress.models import (
    CastMember,
    CastSheetLayout,
    CastSheetPosePreset,
    CastSheetQaReport,
    CastWardrobeState,
    EngineConfig,
    InpaintRequest,
    Page,
    PanelRender,
    ProjectState,
    RenderRequest,
    Slot,
    VlmQaReport,
)
from panelpress.project_store import (
    ProjectStore,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.sse import SSEBus
from panelpress.style_presets import resolve_style_preset
from panelpress.telemetry import log_studio_event, telemetry_logger
from panelpress.templates_meta import KOMA_TEMPLATES


class SlotLockedError(RuntimeError):
    """Raised when attempting to overwrite a locked/approved slot without `override_locked=True`."""


class UnknownEngineError(KeyError):
    """Raised when a requested `engine_id` does not exist in config (maps to HTTP 404)."""


class EngineUnavailableError(RuntimeError):
    """Raised when a requested engine is disabled, wrong role, or lacks a registered adapter."""


class EmptySlotPromptError(ValueError):
    """Raised when rendering a slot whose prompt chunks are all empty on a real inference engine."""


_EXTRA_VIDEO_TOKENS: tuple[str, ...] = (
    "wan_",
    "wan2",
    "wan-2",
    "_t2v",
    "_i2v",
    "t2v",
    "i2v",
    "_video",
    "hunyuan_video",
    "ltx",
    "svd",
)


def is_video_model_name(model_name: str | None) -> bool:
    """Return True if `model_name` identifies a video generation checkpoint (rejected for still panels)."""
    if not model_name:
        return False
    if is_video_model_spec(model_name):
        return True
    low = str(model_name).strip().lower()
    return any(tok in low for tok in _EXTRA_VIDEO_TOKENS)


def fresh_face_detection_panel_data(
    slot_or_data: Slot | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract non-stale panel metadata for fresh face detection, stripping prior QA bboxes."""
    if slot_or_data is None:
        return None
    if isinstance(slot_or_data, Slot):
        return {
            "panel_type": slot_or_data.panel_type,
            "shot_scale": slot_or_data.shot_scale,
            "chunks": list(slot_or_data.chunks),
            "positive_chunks": list(slot_or_data.chunks),
            "crop_center": list(slot_or_data.crop_center),
        }
    if isinstance(slot_or_data, dict):
        cleaned = dict(slot_or_data)
        for stale_key in (
            "renders",
            "active_render_id",
            "qa_report",
            "face_bbox",
            "face_bboxes",
            "eye_band_bbox",
            "eye_band_bboxes",
        ):
            cleaned.pop(stale_key, None)
        if "positive_chunks" not in cleaned and "chunks" in cleaned:
            cleaned["positive_chunks"] = list(cleaned.get("chunks") or [])
        return cleaned
    return None


def detect_face_and_eye_regions(
    image_path: Path,
    panel_data: dict[str, Any] | Slot | None = None,
) -> dict[str, Any] | None:
    """Delegate face/eye detection to M2 compositor when available, else return None."""
    try:
        from panelpress.compositor.lettering import detect_face_and_eye_regions as _m2_detect

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            det = _m2_detect(rgb, panel_data)
        if isinstance(det, dict) and det.get("face_bbox") and not det.get("recommended_crop_center"):
            fb = det["face_bbox"]
            if isinstance(fb, (list, tuple)) and len(fb) == 4:
                cx = round(max(0.10, min(0.90, (float(fb[0]) + float(fb[2])) * 0.5)), 2)
                cy = round(max(0.10, min(0.90, (float(fb[1]) + float(fb[3])) * 0.5)), 2)
                det["recommended_crop_center"] = (cx, cy)
        return det
    except Exception:
        return None


def extract_512_audit_crop(
    panel_path: Path,
    crop_center: tuple[float, float] | list[float],
    out_path: Path,
) -> Path:
    """Delegate 512x512 native-resolution audit crop to M2 compositor or Pillow fallback."""
    try:
        from panelpress.compositor.export import extract_512_audit_crop as _m2_crop

        return _m2_crop(panel_path, tuple(crop_center), out_path)
    except ImportError:
        pass

    with Image.open(panel_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w < 512 or h < 512:
            raise ValueError(
                f"Panel {w}x{h} too small for 512x512 native audit crop"
            )
        cx = int(round(float(crop_center[0]) * w))
        cy = int(round(float(crop_center[1]) * h))
        x0 = max(0, min(w - 512, cx - 256))
        y0 = max(0, min(h - 512, cy - 256))
        crop = rgb.crop((x0, y0, x0 + 512, y0 + 512))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_path, "PNG")
    return out_path


_NAMED_REGION_BOXES: dict[str, tuple[float, float, float, float]] = {
    "face": (0.20, 0.08, 0.80, 0.56),
    "hands": (0.18, 0.42, 0.82, 0.90),
    "upper_half": (0.04, 0.04, 0.96, 0.54),
    "lower_half": (0.04, 0.46, 0.96, 0.96),
}


def resolve_region_pixel_box(width: int, height: int, region: Any) -> tuple[int, int, int, int]:
    """Pixel rectangle ``build_region_mask_image`` actually paints for ``region``.

    Applies the same clamping, inverted-box fallback, rounding and 16px minimum size the
    mask builder uses, so previews can report the box that was *used*, not the one requested.
    """
    if isinstance(region, (list, tuple)) and len(region) == 4:
        x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in region]
    else:
        rname = str(region or "face").strip().lower()
        x0, y0, x1, y1 = _NAMED_REGION_BOXES.get(rname, (0.20, 0.12, 0.80, 0.65))

    if x1 <= x0:
        x0, x1 = 0.2, 0.8
    if y1 <= y0:
        y0, y1 = 0.15, 0.65

    px0, py0 = int(round(x0 * width)), int(round(y0 * height))
    px1, py1 = int(round(x1 * width)), int(round(y1 * height))
    return px0, py0, min(width, max(px0 + 16, px1)), min(height, max(py0 + 16, py1))


def resolve_region_box(width: int, height: int, region: Any) -> list[float]:
    """Normalized ``[x0, y0, x1, y1]`` of the box actually painted for ``region`` (4 decimals)."""
    px0, py0, px1, py1 = resolve_region_pixel_box(width, height, region)
    return [
        round(px0 / width, 4),
        round(py0 / height, 4),
        round(px1 / width, 4),
        round(py1 / height, 4),
    ]


def build_region_mask_image(width: int, height: int, region: Any) -> Image.Image:
    """Create a feathered grayscale mask (`L`, 64px aligned) for a named region or [x0,y0,x1,y1] box."""
    px0, py0, px1, py1 = resolve_region_pixel_box(width, height, region)
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([px0, py0, px1, py1], fill=255)
    return mask.filter(
        ImageFilter.GaussianBlur(radius=max(4, min(width, height) // 64))
    )


def _jsonable_region(region: Any) -> Any:
    """Request ``region`` as JSON-friendly data (named region str or list of floats)."""
    if isinstance(region, (list, tuple)):
        return [float(v) for v in region]
    return region


class InpaintMaskCandidate(NamedTuple):
    """Decoded-but-not-yet-validated inpaint mask (see ``decode_inpaint_mask_candidate``)."""

    is_masked: bool
    existing_mask_path: Path | None
    mask_im: Image.Image | None
    source: str  # "mask_b64" | "mask_path" | "region" | "none"
    region_resolved: Any  # named region str, EFFECTIVE [x0,y0,x1,y1] box actually painted, or None
    region_requested: Any = None  # region exactly as requested (str name or [x0,y0,x1,y1])


def decode_inpaint_mask_candidate(
    *,
    req: InpaintRequest,
    pdir: Path,
    init_image_path: Path,
    target_width: int,
    target_height: int,
) -> InpaintMaskCandidate:
    """Decode / synthesize the inpaint mask from ``req`` (precedence: mask_b64 > mask_path > region).

    Raises ``MaskValidationError`` for undecodable payloads. Directive 5 size/alignment/
    active-pixel checks live in ``validate_inpaint_mask``.
    """
    mask_im: Image.Image | None = None
    existing_mask_path: Path | None = None
    source = "none"
    region_resolved: Any = None
    region_requested: Any = None

    if req.mask_b64 is not None:
        source = "mask_b64"
        raw_b64 = req.mask_b64.strip()
        if not raw_b64:
            raise MaskValidationError("mask_b64 cannot be empty")
        if "," in raw_b64 and raw_b64.lower().startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise MaskValidationError(f"Invalid base64 mask payload: {exc}") from exc
        if not raw_bytes:
            raise MaskValidationError("Decoded mask_b64 payload is empty")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                mask_im = opened.copy()
        except Exception as exc:
            raise MaskValidationError(f"Corrupt mask image data: {exc}") from exc

    elif req.mask_path is not None and req.mask_path.strip():
        source = "mask_path"
        resolved_m = resolve_safe_repo_path(req.mask_path.strip(), pdir)
        if resolved_m is None:
            raise PermissionError("mask_path escapes project root")
        if not resolved_m.is_file():
            raise FileNotFoundError(f"Mask image not found: {req.mask_path}")
        try:
            with Image.open(resolved_m) as opened:
                mask_im = opened.copy()
        except Exception as exc:
            raise MaskValidationError(f"Corrupt mask file: {exc}") from exc
        existing_mask_path = resolved_m

    elif req.region is not None:
        source = "region"
        if isinstance(req.region, str) and req.region.strip().lower() in (
            "full_img2img",
            "full",
            "none",
            "",
        ):
            return InpaintMaskCandidate(
                False, None, None, source, "full_img2img", _jsonable_region(req.region)
            )

        effective_region: Any = req.region
        if isinstance(req.region, str) and req.region.strip().lower() == "face":
            try:
                det = detect_face_and_eye_regions(init_image_path)
                fb = det.get("face_bbox") if isinstance(det, dict) else None
                if isinstance(fb, (list, tuple)) and len(fb) == 4:
                    fx0, fy0, fx1, fy1 = [float(v) for v in fb]
                    mw = max(0.08, (fx1 - fx0) * 0.22)
                    mh = max(0.08, (fy1 - fy0) * 0.25)
                    effective_region = [
                        max(0.02, fx0 - mw),
                        max(0.02, fy0 - mh),
                        min(0.98, fx1 + mw),
                        min(0.98, fy1 + mh),
                    ]
            except Exception:
                pass
        mask_im = build_region_mask_image(target_width, target_height, effective_region)
        if isinstance(effective_region, (list, tuple)):
            # Report the box the mask really covers (clamped / pixel-rounded / min-size),
            # not the raw request; ``region_requested`` keeps what the caller sent.
            region_resolved = resolve_region_box(target_width, target_height, effective_region)
        else:
            region_resolved = str(effective_region).strip().lower()
        region_requested = _jsonable_region(req.region)
    else:
        return InpaintMaskCandidate(False, None, None, source, None)

    return InpaintMaskCandidate(
        True, existing_mask_path, mask_im, source, region_resolved, region_requested
    )


def validate_inpaint_mask(
    mask_im: Image.Image | None,
    existing_mask_path: Path | None,
    *,
    auto_align: bool,
    target_width: int,
    target_height: int,
) -> tuple[Path | None, Image.Image]:
    """Directive 5 checks: >= 64x64, 64px-aligned (or ``auto_align``), >= 100 pixels > 127.

    Returns ``(existing_mask_path_or_None, validated_mask_image)``; raises ``MaskValidationError``.
    """
    if mask_im is None:
        raise MaskValidationError("Inpaint mask could not be decoded")
    w, h = mask_im.size
    if w < 64 or h < 64:
        raise MaskValidationError(
            f"Directive 5 violation: mask dimensions {w}x{h} must be >= 64x64"
        )

    if mask_im.mode in ("P", "PA") or "transparency" in mask_im.info:
        converted = mask_im.convert("RGBA")
        mask_im.close()
        mask_im = converted
        existing_mask_path = None

    if w % 64 != 0 or h % 64 != 0:
        if auto_align:
            resized = mask_im.resize(
                (target_width, target_height), Image.Resampling.BILINEAR
            )
            mask_im.close()
            mask_im = resized
            w, h = mask_im.size
            existing_mask_path = None
        else:
            raise MaskValidationError(
                f"Directive 5 violation: mask dimensions {w}x{h} must be divisible by 64"
            )

    mask_l = extract_mask_luma(mask_im)
    try:
        mask_arr = np.asarray(mask_l, dtype=np.uint8)
    finally:
        mask_l.close()

    active_pixels = int(np.count_nonzero(mask_arr > 127))
    if active_pixels < 100:
        raise MaskValidationError(
            f"Fail-fast Directive 5: mask contains {active_pixels} active pixels (< 100 required)"
        )

    if existing_mask_path is not None:
        return existing_mask_path, mask_im

    return None, mask_im


def prepare_inpaint_mask_image(
    *,
    req: InpaintRequest,
    pdir: Path,
    init_image_path: Path,
    target_width: int,
    target_height: int,
) -> tuple[bool, Path | None, Image.Image | None]:
    """
    Directive 5 fail-fast mask validation BEFORE Protected Node Gate or GPU queueing.
    Returns `(is_masked, existing_mask_path, pending_mask_image_to_save)` without
    creating files in `pdir/masks/` until the gate/queue checks pass.
    """
    cand = decode_inpaint_mask_candidate(
        req=req,
        pdir=pdir,
        init_image_path=init_image_path,
        target_width=target_width,
        target_height=target_height,
    )
    if not cand.is_masked:
        return False, None, None
    existing_mask_path, mask_im = validate_inpaint_mask(
        cand.mask_im,
        cand.existing_mask_path,
        auto_align=req.auto_align,
        target_width=target_width,
        target_height=target_height,
    )
    if existing_mask_path is not None:
        return True, existing_mask_path, None
    return True, None, mask_im


def validate_and_prepare_inpaint_mask(
    *,
    req: InpaintRequest,
    pdir: Path,
    panel_id: str,
    render_id: str,
    init_image_path: Path,
    target_width: int,
    target_height: int,
) -> tuple[bool, Path | None]:
    """
    Directive 5 fail-fast mask validation and persistence helper.
    Returns `(is_masked, saved_or_resolved_mask_path)`.
    """
    is_masked, existing_mask_path, pending_mask_im = prepare_inpaint_mask_image(
        req=req,
        pdir=pdir,
        init_image_path=init_image_path,
        target_width=target_width,
        target_height=target_height,
    )
    if not is_masked:
        return False, None
    if existing_mask_path is not None:
        return True, existing_mask_path
    if pending_mask_im is None:
        raise MaskValidationError("Pending inpaint mask image is missing")
    masks_dir = pdir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    saved_mask_path = masks_dir / f"{panel_id}_mask_{render_id}.png"
    pending_mask_im.save(saved_mask_path, format="PNG")
    return True, saved_mask_path


_SHARED_SCENE_TOKENS = (
    "together",
    "both",
    "standing in front of",
    "reaching out",
    "touching",
    "kissing",
    "hugging",
    "holding",
    "embracing",
    "beside",
    "next to",
    "1girl, 1boy",
    "2girls",
    "2boys",
    "couple",
)

_GAZE_PHRASE_RE = re.compile(
    r"\b(?:looking\s+at|staring\s+at|glancing\s+at|gaz(?:e|ing)\s+at|glar(?:e|ing)\s+at|"
    r"smirk(?:ing)?\s+at|smil(?:e|ing)\s+at|nod(?:ding)?\s+at|"
    r"watching|thinking\s+(?:of|about)|hearing|listening\s+to|"
    r"speaking\s+to|talking\s+to|eyes\s+on|facing|toward)\s+[a-z0-9_-]+\b"
)

_PROP_ONLY_CUES: tuple[str, ...] = (
    "no face visible",
    "close view of",
    "no humans",
)

_CAST_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "onto",
        "over",
        "under",
        "man",
        "woman",
        "boy",
        "girl",
        "person",
        "people",
        "figure",
        "lady",
        "lord",
        "owner",
        "stage",
        "part",
        "free",
        "use",
        "personal",
        "maid",
        "ceo",
        "queen",
        "king",
        "boss",
        "dark",
        "black",
        "white",
        "red",
        "blue",
        "gold",
        "silver",
        "gray",
        "grey",
        "ledger",
        "hero",
        "villain",
        "guard",
        "agent",
        "chief",
        "captain",
        "doctor",
        "prof",
        "professor",
        "brother",
        "sister",
        "father",
        "mother",
        "young",
        "old",
        "tall",
        "short",
        "big",
        "little",
        "new",
        "last",
        "first",
        "one",
        "two",
        "three",
    }
)


def _is_turnaround_sheet_path(
    sheet_path: str,
    qa_report: CastSheetQaReport | None = None,
) -> bool:
    stem_low = Path(sheet_path).stem.lower()
    if "_turnaround_" in stem_low:
        return True
    if qa_report is not None and qa_report.effective_layout == "turnaround":
        qa_path = (qa_report.sheet_path or "").strip().lstrip("/")
        if not qa_path or qa_path == sheet_path.strip().lstrip("/"):
            return True
    return False


def _pick_preferred_sheet_from_lists(
    sheet_paths: list[str] | None,
    pdir: Path,
    *,
    variant_sheets: dict[str, list[str]] | None = None,
    qa_report: CastSheetQaReport | None = None,
) -> str | None:
    def _existing(sp: str | None) -> bool:
        if not sp:
            return False
        resolved = resolve_safe_repo_path(sp, pdir)
        return bool(resolved is not None and resolved.is_file())

    primary_existing = [sp for sp in (sheet_paths or []) if _existing(sp)]
    for sp in primary_existing:
        if not _is_turnaround_sheet_path(sp, qa_report):
            return sp

    if variant_sheets:
        turnaround_views = [
            sp for sp in (variant_sheets.get("turnaround_views") or []) if _existing(sp)
        ]
        if turnaround_views and not _is_turnaround_sheet_path(turnaround_views[0], None):
            return turnaround_views[0]
        for vlist in variant_sheets.values():
            for sp in vlist or []:
                if _existing(sp) and not _is_turnaround_sheet_path(sp, None):
                    return sp

    if primary_existing:
        return primary_existing[0]

    if variant_sheets:
        for vlist in variant_sheets.values():
            for sp in vlist or []:
                if _existing(sp):
                    return sp

    return None


def _cast_sheet_path(
    member: CastMember,
    pdir: Path,
    state_id: str | None = None,
    *,
    fallback_to_base: bool = True,
) -> str | None:
    """Return the preferred existing relative cast sheet path on disk for `member`, or None."""
    clean_state_id = str(state_id or "").strip() or None
    if clean_state_id and clean_state_id in (member.wardrobe_states or {}):
        st_obj = member.wardrobe_states[clean_state_id]
        st_pick = _pick_preferred_sheet_from_lists(
            st_obj.sheet_paths,
            pdir,
            variant_sheets=None,
            qa_report=st_obj.latest_sheet_qa,
        )
        if st_pick is not None:
            return st_pick
        if not fallback_to_base:
            return None

    return _pick_preferred_sheet_from_lists(
        member.sheet_paths,
        pdir,
        variant_sheets=member.variant_sheets,
        qa_report=member.latest_sheet_qa,
    )


def resolve_slot_cast_members(
    slot: Slot,
    project: ProjectState,
    *,
    has_explicit_refs: bool = False,
) -> list[CastMember]:
    """
    Resolve ordered `CastMember`s depicted in `slot`:
    - Skips `panel_type == "environment"`.
    - When `slot.character_profile_ids` is non-empty, resolves pinned members and returns immediately.
    - When unpinned, skips prop-only cues, filters gaze phrases, stopwords, and shared name tokens,
      requiring exact ID, full cleaned name, or unique `len >= 4` proper-noun token; falls back to
      single-cast member only when no explicit reference images are attached.
    """
    if slot.panel_type == "environment":
        return []

    cast_items = list(project.cast.values())
    if not cast_items:
        return []

    matched: list[CastMember] = []
    matched_ids: set[str] = set()

    def _add_member(member: CastMember) -> None:
        if member.id not in matched_ids:
            matched_ids.add(member.id)
            matched.append(member)

    # 1. Pinned character_profile_ids (authoritative — never merge loose text scan)
    pinned_ids = [str(pid or "").strip() for pid in (slot.character_profile_ids or []) if str(pid or "").strip()]
    if pinned_ids:
        for pid in pinned_ids:
            target = pid.lower()
            for member in cast_items:
                if member.id.lower() == target or member.name.lower() == target:
                    _add_member(member)
                    break
        return matched

    # 2. Text & speaker mention scan for unpinned slots
    dlg_speakers = [
        str(b.speaker or "")
        for b in slot.balloons
        if str(b.speaker or "").strip().lower() != "caption"
    ]
    scan_text = " ".join([*(c for c in slot.chunks if c), *dlg_speakers]).lower()
    if any(cue in scan_text for cue in _PROP_ONLY_CUES):
        return []

    token_member_counts: dict[str, int] = {}
    cleaned_names: dict[str, str] = {}
    for member in cast_items:
        pname = member.name.strip().lower()
        pname_clean = re.sub(r"\([^)]*\)", " ", pname).strip()
        cleaned_names[member.id] = pname_clean
        seen_member_tokens = {
            tok
            for tok in re.split(r"[^a-z0-9]+", pname_clean)
            if len(tok) >= 4
        }
        for tok in seen_member_tokens:
            token_member_counts[tok] = token_member_counts.get(tok, 0) + 1
    shared_tokens = {tok for tok, cnt in token_member_counts.items() if cnt >= 2}

    has_shared_interaction = any(tok in scan_text for tok in _SHARED_SCENE_TOKENS)
    gaze_stripped_scan = _GAZE_PHRASE_RE.sub(" ", scan_text)
    eff_scan_text = scan_text if has_shared_interaction else gaze_stripped_scan

    scan_matches: list[tuple[int, int, CastMember]] = []
    for idx, member in enumerate(cast_items):
        pname_clean = cleaned_names.get(member.id, "")
        match_pos: int | None = None
        m_id = re.search(rf"\b{re.escape(member.id.lower())}\b", eff_scan_text)
        if m_id:
            match_pos = m_id.start()
        if match_pos is None and pname_clean:
            m_pn = re.search(rf"\b{re.escape(pname_clean)}\b", eff_scan_text)
            if m_pn:
                match_pos = m_pn.start()
        if match_pos is None and pname_clean:
            for tok in re.split(r"[^a-z0-9]+", pname_clean):
                if (
                    len(tok) >= 4
                    and tok not in _CAST_NAME_STOPWORDS
                    and tok not in shared_tokens
                ):
                    m_tok = re.search(rf"\b{re.escape(tok)}\b", eff_scan_text)
                    if m_tok:
                        match_pos = m_tok.start()
                        break
        if match_pos is not None:
            scan_matches.append((match_pos, idx, member))
    scan_matches.sort(key=lambda it: (it[0], it[1]))
    for _, _, member in scan_matches:
        _add_member(member)

    # 3. Single-cast fallback
    if not matched and not has_explicit_refs and len(cast_items) == 1:
        _add_member(cast_items[0])

    return matched


def find_missing_cast_sheets_for_slot(
    slot: Slot,
    project: ProjectState,
    pdir: Path,
) -> list[CastMember]:
    """Return ordered cast members needed by `slot` that have no valid sheet image on disk."""
    has_explicit_refs = any(
        (resolved := resolve_safe_repo_path(raw_ref, pdir)) is not None and resolved.is_file()
        for raw_ref in (slot.reference_images or [])
        if raw_ref
    )
    return [
        member
        for member in resolve_slot_cast_members(
            slot, project, has_explicit_refs=has_explicit_refs
        )
        if _cast_sheet_path(
            member,
            pdir,
            state_id=(slot.character_states or {}).get(member.id),
            fallback_to_base=False,
        )
        is None
    ]


def _location_sheet_path(loc: Any, pdir: Path) -> Path | None:
    for sp in getattr(loc, "sheet_paths", None) or []:
        if sp:
            resolved = resolve_safe_repo_path(sp, pdir)
            if resolved is not None and resolved.is_file():
                return resolved
    return None


def _is_multi_ref_moodboard_model(model_name: str | None) -> bool:
    low = str(model_name or "").strip().lower()
    if not low:
        return False
    spec = resolve_model_capability(model_name)
    if spec is not None and spec.supports_multi_ref:
        return True
    return any(
        tok in low
        for tok in (
            "flux_3_klein",
            "flux-3-klein",
            "flux_2_klein",
            "flux-2-klein",
            "ideogram_4.6",
            "ideogram-4.6",
            "minimax_h3",
            "minimax-h3",
        )
    )


def select_hybrid_chapter_model(
    *,
    page: Any,
    slot: Slot,
    project: ProjectState,
    pdir: Path,
    installed_models: list[str],
    fallback_model: str | None = None,
) -> str | None:
    """
    Choose the optimal installed image checkpoint per slot for hybrid multi-page chapters:
    - explicit slot.model always wins
    - covers -> qwen_image_2.1 (detail) > flux_3_klein > qwen_image_2.1_turbo
    - when project.chapter_outline has a scene beat covering page.page_number, maintain
      scene-beat continuity across panels sharing the dramatic scene/location
    - environment with location/explicit ref -> qwen_image_2.1_turbo > flux_3_klein
    - environment without ref -> z_image_turbo > krea_2_turbo > qwen_image_2.1_turbo
    - two-shot (>=2 cast) or dominant hero anchor -> flux_3_klein > qwen_image_2.1_turbo > qwen_image_2.1
    - dialogue / single-character -> qwen_image_2.1_turbo > flux_3_klein
    """
    if slot.model:
        return slot.model

    still_models = [
        str(m).strip()
        for m in (installed_models or [])
        if str(m).strip() and not is_video_model_name(str(m))
    ]
    if not still_models:
        return fallback_model

    def _pick(prefs: tuple[str, ...]) -> str | None:
        for pref in prefs:
            pref_low = pref.lower()
            for cand in still_models:
                if pref_low in cand.lower():
                    return cand
        return None

    def _pick_via_registry(*, genre: str | None = None, requires_refs: int = 0) -> str | None:
        recs = recommend_models(
            genre=genre or getattr(project, "style_preset", None),
            requires_refs=requires_refs,
            installed_models=still_models,
            limit=1,
        )
        return recs[0].model_id if recs else None

    tpl_id = str(getattr(page, "template_id", "") or "").strip().lower()
    if tpl_id in {"front_cover_hero", "back_cover_dossier"}:
        return (
            _pick(("qwen_image_2.1_q8p", "qwen_image_2.1.", "flux_3_klein", "qwen_image_2.1_turbo"))
            or _pick_via_registry(requires_refs=1)
            or fallback_model
        )

    # R7 Scene-Mood Model Routing: preserve scene-beat continuity when chapter_outline covers this page
    pnum = getattr(page, "page_number", None)
    if project.chapter_outline and isinstance(pnum, int):
        matching_beat = next(
            (
                beat
                for beat in project.chapter_outline
                if beat.page_start <= pnum <= beat.page_end
            ),
            None,
        )
        if matching_beat is not None:
            pacing = str(matching_beat.pacing_mode or "decompressed").strip().lower()
            goal_low = str(matching_beat.dramatic_goal or "").strip().lower()
            if pacing == "splash":
                return (
                    _pick(("qwen_image_2.1_q8p", "qwen_image_2.1.", "flux_3_klein", "qwen_image_2.1_turbo"))
                    or fallback_model
                )
            action_mood = (
                pacing in {"action", "montage"}
                or len(matching_beat.character_ids or []) >= 2
                or any(
                    tok in goal_low
                    for tok in ("fight", "battle", "chase", "clash", "confront", "climax", "escape")
                )
            )
            if action_mood:
                return (
                    _pick(("flux_3_klein", "qwen_image_2.1_turbo", "qwen_image_2.1"))
                    or fallback_model
                )
            return (
                _pick(("qwen_image_2.1_turbo", "flux_3_klein", "qwen_image_2.1"))
                or fallback_model
            )

    if slot.panel_type == "environment":
        has_explicit_ref = any(
            (res := resolve_safe_repo_path(r, pdir)) is not None and res.is_file()
            for r in (slot.reference_images or [])
            if r
        )
        has_loc_ref = bool(
            slot.location_id
            and slot.location_id in project.locations
            and _location_sheet_path(project.locations[slot.location_id], pdir) is not None
        )
        if has_explicit_ref or has_loc_ref:
            return (
                _pick(("qwen_image_2.1_turbo", "flux_3_klein", "qwen_image_2.1"))
                or _pick_via_registry(genre="environment", requires_refs=1)
                or fallback_model
            )
        return (
            _pick(("z_image_turbo", "krea_2_turbo", "qwen_image_2.1_turbo", "flux_3_klein"))
            or _pick_via_registry(genre="environment")
            or fallback_model
        )

    cast_members = resolve_slot_cast_members(
        slot,
        project,
        has_explicit_refs=bool(slot.reference_images),
    )
    hero_anchor = slot.slot_id == "s1" and tpl_id in {
        "escalation_hero_insets",
        "chapter_cover_splash",
        "climax_resolution_spread",
        "splash_cinematic_3",
        "action_diagonal_slash",
    }
    if len(cast_members) >= 2 or hero_anchor:
        return (
            _pick(("flux_3_klein", "qwen_image_2.1_turbo", "qwen_image_2.1"))
            or _pick_via_registry(requires_refs=max(1, len(cast_members)))
            or fallback_model
        )

    return (
        _pick(("qwen_image_2.1_turbo", "flux_3_klein", "qwen_image_2.1"))
        or _pick_via_registry(requires_refs=1 if cast_members else 0)
        or fallback_model
    )


def resolve_slot_reference_images(
    slot: Slot,
    project: ProjectState,
    pdir: Path,
    *,
    model_name: str | None = None,
    max_refs: int | None = None,
) -> tuple[list[Path], list[str]]:
    """
    Resolve safe reference image paths and character labels for a slot:
    - Explicit `slot.reference_images` always honored (even for environment panels).
    - Bound `slot.location_id` establishing plate is attached for environment panels and multi-ref moodboard models.
    - Auto cast-sheet resolution is skipped for `panel_type == "environment"`.
    - Gaze phrases (`looking at X`, etc.) do not pull X unless shared interaction tokens appear.
    """
    ordered: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()

    def _add_ref(label: str, raw_p: str) -> None:
        resolved = resolve_safe_repo_path(raw_p, pdir)
        if resolved is None or not resolved.is_file():
            return
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        ordered.append((label or resolved.stem, resolved))

    # Map existing cast sheet paths on disk -> CastMember so explicit refs never duplicate cast sheets
    sheet_path_to_member: dict[Path, CastMember] = {}
    for member in project.cast.values():
        for sp in member.sheet_paths or []:
            if sp:
                res_sp = resolve_safe_repo_path(sp, pdir)
                if res_sp is not None:
                    sheet_path_to_member[res_sp] = member
        for vlist in (member.variant_sheets or {}).values():
            for sp in vlist or []:
                if sp:
                    res_sp = resolve_safe_repo_path(sp, pdir)
                    if res_sp is not None:
                        sheet_path_to_member[res_sp] = member
        for st in (member.wardrobe_states or {}).values():
            for sp in st.sheet_paths or []:
                if sp:
                    res_sp = resolve_safe_repo_path(sp, pdir)
                    if res_sp is not None:
                        sheet_path_to_member[res_sp] = member

    represented_member_ids: set[str] = set()

    # 1. Explicit slot reference images
    for raw_ref in slot.reference_images:
        if raw_ref:
            resolved_explicit = resolve_safe_repo_path(raw_ref, pdir)
            owner = sheet_path_to_member.get(resolved_explicit) if resolved_explicit is not None else None
            if owner is None and resolved_explicit is not None:
                stem_low = resolved_explicit.stem.lower()
                for m_id, m_obj in project.cast.items():
                    if (
                        stem_low.startswith(f"{m_id.lower()}_sheet_")
                        or stem_low.startswith(f"{m_id.lower()}_turnaround_")
                        or any(
                            stem_low.startswith(f"{m_id.lower()}_{st_id.lower()}_")
                            for st_id in (m_obj.wardrobe_states or {})
                        )
                    ):
                        owner = m_obj
                        break
            if owner is not None:
                represented_member_ids.add(owner.id)
                _add_ref(owner.name, raw_ref)
            else:
                _add_ref(Path(raw_ref).stem, raw_ref)

    loc_obj = project.locations.get(slot.location_id) if slot.location_id else None
    loc_sheet_path = _location_sheet_path(loc_obj, pdir) if loc_obj is not None else None

    if max_refs is not None and int(max_refs) > 0:
        cap = int(max_refs)
    else:
        spec = resolve_model_capability(model_name) if model_name else None
        cap = int(spec.max_refs) if (spec is not None and spec.max_refs > 0) else 10

    if slot.panel_type == "environment":
        if loc_obj is not None and loc_sheet_path is not None and loc_sheet_path not in seen_paths:
            seen_paths.add(loc_sheet_path)
            ordered.append((f"Location: {loc_obj.name}", loc_sheet_path))
        return [p for _, p in ordered[:cap]], [lbl for lbl, _ in ordered[:cap]]

    # 2-4. Pinned, mention-matched, and single-cast fallback cast sheets
    for member in resolve_slot_cast_members(
        slot, project, has_explicit_refs=bool(ordered)
    ):
        if member.id in represented_member_ids:
            continue
        state_id = (slot.character_states or {}).get(member.id)
        sp = _cast_sheet_path(member, pdir, state_id=state_id)
        if sp:
            _add_ref(member.name, sp)

    loc_threshold = 3 if cap <= 10 else max(3, cap - 1)
    if (
        loc_obj is not None
        and loc_sheet_path is not None
        and loc_sheet_path not in seen_paths
        and _is_multi_ref_moodboard_model(model_name)
        and len(ordered) < loc_threshold
    ):
        seen_paths.add(loc_sheet_path)
        ordered.append((f"Location: {loc_obj.name}", loc_sheet_path))

    capped = ordered[:cap]
    return [p for _, p in capped], [lbl for lbl, _ in capped]


_EXPLICIT_ART_STYLE_RE = re.compile(
    r"\b(?:anime|manga|cel[\s-]+shad(?:ed|ing)|oil[\s-]+paint(?:ing)?|watercolor|gouache|"
    r"ligne[\s-]+claire|bande[\s-]+dessin(?:ee)?|photoreal(?:istic)?|hyperreal(?:istic)?|"
    r"film[\s-]+noir|noir|ink[\s-]+line(?:work)?|screentone|comic[\s-]+book|graphic[\s-]+novel|"
    r"illustration|painted[\s-]+realism|pixel[\s-]+art|3d[\s-]+render|synthwave|retro[\s-]+pulp|"
    r"storybook|sketch|charcoal|pastel|gta)\b",
    re.IGNORECASE,
)


def _resolve_slot_art_style(project: ProjectState, slot: Slot) -> str:
    """Resolve shared art-style DNA for `slot` from explicit chunks[3], location, cast, style_preset, or director_notes."""
    chunk3 = str(slot.chunks[3] if len(slot.chunks) > 3 else "").strip()
    if chunk3 and _EXPLICIT_ART_STYLE_RE.search(chunk3):
        return chunk3

    if slot.location_id and slot.location_id in project.locations:
        loc_style = (project.locations[slot.location_id].art_style or "").strip()
        if loc_style:
            return loc_style

    for pid in slot.character_profile_ids or ():
        member = project.cast.get(pid)
        if member and (member.art_style or "").strip():
            return member.art_style.strip()

    for member in project.cast.values():
        if (member.art_style or "").strip():
            return member.art_style.strip()

    preset = resolve_style_preset(getattr(project, "style_preset", None))
    if preset and (preset.get("visual_dna") or "").strip():
        return str(preset["visual_dna"]).strip()

    if (project.director_notes or "").strip():
        return " ".join(project.director_notes.strip().split())[:240]

    return ""


def _resolve_style_preset_loras(
    project: ProjectState,
    engine: EngineConfig,
    engine_registry: EngineRegistry,
    chosen_model: str | None,
) -> list[dict[str, Any]]:
    """Resolve compatible installed style LoRAs declared by `project.style_preset`."""
    preset = resolve_style_preset(getattr(project, "style_preset", None))
    if not preset:
        return []
    preferred = preset.get("preferred_loras")
    if not isinstance(preferred, list) or not preferred:
        return []

    model_str = str(chosen_model or "").strip()
    if not model_str:
        return []
    cap = resolve_model_capability(model_str, adapter=engine.adapter)
    arch_low = str((cap.arch_group if cap else "") or "").strip().lower()
    fam_low = str((cap.family if cap else "") or "").strip().lower()
    m_low = model_str.lower()
    if not arch_low:
        if any(tok in m_low for tok in ("xl", "noob", "illustrious", "pony")):
            arch_low = "sdxl"
        elif "flux_1" in m_low or "flux1" in m_low:
            arch_low = "flux1"
        elif "qwen" in m_low:
            arch_low = "qwen_image"

    installed_files: set[str] = set()
    try:
        probe = engine_registry.cached_probe(engine)
        if (
            probe is not None
            and getattr(probe, "status", None) == "unknown"
            and engine.enabled
            and engine.adapter != "blueprint"
            and callable(getattr(engine_registry, "probe", None))
        ):
            probe = engine_registry.probe(engine)
        if probe is not None and isinstance(probe.inventory, dict):
            for entry in probe.inventory.get("loras") or []:
                if isinstance(entry, dict) and entry.get("file"):
                    installed_files.add(str(entry["file"]).strip().lower())
                elif isinstance(entry, str) and entry.strip():
                    installed_files.add(entry.strip().lower())
            for raw_f in probe.inventory.get("files") or []:
                if isinstance(raw_f, str) and raw_f.strip():
                    installed_files.add(raw_f.strip().lower())
    except Exception:
        pass

    if not installed_files:
        return []

    matched: list[dict[str, Any]] = []
    for item in preferred:
        if not isinstance(item, dict):
            continue
        fname = str(item.get("file") or "").strip()
        if not fname or fname.lower() not in installed_files:
            continue
        want_arch = str(item.get("arch_group") or "").strip().lower()
        arch_ok = (
            not want_arch
            or want_arch == arch_low
            or want_arch == fam_low
            or (want_arch == "sdxl" and (arch_low.startswith("sdxl") or fam_low == "sdxl"))
        )
        if not arch_ok:
            continue
        matched.append(
            {
                "file": fname,
                "weight": float(item.get("weight", 0.85)),
                "mode": str(item.get("mode") or "all"),
                "trigger": str(item.get("trigger") or ""),
            }
        )
    return matched


class RenderService:
    """Orchestrates single-slot renders and masked/unmasked inpaints across adapters."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        project_store: ProjectStore,
        sse_bus: SSEBus,
        engine_registry: EngineRegistry,
    ) -> None:
        self.config_manager = config_manager
        self.project_store = project_store
        self.sse_bus = sse_bus
        self.engine_registry = engine_registry
        self._generic_locks_guard = threading.Lock()
        self._generic_locks: dict[str, threading.RLock] = {}

    def _get_engine_lock(self, engine: EngineConfig) -> threading.RLock:
        if engine.adapter == "draw_things_grpc":
            from panelpress.adapters.drawthings_client import get_drawthings_render_lock

            return get_drawthings_render_lock(engine.id)
        with self._generic_locks_guard:
            lock = self._generic_locks.get(engine.id)
            if lock is None:
                lock = threading.RLock()
                self._generic_locks[engine.id] = lock
            return lock

    @contextmanager
    def _track_active_render(
        self,
        *,
        engine_id: str,
        job_id: str,
        slug: str,
        page_number: int,
        slot: Slot,
        model: str | None,
        kind: Literal["render", "inpaint", "cast_sheet", "location_sheet"],
        profile_id: str | None = None,
        profile_name: str | None = None,
    ) -> Iterator[None]:
        """Track the active render/inpaint on `engine_id` for cross-tab busy reporting."""
        payload: dict[str, Any] = {
            "job_id": job_id,
            "project_slug": slug,
            "page_number": page_number,
            "slot_id": slot.slot_id,
            "panel_id": slot.panel_id,
            "model": model,
            "started_at": time.time(),
            "kind": kind,
        }
        if profile_id or kind == "cast_sheet":
            payload["profile_id"] = profile_id
            payload["profile_name"] = profile_name
        self.engine_registry.set_active_render(engine_id, payload)
        try:
            yield
        finally:
            self.engine_registry.clear_active_render(engine_id, job_id=job_id)

    def _resolve_engine(
        self,
        requested_engine_id: str | None,
        slot: Slot,
        project: ProjectState,
    ) -> tuple[EngineConfig, Any]:
        target_id = (
            requested_engine_id
            or slot.engine_id
            or project.default_image_engine_id
            or "blueprint-local"
        )
        eng = self.config_manager.get_engine(target_id)
        if eng is None:
            raise UnknownEngineError(f"Unknown image engine: {target_id!r}")
        if not eng.enabled:
            raise EngineUnavailableError(f"Engine {eng.id!r} is disabled")
        if eng.role not in {"image", "both"}:
            raise EngineUnavailableError(
                f"Engine {eng.id!r} has role={eng.role!r} and cannot render images"
            )
        adapter = self.engine_registry.get_image_adapter(eng.adapter)
        if adapter is None:
            raise EngineUnavailableError(
                f"No image adapter registered for {eng.adapter!r}"
            )
        return eng, adapter

    def _slot_native_dims(self, page: Page, slot: Slot) -> tuple[int, int]:
        tpl = KOMA_TEMPLATES.get(page.template_id)
        if tpl:
            for sdef in tpl["slots"]:
                if sdef["slot_id"] == slot.slot_id:
                    nw, nh = sdef["native_size"]
                    return int(nw), int(nh)
        return 768, 896

    def _check_protected_node(
        self,
        *,
        engine: EngineConfig,
        adapter: Any,
        model_name: str | None,
        panel_id: str,
        job_id: str | None,
        slug: str,
        slot_id: str,
        page_number: int,
    ) -> None:
        if engine.guard_policy is None:
            return
        gate = self.engine_registry.approval_gate
        probe_res = adapter.probe(engine)
        wedged_st = self.engine_registry.get_wedged_state(engine.id)
        eval_res = gate.evaluate_node_eligibility(
            engine,
            model_name=model_name or probe_res.active_model,
            probe_result=probe_res,
            wedged_state=wedged_st,
            force_refresh=True,
        )
        if not eval_res.eligible:
            self.sse_bus.publish(
                slug,
                "render.failed",
                {
                    "job_id": job_id or "",
                    "slot_id": slot_id,
                    "panel_id": panel_id,
                    "page_number": page_number,
                    "error": eval_res.reason,
                    "wedged": eval_res.wedged,
                },
            )
            self.sse_bus.publish_all(
                "engine.status",
                {
                    "engine_id": engine.id,
                    "status": "wedged" if eval_res.wedged else "degraded",
                    "summary": eval_res.reason,
                },
            )
            raise HeadroomIneligibleError(
                eval_res.reason, engine_id=engine.id, headroom=eval_res
            )

        if engine.guard_policy.require_human_approval and not gate.is_approved(
            engine, panel_id=panel_id, job_id=job_id
        ):
            app_state = gate.get_approval_state(engine)
            reason = f"{engine.name} requires human approval before rendering {panel_id}."
            self.sse_bus.publish(
                slug,
                "engine.approval_required",
                {
                    "engine_id": engine.id,
                    "scope": "panel",
                    "job_id": job_id,
                    "panel_id": panel_id,
                    "reason": reason,
                },
            )
            raise ApprovalRequiredError(
                reason,
                engine_id=engine.id,
                scope="panel",
                job_id=job_id,
                panel_id=panel_id,
                reason=reason,
                headroom=eval_res,
                approval=app_state,
            )

    def _reverify_protected_node_in_lock(
        self,
        *,
        engine: EngineConfig,
        model_name: str | None,
        panel_id: str,
        job_id: str | None,
        slug: str,
    ) -> None:
        if engine.guard_policy is None:
            return
        gate = self.engine_registry.approval_gate
        wedged_st = self.engine_registry.get_wedged_state(engine.id)
        eval_res = gate.evaluate_node_eligibility(
            engine,
            model_name=model_name,
            wedged_state=wedged_st,
            force_refresh=True,
        )
        if not eval_res.eligible:
            raise HeadroomIneligibleError(
                eval_res.reason, engine_id=engine.id, headroom=eval_res
            )
        if engine.guard_policy.require_human_approval and not gate.is_approved(
            engine, panel_id=panel_id, job_id=job_id
        ):
            app_state = gate.get_approval_state(engine)
            reason = f"{engine.name} approval expired or was revoked before render started."
            self.sse_bus.publish(
                slug,
                "engine.approval_required",
                {
                    "engine_id": engine.id,
                    "scope": "panel",
                    "job_id": job_id,
                    "panel_id": panel_id,
                    "reason": reason,
                },
            )
            raise ApprovalRequiredError(
                reason,
                engine_id=engine.id,
                scope="panel",
                job_id=job_id,
                panel_id=panel_id,
                reason=reason,
                approval=app_state,
            )

    def _compile_comfyui_prompts(
        self,
        *,
        raw_pos: str,
        raw_neg: str,
        slot: Slot,
        project: ProjectState,
        model_name: str | None,
        ref_labels: list[str],
        effective_art_style: str,
    ) -> tuple[str, str]:
        pos_text = _strip_layout_meta_phrases(
            ", ".join(part.strip() for part in str(raw_pos or "").splitlines() if part.strip())
        )
        neg_text = str(raw_neg or "").strip()
        clean_style = str(effective_art_style or "").strip()

        if slot.panel_type == "environment":
            if clean_style and clean_style.lower()[:24] not in pos_text.lower():
                pos_text = f"{pos_text}, Visual aesthetic: {clean_style}" if pos_text else clean_style
            return pos_text, neg_text

        spec = resolve_model_capability(model_name, adapter="comfyui")
        model_low = str(model_name or "").lower()
        syntax = (
            spec.prompt_syntax
            if spec is not None
            else (
                "booru_tags"
                if any(tok in model_low for tok in ("illustrious", "hassaku", "nova", "pony", "wai", "noob"))
                else "natural_prose"
            )
        )

        matched_members = resolve_slot_cast_members(
            slot,
            project,
            has_explicit_refs=bool(ref_labels),
        )
        pos_low = pos_text.lower()
        identity_parts: list[str] = []
        wardrobe_parts: list[str] = []
        acc_parts: list[str] = []
        extra_negs: list[str] = []

        for member in matched_members[:4]:
            hair = str(member.canonical_hair_lock or "").strip()
            if hair and hair.lower()[:24] not in pos_low:
                identity_parts.append(
                    f"{member.name} has {hair}"
                    if len(matched_members) > 1 and syntax != "booru_tags"
                    else (f"{member.name}: {hair}" if len(matched_members) > 1 else hair)
                )
            st_id = (slot.character_states or {}).get(member.id)
            st_obj = (member.wardrobe_states or {}).get(st_id) if st_id else None
            if st_obj is not None and (st_obj.wardrobe.strip() or st_obj.accessories.strip()):
                eff_wardrobe_raw = st_obj.wardrobe
                eff_acc_raw = st_obj.accessories
            else:
                eff_wardrobe_raw = member.default_wardrobe
                eff_acc_raw = member.accessories
            wardrobe = str(eff_wardrobe_raw or "").strip()
            if wardrobe and wardrobe.lower()[:24] not in pos_low:
                wardrobe_parts.append(
                    f"{member.name} wearing {wardrobe}"
                    if len(matched_members) > 1 and syntax != "booru_tags"
                    else wardrobe
                )
            if syntax == "booru_tags":
                acc = str(eff_acc_raw or "").strip()
                if acc and acc.lower()[:24] not in pos_low:
                    acc_parts.append(acc)
            bans = ", ".join(str(b).strip() for b in (member.negative_hair_bans or []) if str(b).strip())
            if bans:
                extra_negs.append(bans)

        parts: list[str] = []
        if syntax == "booru_tags":
            if "masterpiece" not in pos_low:
                parts.append("masterpiece, best quality, absurdres")
            if len(matched_members) <= 1 and "solo" not in pos_low:
                non_human = (
                    "no humans" in pos_low
                    or any(
                        is_non_human_subject(m.name, m.canonical_hair_lock)
                        for m in matched_members
                    )
                    or (not matched_members and is_non_human_subject("", pos_text))
                )
                if non_human:
                    parts.append("solo")
                else:
                    subj_blob = " ".join(
                        [pos_low, *(m.canonical_hair_lock.lower() for m in matched_members)]
                    )
                    if re.search(r"\b(?:1boy|boy|man|male)\b", subj_blob) and not re.search(
                        r"\b(?:1girl|girl|woman|female)\b", subj_blob
                    ):
                        parts.append("1boy, solo")
                    else:
                        parts.append("1girl, solo")
            if pos_text:
                parts.append(pos_text)
            if clean_style and clean_style.lower()[:24] not in pos_low:
                parts.append(clean_style)
            parts.extend(identity_parts)
            parts.extend(wardrobe_parts)
            parts.extend(acc_parts)
            extra_negs.append("multiple views, split screen, collage")
        else:
            if ref_labels:
                if len(ref_labels) >= 2:
                    refs_desc = ", ".join(f"{lbl}" for lbl in ref_labels[:4])
                    parts.append(
                        f"Single seamless comic panel with characters {refs_desc} preserving reference identities:"
                    )
                else:
                    parts.append(
                        f"Single seamless comic panel preserving {ref_labels[0]} reference likeness:"
                    )
            if pos_text:
                parts.append(pos_text)
            if clean_style and clean_style.lower()[:24] not in pos_low:
                parts.append(f"Visual aesthetic: {clean_style}")
            if identity_parts:
                parts.extend(identity_parts)
            if wardrobe_parts:
                parts.extend(wardrobe_parts)

        compiled_pos = ", ".join(p.strip() for p in parts if p and p.strip())
        seen_neg: set[str] = set()
        merged_neg: list[str] = []
        for chunk in [neg_text, *extra_negs]:
            for tag in chunk.split(","):
                t_clean = tag.strip()
                if not t_clean:
                    continue
                tl = t_clean.lower()
                if tl not in seen_neg:
                    seen_neg.add(tl)
                    merged_neg.append(t_clean)
        return compiled_pos, ", ".join(merged_neg)

    def _compile_prompts(
        self,
        *,
        engine: EngineConfig,
        slot: Slot,
        project: ProjectState,
        model_name: str | None,
        ref_labels: list[str],
        override_prompt: str | None = None,
        override_neg: str | None = None,
        is_masked_inpaint: bool = False,
        style_lora_triggers: list[str] | None = None,
    ) -> tuple[str, str]:
        raw_pos = (
            override_prompt
            if override_prompt is not None
            else ", ".join(c.strip() for c in slot.chunks if c and c.strip())
        )
        raw_neg = override_neg if override_neg is not None else slot.negative_prompt

        effective_art_style = _resolve_slot_art_style(project, slot)
        preset = resolve_style_preset(getattr(project, "style_preset", None))
        preset_dna = str((preset or {}).get("visual_dna") or "").strip()
        preset_neg_guard = str((preset or {}).get("negative_style_guard") or "").strip()

        # Reinforce project style_preset medium anchor so multi-slot pages never drift to photorealism
        if (
            preset_dna
            and preset_neg_guard
            and override_prompt is None
            and not is_masked_inpaint
        ):
            eff_low = (effective_art_style or "").lower()
            raw_low = (raw_pos or "").lower()
            eff_affirmed = strip_negated_photoreal_phrases(eff_low).lower()
            has_photoreal_override = any(
                tok in eff_affirmed for tok in ("photoreal", "hyperreal", "photograph")
            )
            preset_kws = [
                str(kw).strip().lower()
                for kw in (preset.get("keywords") or [])[:4]
                if str(kw).strip()
            ]
            already_anchored = (
                preset_dna[:24].lower() in eff_low
                or preset_dna[:24].lower() in raw_low
                or any(kw in eff_low for kw in preset_kws)
            )
            if not has_photoreal_override and not already_anchored:
                effective_art_style = (
                    f"{preset_dna}, {effective_art_style}"
                    if effective_art_style
                    else preset_dna
                )

        if engine.adapter == "draw_things_grpc":
            speakers = [b.speaker for b in slot.balloons if b.speaker]
            effective_cast: dict[str, CastMember] = {}
            for cid, m in project.cast.items():
                st_id = (slot.character_states or {}).get(m.id)
                st_obj = (m.wardrobe_states or {}).get(st_id) if st_id else None
                if st_obj is not None and (st_obj.wardrobe.strip() or st_obj.accessories.strip()):
                    effective_cast[cid] = m.model_copy(
                        update={
                            "default_wardrobe": st_obj.wardrobe,
                            "accessories": st_obj.accessories,
                        }
                    )
                else:
                    effective_cast[cid] = m
            pos_out, neg_out = compile_drawthings_prompt(
                positive=raw_pos,
                negative=raw_neg,
                panel_type="environment" if is_masked_inpaint else slot.panel_type,
                model_name=str(model_name or ""),
                cast=effective_cast,
                character_profile_ids=[] if is_masked_inpaint else slot.character_profile_ids,
                dialogue_speakers=[] if is_masked_inpaint else speakers,
                has_references=False if is_masked_inpaint else bool(ref_labels),
                reference_labels=[] if is_masked_inpaint else ref_labels,
                art_style=effective_art_style,
            )
        elif engine.adapter in ("comfyui", "tiiny_ai"):
            effective_ref_labels = (
                ref_labels
                if engine.adapter == "comfyui" or "qwen" in str(model_name or "").lower()
                else []
            )
            pos_out, neg_out = self._compile_comfyui_prompts(
                raw_pos=raw_pos,
                raw_neg=raw_neg,
                slot=slot,
                project=project,
                model_name=model_name,
                ref_labels=effective_ref_labels,
                effective_art_style=effective_art_style,
            )
        else:
            pos_out, neg_out = raw_pos, raw_neg

        if preset_neg_guard and not is_masked_inpaint:
            neg_low = (neg_out or "").lower()
            extra_guards = [
                tok.strip()
                for tok in preset_neg_guard.split(",")
                if tok.strip() and tok.strip().lower() not in neg_low
            ]
            if extra_guards:
                neg_out = (
                    f"{neg_out.rstrip(', ')}, {', '.join(extra_guards)}"
                    if (neg_out or "").strip()
                    else ", ".join(extra_guards)
                )

        if style_lora_triggers and not is_masked_inpaint:
            pos_low = (pos_out or "").lower()
            prefixes = [
                trig
                for trig in style_lora_triggers
                if trig.strip() and trig.strip().lower() not in pos_low
            ]
            if prefixes:
                pos_out = "".join(prefixes) + pos_out

        if project.render_mode == "bw_manga":
            pos_out, neg_out = apply_bw_manga_prompt_directives(pos_out, neg_out)
        return pos_out, neg_out

    def _finalize_and_persist(
        self,
        *,
        slug: str,
        pdir: Path,
        page_number: int,
        slot_id: str,
        panel_id: str,
        render_id: str,
        job_id: str,
        out_path: Path,
        crop_center: tuple[float, float],
        result: AdapterRenderResult,
        engine: EngineConfig,
        run_qa: bool = False,
        slot: Slot | None = None,
        project: ProjectState | None = None,
        priority: Literal["interactive", "background"] = "interactive",
        precomputed_qa_report: VlmQaReport | None = None,
        override_locked: bool = False,
        cancel_event: threading.Event | None = None,
        resolved_cast_ids: list[str] | None = None,
        reference_images_used: list[str] | None = None,
        compiled_prompt: str | None = None,
        compiled_negative_prompt: str | None = None,
        used_reference_labels: list[str] | None = None,
        cast_wardrobe_override_mode: dict[str, str] | None = None,
    ) -> tuple[Slot, PanelRender]:
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError("Render cancelled before persistence")
        crop_path = pdir / "crops" / f"{panel_id}_crop_{render_id}.png"
        resolved_cc = crop_center
        can_auto_center = (
            slot is None
            or (not slot.locked and slot.approval_state != "approved")
            or override_locked
        )
        is_default_cc = (round(crop_center[0], 2), round(crop_center[1], 2)) == (0.5, 0.35)

        if precomputed_qa_report is not None:
            qa_rep = precomputed_qa_report
            if qa_rep.face_bbox is not None and is_default_cc and can_auto_center:
                resolved_cc = qa_rep.recommended_crop_center
            extract_512_audit_crop(out_path, resolved_cc, crop_path)
        elif run_qa:
            if is_default_cc and can_auto_center:
                det = detect_face_and_eye_regions(out_path, fresh_face_detection_panel_data(slot))
                if isinstance(det, dict) and det.get("recommended_crop_center"):
                    rc = det["recommended_crop_center"]
                    resolved_cc = (float(rc[0]), float(rc[1]))
            extract_512_audit_crop(out_path, resolved_cc, crop_path)

            from panelpress.qa_service import audit_panel_image

            qa_rep = audit_panel_image(
                image_path=out_path,
                crop_path=crop_path,
                slot=slot,
                project=project,
                project_dir=pdir,
                config_manager=self.config_manager,
                engine_registry=self.engine_registry,
                use_vlm=True,
                priority=priority,
            )
            if qa_rep.face_bbox is not None and is_default_cc and can_auto_center:
                new_cc = qa_rep.recommended_crop_center
                if (round(new_cc[0], 2), round(new_cc[1], 2)) != (
                    round(resolved_cc[0], 2),
                    round(resolved_cc[1], 2),
                ):
                    resolved_cc = new_cc
                    extract_512_audit_crop(out_path, resolved_cc, crop_path)
        else:
            from panelpress.qa_service import QaImageValidationError, compute_image_cv_metrics

            try:
                cv = compute_image_cv_metrics(out_path, slot)
                if is_default_cc and can_auto_center and cv.get("recommended_crop_center"):
                    rc = cv["recommended_crop_center"]
                    resolved_cc = (float(rc[0]), float(rc[1]))
                extract_512_audit_crop(out_path, resolved_cc, crop_path)
                defects = list(cv["defects"])
                cv_passed = len(defects) == 0
                qa_rep = VlmQaReport(
                    **{
                        "pass": cv_passed,
                        "score": 92 if cv_passed else 20,
                        "vlm_mode": "deterministic_local",
                        "width": int(cv["width"]),
                        "height": int(cv["height"]),
                        "latent_aligned_64px": bool(cv["latent_aligned_64px"]),
                        "mean_luma": float(cv["mean_luma"]),
                        "std_luma": float(cv["std_luma"]),
                        "edge_energy": float(cv["edge_energy"]),
                        "face_bbox": cv["face_bbox"],
                        "eye_band_bbox": cv["eye_band_bbox"],
                        "all_face_bboxes": list(cv["all_face_bboxes"]),
                        "all_eye_band_bboxes": list(cv["all_eye_band_bboxes"]),
                        "tail_target": cv["tail_target"],
                        "face_detection_method": cv["face_detection_method"],
                        "face_confidence": cv["face_confidence"],
                        "recommended_crop_center": resolved_cc,
                        "defects": defects,
                        "reroll_recommended": not cv_passed,
                        "notes": (
                            "Basic local check only — run Visual Check for AI quality review."
                        ),
                    }
                )
            except QaImageValidationError:
                extract_512_audit_crop(out_path, resolved_cc, crop_path)
                qa_rep = VlmQaReport(
                    width=result.width,
                    height=result.height,
                    latent_aligned_64px=(result.width % 64 == 0 and result.height % 64 == 0),
                    recommended_crop_center=resolved_cc,
                    notes="Deterministic CV metrics unavailable for this image.",
                )

        rel_img = out_path.resolve().relative_to(pdir.resolve()).as_posix()
        rel_crop = crop_path.resolve().relative_to(pdir.resolve()).as_posix()
        eff_resolved_cast_ids = (
            list(resolved_cast_ids)
            if resolved_cast_ids is not None
            else (
                [m.id for m in resolve_slot_cast_members(slot, project)]
                if slot is not None and project is not None
                else []
            )
        )
        panel_render = PanelRender(
            render_id=render_id,
            image_path=rel_img,
            crop_512_path=rel_crop,
            width=result.width,
            height=result.height,
            seed=result.seed,
            engine_id=result.engine_id,
            model=result.model,
            sampler=result.sampler,
            steps=result.steps,
            cfg_scale=result.cfg_scale,
            is_inpaint=result.is_inpaint,
            qa_report=qa_rep,
            resolved_cast_ids=eff_resolved_cast_ids,
            reference_images_used=list(reference_images_used or ()),
            compiled_prompt=str(compiled_prompt or ""),
            compiled_negative_prompt=str(compiled_negative_prompt or ""),
            used_reference_labels=list(used_reference_labels or ()),
            cast_wardrobe_override_mode=dict(cast_wardrobe_override_mode or {}),
        )

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("Render cancelled before persistence")
            with self.project_store.get_lock(slug):
                if cancel_event is not None and cancel_event.is_set():
                    raise RenderCancelledError("Render cancelled before persistence")
                fresh = self.project_store.get_project(slug)
                _, target_slot = self.project_store.resolve_slot(
                    fresh, slot_id, page_number=page_number
                )
                if (target_slot.locked or target_slot.approval_state == "approved") and not override_locked:
                    raise SlotLockedError(
                        f"Slot {target_slot.panel_id} is locked/approved; pass override_locked=True to modify."
                    )
                target_slot.crop_center = resolved_cc
                target_slot.renders.append(panel_render)
                target_slot.active_render_id = render_id
                saved = self.project_store.save_project(fresh)
                updated_page = next(p for p in saved.pages if p.page_number == page_number)
                updated_slot = updated_page.slots[target_slot.slot_id]
        finally:
            if engine.guard_policy and engine.guard_policy.require_human_approval:
                self.engine_registry.approval_gate.consume_panel_approval(engine.id, panel_id)

        self.sse_bus.publish(
            slug,
            "render.completed",
            {
                "job_id": job_id,
                "slot_id": updated_slot.slot_id,
                "panel_id": panel_id,
                "page_number": page_number,
                "render": panel_render.model_dump(mode="json"),
            },
        )
        log_studio_event(
            "render.completed",
            projects_dir=self.project_store.projects_dir,
            enabled=bool(saved.telemetry_enabled),
            slug=slug,
            page_number=page_number,
            slot_id=updated_slot.slot_id,
            render_id=render_id,
            engine_id=panel_render.engine_id,
            model=panel_render.model,
            seed=panel_render.seed,
            steps=panel_render.steps,
            cfg_scale=panel_render.cfg_scale,
            qa_score=qa_rep.score if qa_rep else None,
            qa_passed=qa_rep.passed if qa_rep else None,
            resolved_cast_ids=panel_render.resolved_cast_ids,
            reference_images_used=panel_render.reference_images_used,
            used_reference_count=len(panel_render.reference_images_used),
        )
        if updated_page.composite_path:
            self._refresh_existing_page_composite(slug, page_number)
        return updated_slot, panel_render

    def _refresh_existing_page_composite(self, slug: str, page_number: int) -> None:
        from panelpress.compositor.koma import render_koma_page

        ts_ms = int(time.time() * 1000)
        rel_composite: str | None = None
        updated_at: str | None = None
        telemetry_on = False
        try:
            with self.project_store.get_lock(slug):
                proj = self.project_store.get_project(slug)
                if page_number < 1 or page_number > len(proj.pages):
                    return
                page = proj.pages[page_number - 1]
                if not page.composite_path:
                    return
                pdir = self.project_store.project_dir(slug)
                page_out = pdir / "pages" / f"page_{page_number:03d}.png"
                render_koma_page(
                    page,
                    str(page_out),
                    comic_title=proj.title,
                    project_root=pdir,
                    dialogue_font=proj.dialogue_font,
                    sfx_font=proj.sfx_font,
                    title_font=proj.title_font,
                    render_mode=proj.render_mode,
                    reading_direction=proj.reading_direction,
                    page_chrome=proj.page_chrome,
                    harmonize_tones=proj.tone_harmonization,
                    cast_names={cid: m.name for cid, m in proj.cast.items()},
                )
                rel_composite = f"pages/{page_out.name}"
                page.composite_path = rel_composite
                saved = self.project_store.save_project(proj)
                updated_at = saved.updated_at
                telemetry_on = bool(saved.telemetry_enabled)
        except Exception as exc:
            telemetry_logger.warning(
                "page.auto_composite_failed slug=%s page=%s err=%s",
                slug,
                page_number,
                exc,
            )
            return

        if rel_composite:
            composite_url = f"/api/projects/{slug}/files/{rel_composite.lstrip('/')}?t={ts_ms}"
            self.sse_bus.publish(
                slug,
                "page.composited",
                {
                    "page_number": page_number,
                    "composite_url": composite_url,
                    "updated_at": updated_at,
                },
            )
            log_studio_event(
                "page.auto_composited",
                projects_dir=self.project_store.projects_dir,
                enabled=telemetry_on,
                slug=slug,
                page_number=page_number,
                composite_path=rel_composite,
            )

    def _execute_candidate_render(
        self,
        *,
        slug: str,
        page: Page,
        slot: Slot,
        project: ProjectState,
        pdir: Path,
        engine: EngineConfig,
        adapter: Any,
        chosen_model: str | None,
        model_explicit: bool = False,
        render_id: str,
        job_id: str,
        out_path: Path,
        seed: int,
        sampler: str | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        clip_skip: int | None = None,
        shift: float | None = None,
        hires_fix: bool = False,
        upscaler: str | None = None,
        loras: list[dict[str, Any]] | None = None,
        priority: Literal["interactive", "background"] = "interactive",
        force_raw_knobs: bool = False,
        require_prompt: bool = False,
        cancel_event: threading.Event | None = None,
        receipt_out: dict[str, Any] | None = None,
    ) -> AdapterRenderResult:
        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
            )

        if (
            engine.adapter != "blueprint"
            and require_prompt
            and not any(str(c or "").strip() for c in slot.chunks)
        ):
            raise EmptySlotPromptError(
                f"Slot {slot.slot_id!r} on page {page.page_number} has empty prompt chunks; "
                "write panel prompt chunks before rendering."
            )

        prepare_unified_memory_for_image_render(
            self.config_manager,
            self.engine_registry,
            engine,
            sse_bus=self.sse_bus,
            slug=slug,
        )
        self._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=chosen_model,
            panel_id=slot.panel_id,
            job_id=job_id,
            slug=slug,
            slot_id=slot.slot_id,
            page_number=page.page_number,
        )

        width, height = self._slot_native_dims(page, slot)
        if engine.adapter in {"fal_ai", "gemini_image", "openai_image", "runpod_serverless"}:
            ref_cap = resolve_effective_max_refs(chosen_model, adapter=engine.adapter)
        else:
            ref_spec = (
                resolve_model_capability(chosen_model, adapter=engine.adapter)
                if chosen_model
                else None
            )
            ref_cap = (
                int(ref_spec.max_refs)
                if (ref_spec is not None and ref_spec.max_refs > 0)
                else 10
            )
        ref_paths, ref_labels = resolve_slot_reference_images(
            slot, project, pdir, model_name=chosen_model, max_refs=ref_cap
        )
        resolved_cast_members = resolve_slot_cast_members(
            slot, project, has_explicit_refs=bool(ref_paths)
        )
        # Align canonical_wardrobes 1:1 with ref_paths so multi-character panels can detect
        # per-character wardrobe swaps (cropping head_only ONLY for the swapping character).
        member_by_label = {m.name.strip().lower(): m for m in resolved_cast_members if m.name}
        member_by_sheet: dict[Path, CastMember] = {}
        for m in project.cast.values():
            for sp in m.sheet_paths or []:
                rp = resolve_safe_repo_path(sp, pdir)
                if rp is not None:
                    member_by_sheet[rp] = m
            for vlist in (m.variant_sheets or {}).values():
                for sp in vlist or []:
                    rp = resolve_safe_repo_path(sp, pdir)
                    if rp is not None:
                        member_by_sheet[rp] = m
            for st in (m.wardrobe_states or {}).values():
                for sp in st.sheet_paths or []:
                    rp = resolve_safe_repo_path(sp, pdir)
                    if rp is not None:
                        member_by_sheet[rp] = m
        canonical_wardrobes: list[str] = []
        ref_owners: list[tuple[CastMember | None, str]] = []
        for rp, rlbl in zip(ref_paths, ref_labels, strict=False):
            owner = member_by_sheet.get(rp) or member_by_label.get(str(rlbl or "").strip().lower())
            if owner is not None:
                st_id = (slot.character_states or {}).get(owner.id)
                st_obj = (owner.wardrobe_states or {}).get(st_id) if st_id else None
                if st_obj is not None and (st_obj.wardrobe.strip() or st_obj.accessories.strip()):
                    wardrobe_text = " ".join(
                        p for p in (st_obj.wardrobe, st_obj.accessories) if p and p.strip()
                    )
                    base_mode = f"state:{st_obj.id}"
                else:
                    wardrobe_text = " ".join(
                        p for p in (owner.default_wardrobe, owner.accessories) if p and p.strip()
                    )
                    base_mode = f"state:{st_obj.id}" if st_obj is not None else "canonical"
                canonical_wardrobes.append(wardrobe_text)
                ref_owners.append((owner, base_mode))
            else:
                canonical_wardrobes.append("")
                ref_owners.append((None, ""))
        effective_chunks = list(slot.chunks)
        while len(effective_chunks) < 4:
            effective_chunks.append("")
        # Multi-character guardrail: ONLY when slot.character_profile_ids explicitly pins 2+
        # cast members and prompt chunks omitted one of them, append their concise Cast Bible
        # identity (using state wardrobe if bound) so multi-ref renders don't drop Character 2/3.
        pinned_members: list[CastMember] = []
        if slot.panel_type != "environment" and slot.character_profile_ids:
            seen_pinned: set[str] = set()
            cast_items = list(project.cast.values())
            for raw_pid in slot.character_profile_ids:
                target = str(raw_pid or "").strip().lower()
                if not target:
                    continue
                for m in cast_items:
                    if m.id.lower() == target or m.name.lower() == target:
                        if m.id not in seen_pinned:
                            seen_pinned.add(m.id)
                            pinned_members.append(m)
                        break
        if slot.panel_type != "environment" and len(pinned_members) >= 2:
            chunks_blob = " ".join(c for c in effective_chunks if c).lower()
            missing_descs: list[str] = []
            for m in pinned_members:
                name_low = m.name.strip().lower()
                id_low = m.id.strip().lower().replace("_", " ").replace("-", " ")
                first_tok = name_low.split()[0] if name_low else ""
                mentioned = (
                    (name_low and name_low in chunks_blob)
                    or (id_low and id_low in chunks_blob)
                    or (len(first_tok) >= 4 and first_tok in chunks_blob)
                )
                if not mentioned:
                    st_id = (slot.character_states or {}).get(m.id)
                    st_obj = (m.wardrobe_states or {}).get(st_id) if st_id else None
                    if st_obj is not None and (st_obj.wardrobe.strip() or st_obj.accessories.strip()):
                        w_txt, a_txt = st_obj.wardrobe, st_obj.accessories
                    else:
                        w_txt, a_txt = m.default_wardrobe, m.accessories
                    brief = ", ".join(
                        p
                        for p in (m.canonical_hair_lock, w_txt, a_txt)
                        if p and p.strip()
                    )
                    missing_descs.append(f"{m.name} ({brief})" if brief else m.name)
            if missing_descs:
                add_clause = "Also in frame sharing the scene: " + "; ".join(missing_descs)
                effective_chunks[0] = (
                    f"{effective_chunks[0].strip()}, {add_clause}"
                    if effective_chunks[0].strip()
                    else add_clause
                )

        if slot.panel_type != "environment" and slot.balloons:
            action_chunk = str(effective_chunks[2] if len(effective_chunks) > 2 else "")
            action_low = action_chunk.lower()
            expression_keywords = (
                "smirk",
                "smile",
                "grin",
                "laugh",
                "shout",
                "yell",
                "scream",
                "snarl",
                "scowl",
                "frown",
                "glare",
                "shock",
                "gasp",
                "wide-eyed",
                "parted lips",
                "mouth open",
                "teeth",
                "whisper",
                "furrowed",
                "tears",
                "wince",
                "grimace",
                "arched brow",
                "squint",
                "expression",
                "flirt",
                "wink",
            )
            if not any(kw in action_low for kw in expression_keywords):
                styles = {str(getattr(b, "style", "speech")).lower() for b in slot.balloons}
                if "shout" in styles:
                    cue = "mouth open mid-shout, intense furrowed brows, sharp expressive gaze"
                elif "whisper" in styles:
                    cue = "leaning in with lowered lids, parted lips, conspiratorial sideways glance"
                elif "thought" in styles:
                    cue = "tense narrowed eyes, subtle smirk or tight-lipped resolve, averted sidelong gaze"
                else:
                    cue = "parted lips mid-dialogue, expressive engaged brow tension, dynamic direct eye contact"
                while len(effective_chunks) < 3:
                    effective_chunks.append("")
                effective_chunks[2] = (
                    f"{action_chunk.strip()}, {cue}" if action_chunk.strip() else cue
                )

        auto_style_loras: list[dict[str, Any]] = []
        if not loras:
            auto_style_loras = _resolve_style_preset_loras(
                project,
                engine,
                self.engine_registry,
                chosen_model,
            )
        style_lora_triggers = [
            str(item.get("trigger") or "")
            for item in auto_style_loras
            if str(item.get("trigger") or "").strip()
        ]

        slot_for_prompt = (
            slot.model_copy(update={"chunks": effective_chunks[:4]})
            if effective_chunks[:4] != list(slot.chunks)
            else slot
        )
        pos_prompt, neg_prompt = self._compile_prompts(
            engine=engine,
            slot=slot_for_prompt,
            project=project,
            model_name=chosen_model,
            ref_labels=ref_labels,
            style_lora_triggers=style_lora_triggers,
        )

        cast_wardrobe_override_mode: dict[str, str] = {}
        if ref_owners:
            pos_low_chk = (pos_prompt or " ".join(c for c in effective_chunks if c)).lower()
            per_ref_w = [str(w or "").lower() for w in canonical_wardrobes]
            c_blob = " ".join(w for w in per_ref_w if w).strip()
            has_exp_ovr = any(
                _has_wardrobe_token(pos_low_chk, tok)
                for tok in _KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS
            )
            p_garments = {
                tok: cnt
                for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS
                if (cnt := _count_wardrobe_token(pos_low_chk, tok)) > 0
            }
            p_g_keys = list(p_garments.keys())
            novel_g = [
                tok for tok in p_g_keys if c_blob and not _has_wardrobe_token(c_blob, tok)
            ]
            c_wearers: dict[str, int] = {}
            if len(per_ref_w) == len(ref_paths):
                for tok in p_g_keys:
                    c_wearers[tok] = sum(
                        1 for w in per_ref_w if w and _has_wardrobe_token(w, tok)
                    )
            surplus_g = [
                tok for tok, cnt in p_garments.items() if cnt > c_wearers.get(tok, 0)
            ]
            c_clauses = (
                _extract_character_prompt_clauses(pos_low_chk, ref_labels)
                if len(ref_labels) == len(ref_paths)
                else {}
            )
            for idx_ref, (owner, base_mode) in enumerate(ref_owners):
                if owner is None:
                    continue
                if has_exp_ovr:
                    head_only_flag = True
                elif len(ref_paths) == 1:
                    head_only_flag = bool(novel_g)
                elif len(per_ref_w) == len(ref_paths) and per_ref_w[idx_ref]:
                    w_i = per_ref_w[idx_ref]
                    ch_g = [
                        tok
                        for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS
                        if _has_wardrobe_token(w_i, tok)
                    ]
                    cl_i = c_clauses.get(idx_ref, "")
                    cl_g = (
                        [
                            tok
                            for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS
                            if _has_wardrobe_token(cl_i, tok)
                        ]
                        if cl_i
                        else []
                    )
                    if cl_g and any(tok not in ch_g for tok in cl_g):
                        head_only_flag = True
                    elif not surplus_g:
                        head_only_flag = False
                    elif any(tok in ch_g for tok in surplus_g):
                        head_only_flag = False
                    elif not ch_g or not any(tok in p_g_keys for tok in ch_g):
                        head_only_flag = True
                    elif novel_g and not all(tok in p_g_keys for tok in ch_g):
                        head_only_flag = True
                    else:
                        head_only_flag = False
                else:
                    head_only_flag = bool(novel_g)
                cast_wardrobe_override_mode[owner.id] = (
                    "custom_outfit_head_only" if head_only_flag else base_mode
                )

        if receipt_out is not None:
            pdir_res = pdir.resolve()
            rel_refs: list[str] = []
            for rp in ref_paths:
                try:
                    rel_refs.append(rp.resolve().relative_to(pdir_res).as_posix())
                except ValueError:
                    rel_refs.append(rp.name)
            receipt_out["resolved_cast_ids"] = [m.id for m in resolved_cast_members]
            receipt_out["reference_images_used"] = rel_refs
            receipt_out["compiled_prompt"] = pos_prompt
            receipt_out["compiled_negative_prompt"] = neg_prompt
            receipt_out["used_reference_labels"] = list(ref_labels)
            receipt_out["cast_wardrobe_override_mode"] = cast_wardrobe_override_mode

        eff_loras: list[dict[str, Any]] = []
        seen_lora_files: set[str] = set()

        def _add_lora(fname: str | None, weight: float, mode: str = "all") -> None:
            clean = str(fname or "").strip()
            if not clean:
                return
            key = clean.lower()
            if key in seen_lora_files:
                return
            seen_lora_files.add(key)
            eff_loras.append({"file": clean, "weight": float(weight), "mode": mode or "all"})

        if loras:
            if slot.panel_type != "environment":
                for item in loras:
                    if isinstance(item, dict):
                        _add_lora(
                            item.get("file"),
                            float(item.get("weight", 0.75)),
                            str(item.get("mode") or "all"),
                        )
        else:
            if slot.panel_type != "environment":
                for lspec in slot.loras or []:
                    _add_lora(lspec.file, lspec.weight, lspec.mode)
                if slot.lora_name:
                    _add_lora(slot.lora_name, slot.lora_strength, "all")
                for cid in slot.character_profile_ids or []:
                    member = project.cast.get(cid)
                    if member and member.lora_name:
                        _add_lora(member.lora_name, member.lora_strength, "all")
            for st_lora in auto_style_loras:
                _add_lora(
                    st_lora.get("file"),
                    float(st_lora.get("weight", 0.85)),
                    str(st_lora.get("mode") or "all"),
                )

        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _emit(event_type: str, data: dict[str, Any]) -> None:
            payload = dict(data)
            payload.setdefault("job_id", job_id)
            payload.setdefault("slot_id", slot.slot_id)
            payload.setdefault("panel_id", slot.panel_id)
            payload.setdefault("page_number", page.page_number)
            self.sse_bus.publish(slug, event_type, payload)

        eng_lock = self._get_engine_lock(engine)
        lock_ctx = (
            acquire_drawthings_render_lock(
                engine,
                slot.panel_id,
                cancel_event=cancel_event,
                model=chosen_model,
            )
            if engine.adapter == "draw_things_grpc"
            else eng_lock
        )

        with lock_ctx:
            self._reverify_protected_node_in_lock(
                engine=engine,
                model_name=chosen_model,
                panel_id=slot.panel_id,
                job_id=job_id,
                slug=slug,
            )
            with self.engine_registry.approval_gate.render_cancel_scope(
                engine.id, cancel_event
            ) as eff_cancel:
                explicit_knobs: set[str] = set()
                if sampler is not None or slot.sampler is not None:
                    explicit_knobs.add("sampler")
                if steps is not None or slot.steps is not None:
                    explicit_knobs.add("steps")
                if cfg_scale is not None or slot.cfg_scale is not None:
                    explicit_knobs.add("cfg_scale")
                if clip_skip is not None or slot.clip_skip is not None:
                    explicit_knobs.add("clip_skip")
                if shift is not None or slot.shift is not None:
                    explicit_knobs.add("shift")
                if hires_fix:
                    explicit_knobs.add("hires_fix")
                if upscaler is not None:
                    explicit_knobs.add("upscaler")
                reg_spec = (
                    resolve_model_capability(chosen_model, adapter=engine.adapter)
                    if chosen_model
                    else None
                )
                eff_sampler = (
                    sampler
                    or slot.sampler
                    or (reg_spec.sampler_defaults.sampler if reg_spec is not None else None)
                    or "DPM++ 2M AYS"
                )
                eff_steps = int(
                    steps
                    if steps is not None
                    else (
                        slot.steps
                        if slot.steps is not None
                        else (
                            reg_spec.sampler_defaults.steps
                            if reg_spec is not None
                            else 24
                        )
                    )
                )
                eff_cfg_scale = float(
                    cfg_scale
                    if cfg_scale is not None
                    else (
                        slot.cfg_scale
                        if slot.cfg_scale is not None
                        else (
                            reg_spec.sampler_defaults.cfg_scale
                            if reg_spec is not None
                            else 5.5
                        )
                    )
                )
                adapter_req = AdapterRenderRequest(
                    job_id=job_id,
                    project_slug=slug,
                    page_number=page.page_number,
                    slot_id=slot.slot_id,
                    panel_id=slot.panel_id,
                    render_id=render_id,
                    out_path=out_path,
                    width=width,
                    height=height,
                    chunks=(
                        effective_chunks[0],
                        effective_chunks[1],
                        effective_chunks[2],
                        effective_chunks[3],
                    ),
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    panel_type=slot.panel_type,
                    shot_scale=slot.shot_scale,
                    seed=int(seed),
                    model=chosen_model,
                    model_explicit=model_explicit,
                    sampler=eff_sampler,
                    steps=eff_steps,
                    cfg_scale=eff_cfg_scale,
                    clip_skip=int(clip_skip if clip_skip is not None else (slot.clip_skip if slot.clip_skip is not None else 2)),
                    shift=float(shift if shift is not None else (slot.shift if slot.shift is not None else 1.0)),
                    hires_fix=hires_fix,
                    upscaler=upscaler,
                    loras=eff_loras,
                    reference_images=ref_paths,
                    reference_labels=ref_labels,
                    canonical_wardrobes=canonical_wardrobes,
                    crop_center=slot.crop_center,
                    priority=priority,
                    force_raw_knobs=force_raw_knobs,
                    explicit_knobs=explicit_knobs,
                    explicit_knobs_tracked=True,
                    cancel_event=eff_cancel,
                )
                try:
                    with self._track_active_render(
                        engine_id=engine.id,
                        job_id=job_id,
                        slug=slug,
                        page_number=page.page_number,
                        slot=slot,
                        model=chosen_model,
                        kind="render",
                    ):
                        result = adapter.render_panel(engine, adapter_req, emit_event=_emit)
                    self.engine_registry.clear_wedged(engine.id)
                    return result
                except Exception as exc:
                    wedged = is_drawthings_wedge_error(exc)
                    is_cancelled = eff_cancel.is_set() or (
                        "cancelled" in str(exc).lower() or "revoked" in str(exc).lower()
                    )
                    if wedged and not is_cancelled:
                        self.engine_registry.mark_wedged(
                            engine.id, str(exc), panel_id=slot.panel_id
                        )
                        self.sse_bus.publish_all(
                            "engine.status",
                            {
                                "engine_id": engine.id,
                                "status": "wedged",
                                "summary": str(exc)[:200],
                            },
                        )
                    self.sse_bus.publish(
                        slug,
                        "render.failed",
                        {
                            "job_id": job_id,
                            "slot_id": slot.slot_id,
                            "panel_id": slot.panel_id,
                            "page_number": page.page_number,
                            "error": str(exc),
                            "wedged": wedged and not is_cancelled,
                            "cancelled": is_cancelled,
                        },
                    )
                    if is_cancelled:
                        raise RenderCancelledError(str(exc)) from exc
                    raise

    def _resolve_auto_reference_model(
        self,
        *,
        engine: EngineConfig,
        slot: Slot,
        project: ProjectState,
        pdir: Path,
        chosen_model: str | None,
        explicit_model: str | None,
    ) -> str | None:
        """
        When the user/slot did not lock a specific model and cast reference sheets exist on a
        Draw Things engine, automatically upgrade from non-reference SDXL defaults to an installed
        reference-capable model (Qwen Image 2.1 / FLUX Kontext) before prompt compilation so
        prompts match the upgraded architecture and cast sheets are actually consumed.
        """
        if (
            explicit_model is not None
            or engine.adapter != "draw_things_grpc"
            or slot.panel_type == "environment"
        ):
            return chosen_model
        ref_paths_now, _ = resolve_slot_reference_images(slot, project, pdir)
        if not ref_paths_now:
            return chosen_model
        chosen_spec = resolve_model_capability(chosen_model, adapter=engine.adapter)
        chosen_low = str(chosen_model or "").lower()
        if (
            (chosen_spec is not None and (chosen_spec.supports_kontext or chosen_spec.supports_multi_ref))
            or any(
                tok in chosen_low
                for tok in ("qwen_image", "qwen-image", "kontext", "klein")
            )
        ):
            return chosen_model
        probe = self.engine_registry.cached_probe(engine)
        has_probe_models = bool(
            probe
            and (
                probe.models
                or ((probe.inventory or {}).get("models") if isinstance(probe.inventory, dict) else None)
            )
        )
        if not has_probe_models and engine.enabled:
            try:
                probe = self.engine_registry.probe(engine)
            except Exception:
                pass
        still_files = [
            str(m.get("file") or "").strip()
            for m in (((probe.inventory or {}) if probe else {}).get("models") or [])
            if isinstance(m, dict)
            and m.get("file")
            and not is_video_model_name(str(m.get("file")))
        ]
        if not still_files and probe and probe.models:
            still_files = [
                str(f).strip()
                for f in probe.models
                if f and not is_video_model_name(str(f))
            ]
        ref_candidate = next(
            (f for f in still_files if f.lower() == "qwen_image_2.1_turbo_q8p.ckpt"),
            None,
        ) or next(
            (
                f
                for f in still_files
                if any(
                    tok in f.lower()
                    for tok in ("qwen_image_2.1", "qwen-image-2.1", "qwen_image", "kontext")
                )
            ),
            None,
        )
        return ref_candidate or chosen_model

    def render_slot(
        self,
        slug: str,
        slot_id_or_panel_id: str,
        req: RenderRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        page, slot = self.project_store.resolve_slot(
            project, slot_id_or_panel_id, page_number=req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to re-render."
            )

        engine, adapter = self._resolve_engine(req.engine_id, slot, project)
        explicit_model = req.model or slot.model
        extra_img_model = (
            str((engine.extra or {}).get("default_image_model") or "").strip() or None
            if engine.role == "both"
            else None
        )
        chosen_model = explicit_model or extra_img_model or engine.default_model
        if engine.adapter == "tiiny_ai" and chosen_model and not self._is_tiiny_image_model_name(chosen_model):
            chosen_model = None
        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
            )
        if (
            engine.adapter != "blueprint"
            and req.require_prompt
            and not any(str(c or "").strip() for c in slot.chunks)
        ):
            raise EmptySlotPromptError(
                f"Slot {slot.slot_id!r} on page {page.page_number} has empty prompt chunks; "
                "write panel prompt chunks before rendering."
            )
        job_id = req.job_id or f"job_{uuid4().hex[:8]}"
        render_id = f"ren_{uuid4().hex[:10]}"
        pdir = self.project_store.project_dir(clean_slug)
        out_path = pdir / "panels" / f"{slot.panel_id}_{render_id}.png"
        if req.seed is not None:
            eff_seed = int(req.seed)
        elif slot.seed is not None:
            eff_seed = int(slot.seed)
        else:
            used_seeds = {int(r.seed) for r in (slot.renders or []) if r.seed is not None}
            slot_idx = (
                max(0, int(slot.slot_id[1:]) - 1)
                if slot.slot_id.startswith("s") and slot.slot_id[1:].isdigit()
                else 0
            )
            candidate_seed = 888201 + max(0, int(page.page_number) - 1) * 1009 + slot_idx * 101
            while candidate_seed in used_seeds:
                candidate_seed += 17
            eff_seed = candidate_seed

        generated_cast_sheets: list[dict[str, Any]] = []
        if (
            req.ensure_cast_sheets
            and engine.adapter != "blueprint"
            and slot.panel_type != "environment"
        ):
            missing_members = find_missing_cast_sheets_for_slot(slot, project, pdir)
            if missing_members:
                dedicated = self._find_dedicated_charsheet_engine()
                fallback_eid = None if dedicated is not None else engine.id
                for member in missing_members:
                    raw_state_id = (slot.character_states or {}).get(member.id)
                    valid_state_id = (
                        raw_state_id
                        if (raw_state_id and raw_state_id in (member.wardrobe_states or {}))
                        else None
                    )
                    if valid_state_id and _cast_sheet_path(member, pdir, state_id=None) is None:
                        base_cs_res = self.render_cast_sheet(
                            clean_slug,
                            member.id,
                            engine_id=fallback_eid,
                            model=None,
                            job_id=job_id,
                            cancel_event=cancel_event,
                        )
                        generated_cast_sheets.append(
                            {
                                "profile_id": member.id,
                                "profile_name": member.name,
                                "state_id": None,
                                "sheet_path": base_cs_res.get("sheet_path"),
                                "engine_id": base_cs_res.get("engine_id"),
                                "model": base_cs_res.get("model"),
                            }
                        )
                    self.sse_bus.publish(
                        clean_slug,
                        "cast_sheet.auto_generating",
                        {
                            "project_slug": clean_slug,
                            "job_id": job_id,
                            "slot_id": slot.slot_id,
                            "panel_id": slot.panel_id,
                            "page_number": page.page_number,
                            "profile_id": member.id,
                            "profile_name": member.name,
                            "state_id": valid_state_id,
                        },
                    )
                    cs_res = self.render_cast_sheet(
                        clean_slug,
                        member.id,
                        state_id=valid_state_id,
                        engine_id=fallback_eid,
                        model=None,
                        job_id=job_id,
                        cancel_event=cancel_event,
                    )
                    generated_cast_sheets.append(
                        {
                            "profile_id": member.id,
                            "profile_name": member.name,
                            "state_id": valid_state_id,
                            "sheet_path": cs_res.get("sheet_path"),
                            "engine_id": cs_res.get("engine_id"),
                            "model": cs_res.get("model"),
                        }
                    )
                project = self.project_store.get_project(clean_slug)
                page, slot = self.project_store.resolve_slot(
                    project, slot.slot_id, page_number=page.page_number
                )

        chosen_model = self._resolve_auto_reference_model(
            engine=engine,
            slot=slot,
            project=project,
            pdir=pdir,
            chosen_model=chosen_model,
            explicit_model=explicit_model,
        )

        receipt_meta: dict[str, Any] = {}
        result = self._execute_candidate_render(
            slug=clean_slug,
            page=page,
            slot=slot,
            project=project,
            pdir=pdir,
            engine=engine,
            adapter=adapter,
            chosen_model=chosen_model,
            model_explicit=bool(explicit_model),
            render_id=render_id,
            job_id=job_id,
            out_path=out_path,
            seed=eff_seed,
            sampler=req.sampler,
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            clip_skip=req.clip_skip,
            shift=req.shift,
            hires_fix=req.hires_fix,
            upscaler=req.upscaler,
            loras=req.loras,
            priority=req.priority,
            force_raw_knobs=req.force_raw_knobs,
            require_prompt=req.require_prompt,
            cancel_event=cancel_event,
            receipt_out=receipt_meta,
        )

        updated_slot, panel_render = self._finalize_and_persist(
            slug=clean_slug,
            pdir=pdir,
            page_number=page.page_number,
            slot_id=slot.slot_id,
            panel_id=slot.panel_id,
            render_id=render_id,
            job_id=job_id,
            out_path=result.image_path,
            crop_center=slot.crop_center,
            result=result,
            engine=engine,
            run_qa=req.run_qa,
            slot=slot,
            project=project,
            priority=req.priority,
            override_locked=req.override_locked,
            cancel_event=cancel_event,
            resolved_cast_ids=receipt_meta.get("resolved_cast_ids"),
            reference_images_used=receipt_meta.get("reference_images_used"),
            compiled_prompt=receipt_meta.get("compiled_prompt"),
            compiled_negative_prompt=receipt_meta.get("compiled_negative_prompt"),
            used_reference_labels=receipt_meta.get("used_reference_labels"),
            cast_wardrobe_override_mode=receipt_meta.get("cast_wardrobe_override_mode"),
        )
        return {
            "ok": True,
            "page_number": page.page_number,
            "slot": updated_slot.model_dump(mode="json"),
            "render": panel_render.model_dump(mode="json"),
            "generated_cast_sheets": generated_cast_sheets,
        }

    def preview_inpaint_mask(
        self,
        slug: str,
        slot_id_or_panel_id: str,
        req: InpaintRequest,
    ) -> dict[str, Any]:
        """Read-only dry run of an inpaint request's mask (nothing is rendered or queued).

        Builds the mask with the exact decode/validate functions ``inpaint_slot`` uses
        (``decode_inpaint_mask_candidate`` + ``validate_inpaint_mask``), so
        ``would_pass_directive5`` predicts precisely whether a real call clears the Directive 5
        fail-fast gate. Never resolves an engine, never consults the Protected Node gate,
        never writes mask files, and never submits a job.
        """
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        page, slot = self.project_store.resolve_slot(
            project, slot_id_or_panel_id, page_number=req.page_number
        )
        pdir = self.project_store.project_dir(clean_slug)
        active_ren = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            slot.renders[-1] if slot.renders else None,
        )
        if active_ren is None:
            raise FileNotFoundError(f"Slot {slot.panel_id} has no rendered image to inpaint.")
        init_path = resolve_safe_repo_path(active_ren.image_path, pdir)
        if init_path is None:
            raise PermissionError("Active render image path escapes project root")
        if not init_path.is_file():
            raise FileNotFoundError(f"Active render image not found: {active_ren.image_path}")
        try:
            with Image.open(init_path) as init_im:
                init_im.load()
                img_w, img_h = init_im.size
        except (UnidentifiedImageError, OSError) as exc:
            raise MaskValidationError(
                f"Corrupt or unreadable active render image {active_ren.image_path}: {exc}"
            ) from exc
        width = max(64, (img_w // 64) * 64)
        height = max(64, (img_h // 64) * 64)

        error: str | None = None
        cand: InpaintMaskCandidate | None = None
        candidate_copy: Image.Image | None = None
        validated: Image.Image | None = None
        try:
            cand = decode_inpaint_mask_candidate(
                req=req,
                pdir=pdir,
                init_image_path=init_path,
                target_width=width,
                target_height=height,
            )
            if cand.is_masked:
                if cand.mask_im is not None:
                    candidate_copy = cand.mask_im.copy()
                _, validated = validate_inpaint_mask(
                    cand.mask_im,
                    cand.existing_mask_path,
                    auto_align=req.auto_align,
                    target_width=width,
                    target_height=height,
                )
        except MaskValidationError as exc:
            error = str(exc)

        shown = validated if validated is not None else candidate_copy
        mask_size: list[int] | None = None
        active_pixels = 0
        bbox: list[int] | None = None
        mask_png_b64: str | None = None
        if shown is not None:
            mask_size = [shown.width, shown.height]
            mask_l = extract_mask_luma(shown)
            try:
                active_pixels = int(np.count_nonzero(np.asarray(mask_l, dtype=np.uint8) > 127))
                view = mask_l.resize((img_w, img_h), Image.Resampling.NEAREST)
            finally:
                mask_l.close()
            view_arr = np.asarray(view, dtype=np.uint8) > 127
            ys, xs = np.nonzero(view_arr)
            if xs.size:
                bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            buf = io.BytesIO()
            view.save(buf, format="PNG", optimize=True)
            mask_png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            view.close()

        is_masked = bool(cand is not None and cand.is_masked)
        locked = bool(slot.locked or slot.approval_state == "approved")
        return {
            "ok": True,
            "dry_run": True,
            "slot_id": slot.slot_id,
            "panel_id": slot.panel_id,
            "page_number": page.page_number,
            "render_id": active_ren.render_id,
            "image_path": active_ren.image_path,
            "image_size": [img_w, img_h],
            "aligned_size": [width, height],
            "masked": is_masked,
            "mask_source": cand.source if cand is not None else "none",
            "region_resolved": cand.region_resolved if cand is not None else None,
            "region_requested": cand.region_requested if cand is not None else None,
            "mask_size": mask_size,
            "mask_active_pixels": active_pixels,
            "mask_bbox_px": bbox,
            "would_pass_directive5": error is None,
            "directive5_error": error,
            "slot_locked": locked,
            "requires_override_locked": bool(locked and not req.override_locked),
            "mask_png_b64": mask_png_b64,
        }

    def inpaint_slot(
        self,
        slug: str,
        slot_id_or_panel_id: str,
        req: InpaintRequest,
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        page, slot = self.project_store.resolve_slot(
            project, slot_id_or_panel_id, page_number=req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to inpaint."
            )

        pdir = self.project_store.project_dir(clean_slug)
        active_ren = next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            slot.renders[-1] if slot.renders else None,
        )
        if active_ren is None:
            raise FileNotFoundError(
                f"Slot {slot.panel_id} has no rendered image to inpaint."
            )
        init_path = resolve_safe_repo_path(active_ren.image_path, pdir)
        if init_path is None:
            raise PermissionError("Active render image path escapes project root")
        if not init_path.is_file():
            raise FileNotFoundError(
                f"Active render image not found: {active_ren.image_path}"
            )

        try:
            with Image.open(init_path) as init_im:
                init_im.load()
                width = max(64, (init_im.width // 64) * 64)
                height = max(64, (init_im.height // 64) * 64)
        except (UnidentifiedImageError, OSError) as exc:
            raise MaskValidationError(
                f"Corrupt or unreadable active render image {active_ren.image_path}: {exc}"
            ) from exc

        job_id = req.job_id or f"job_{uuid4().hex[:8]}"
        render_id = f"ren_{uuid4().hex[:10]}"

        # Directive 5 fail-fast validation BEFORE Protected Node Gate or GPU queue
        # (deferring mask PNG write until gate/headroom checks succeed)
        is_masked, mask_path, pending_mask_im = prepare_inpaint_mask_image(
            req=req,
            pdir=pdir,
            init_image_path=init_path,
            target_width=width,
            target_height=height,
        )
        try:
            engine, adapter = self._resolve_engine(req.engine_id, slot, project)
            explicit_model = req.model or slot.model
            extra_img_model = (
                str((engine.extra or {}).get("default_image_model") or "").strip() or None
                if engine.role == "both"
                else None
            )
            chosen_model = explicit_model or extra_img_model or engine.default_model
            if engine.adapter == "tiiny_ai" and chosen_model and not self._is_tiiny_image_model_name(chosen_model):
                chosen_model = None
            if is_video_model_name(chosen_model):
                raise ValueError(
                    f"Video model {chosen_model!r} is rejected for still panel rendering"
                )

            prepare_unified_memory_for_image_render(
                self.config_manager,
                self.engine_registry,
                engine,
                sse_bus=self.sse_bus,
                slug=clean_slug,
            )
            self._check_protected_node(
                engine=engine,
                adapter=adapter,
                model_name=chosen_model,
                panel_id=slot.panel_id,
                job_id=job_id,
                slug=clean_slug,
                slot_id=slot.slot_id,
                page_number=page.page_number,
            )

            pos_prompt, neg_prompt = self._compile_prompts(
                engine=engine,
                slot=slot,
                project=project,
                model_name=chosen_model,
                ref_labels=[],
                override_prompt=req.prompt,
                override_neg=req.negative_prompt,
                is_masked_inpaint=bool(is_masked and req.prompt and req.prompt.strip()),
            )

            out_path = pdir / "panels" / f"{slot.panel_id}_{render_id}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            def _emit(event_type: str, data: dict[str, Any]) -> None:
                payload = dict(data)
                payload.setdefault("job_id", job_id)
                payload.setdefault("slot_id", slot.slot_id)
                payload.setdefault("panel_id", slot.panel_id)
                payload.setdefault("page_number", page.page_number)
                self.sse_bus.publish(clean_slug, event_type, payload)

            eng_lock = self._get_engine_lock(engine)
            lock_ctx = (
                acquire_drawthings_render_lock(
                    engine,
                    slot.panel_id,
                    cancel_event=cancel_event,
                    model=chosen_model,
                )
                if engine.adapter == "draw_things_grpc"
                else eng_lock
            )

            with lock_ctx:
                self._reverify_protected_node_in_lock(
                    engine=engine,
                    model_name=chosen_model,
                    panel_id=slot.panel_id,
                    job_id=job_id,
                    slug=clean_slug,
                )
                if is_masked and mask_path is None and pending_mask_im is not None:
                    masks_dir = pdir / "masks"
                    masks_dir.mkdir(parents=True, exist_ok=True)
                    mask_path = masks_dir / f"{slot.panel_id}_mask_{render_id}.png"
                    pending_mask_im.save(mask_path, format="PNG")
                    pending_mask_im.close()
                    pending_mask_im = None
                with self.engine_registry.approval_gate.render_cancel_scope(
                    engine.id, cancel_event
                ) as eff_cancel:
                    inpaint_explicit_knobs: set[str] = set()
                    if req.sampler is not None or slot.sampler is not None:
                        inpaint_explicit_knobs.add("sampler")
                    if req.steps is not None or slot.steps is not None:
                        inpaint_explicit_knobs.add("steps")
                    if req.cfg_scale is not None or slot.cfg_scale is not None:
                        inpaint_explicit_knobs.add("cfg_scale")
                    if req.clip_skip is not None or slot.clip_skip is not None:
                        inpaint_explicit_knobs.add("clip_skip")
                    if req.shift is not None or slot.shift is not None:
                        inpaint_explicit_knobs.add("shift")
                    adapter_req = AdapterInpaintRequest(
                        job_id=job_id,
                        project_slug=clean_slug,
                        page_number=page.page_number,
                        slot_id=slot.slot_id,
                        panel_id=slot.panel_id,
                        render_id=render_id,
                        out_path=out_path,
                        width=width,
                        height=height,
                        chunks=(
                            slot.chunks[0],
                            slot.chunks[1],
                            slot.chunks[2],
                            slot.chunks[3],
                        ),
                        prompt=pos_prompt,
                        negative_prompt=neg_prompt,
                        panel_type=slot.panel_type,
                        shot_scale=slot.shot_scale,
                        seed=int(req.seed if req.seed is not None else 94105),
                        model=chosen_model,
                        sampler=req.sampler or slot.sampler or "DPM++ 2M AYS",
                        steps=int(req.steps if req.steps is not None else (slot.steps if slot.steps is not None else 24)),
                        cfg_scale=float(req.cfg_scale if req.cfg_scale is not None else (slot.cfg_scale if slot.cfg_scale is not None else 5.5)),
                        clip_skip=int(req.clip_skip if req.clip_skip is not None else (slot.clip_skip if slot.clip_skip is not None else 2)),
                        shift=float(req.shift if req.shift is not None else (slot.shift if slot.shift is not None else 1.0)),
                        crop_center=slot.crop_center,
                        force_raw_knobs=req.force_raw_knobs,
                        explicit_knobs=inpaint_explicit_knobs,
                        explicit_knobs_tracked=True,
                        cancel_event=eff_cancel,
                        init_image_path=init_path,
                        mask_path=mask_path,
                        strength=float(req.strength),
                        is_masked=is_masked,
                        auto_align=bool(req.auto_align),
                    )
                    try:
                        with self._track_active_render(
                            engine_id=engine.id,
                            job_id=job_id,
                            slug=clean_slug,
                            page_number=page.page_number,
                            slot=slot,
                            model=chosen_model,
                            kind="inpaint",
                        ):
                            result = adapter.inpaint_panel(engine, adapter_req, emit_event=_emit)
                        self.engine_registry.clear_wedged(engine.id)
                    except Exception as exc:
                        wedged = is_drawthings_wedge_error(exc)
                        is_cancelled = eff_cancel.is_set() or (
                            "cancelled" in str(exc).lower() or "revoked" in str(exc).lower()
                        )
                        if wedged and not is_cancelled:
                            self.engine_registry.mark_wedged(
                                engine.id, str(exc), panel_id=slot.panel_id
                            )
                            self.sse_bus.publish_all(
                                "engine.status",
                                {
                                    "engine_id": engine.id,
                                    "status": "wedged",
                                    "summary": str(exc)[:200],
                                },
                            )
                        self.sse_bus.publish(
                            clean_slug,
                            "render.failed",
                            {
                                "job_id": job_id,
                                "slot_id": slot.slot_id,
                                "panel_id": slot.panel_id,
                                "page_number": page.page_number,
                                "error": str(exc),
                                "wedged": wedged and not is_cancelled,
                                "cancelled": is_cancelled,
                            },
                        )
                        if is_cancelled:
                            raise RenderCancelledError(str(exc)) from exc
                        raise
        finally:
            if pending_mask_im is not None:
                pending_mask_im.close()

        is_masked_prompted = bool(is_masked and req.prompt and req.prompt.strip())
        inpaint_cast_ids = (
            []
            if is_masked_prompted
            else [m.id for m in resolve_slot_cast_members(slot, project)]
        )
        updated_slot, panel_render = self._finalize_and_persist(
            slug=clean_slug,
            pdir=pdir,
            page_number=page.page_number,
            slot_id=slot.slot_id,
            panel_id=slot.panel_id,
            render_id=render_id,
            job_id=job_id,
            out_path=result.image_path,
            crop_center=slot.crop_center,
            result=result,
            engine=engine,
            slot=slot,
            project=project,
            override_locked=req.override_locked,
            cancel_event=cancel_event,
            resolved_cast_ids=inpaint_cast_ids,
            compiled_prompt=pos_prompt,
            compiled_negative_prompt=neg_prompt,
        )
        return {
            "ok": True,
            "page_number": page.page_number,
            "slot": updated_slot.model_dump(mode="json"),
            "render": panel_render.model_dump(mode="json"),
        }

    def _find_dedicated_charsheet_engine(
        self,
    ) -> tuple[EngineConfig, Any, str] | None:
        """Return the first online enabled image engine exposing a dedicated character-sheet model."""
        for eng in self.config_manager.load().engines:
            if not eng.enabled or eng.role not in {"image", "both"}:
                continue
            adp = self.engine_registry.get_image_adapter(eng.adapter)
            if adp is None or not hasattr(adp, "resolve_charsheet_model"):
                continue
            try:
                cs_model = adp.resolve_charsheet_model(eng)
            except Exception:
                cs_model = None
            if cs_model:
                return eng, adp, str(cs_model)
        return None

    @staticmethod
    def _is_tiiny_image_model_name(model_name: str | None) -> bool:
        low = str(model_name or "").strip().lower()
        return any(
            tok in low
            for tok in ("characterdesignsheet", "z-image", "z_image", "qwen-image", "qwen_image")
        )

    def build_cast_sheet_spec(
        self,
        slug: str,
        profile_id: str,
        *,
        state_id: str | None = None,
        engine_id: str | None = None,
        model: str | None = None,
        use_qwen_charsheet: bool = False,
        seed: int | None = None,
        sheet_layout: CastSheetLayout | None = None,
        pose_preset: CastSheetPosePreset | None = None,
        use_pose_controlnet: bool | None = None,
        art_style: str | None = None,
        sheet_notes: str | None = None,
        custom_prompt: str | None = None,
        custom_negative: str | None = None,
        width: int | None = None,
        height: int | None = None,
        reference_image_path: str | None = None,
        member_override: dict[str, Any] | None = None,
        view_angle: str = "sheet",
    ) -> dict[str, Any]:
        """
        Resolve the exact engine, model, capabilities, geometry, seed, Pose ControlNet,
        and model-native prompts for a character sheet without running inference.
        """
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        base_member = project.cast.get(profile_id)
        if base_member is None:
            raise KeyError(f"Cast profile {profile_id!r} not found")

        if member_override:
            merged = base_member.model_dump()
            for k, v in member_override.items():
                if k != "id" and k in CastMember.model_fields and v is not None:
                    merged[k] = v
            member = CastMember.model_validate(merged)
        else:
            member = base_member

        clean_state_id = str(state_id or "").strip() or None
        state_obj: CastWardrobeState | None = None
        is_wardrobe_override = False
        if clean_state_id is not None:
            state_obj = (member.wardrobe_states or {}).get(clean_state_id)
            if state_obj is None:
                raise KeyError(
                    f"Wardrobe state {clean_state_id!r} not found for cast profile {profile_id!r}"
                )
            has_state_clothing = bool(
                state_obj.wardrobe.strip() or state_obj.accessories.strip()
            )
            is_wardrobe_override = has_state_clothing
            eff_state_wardrobe = (
                state_obj.wardrobe.strip()
                if state_obj.wardrobe.strip()
                else ("" if state_obj.accessories.strip() else member.default_wardrobe)
            )
            eff_state_accessories = (
                state_obj.accessories.strip()
                if has_state_clothing
                else member.accessories
            )
            eff_state_notes = ", ".join(
                p
                for p in (member.sheet_notes, state_obj.sheet_notes)
                if p and p.strip()
            )
            member = member.model_copy(
                update={
                    "default_wardrobe": eff_state_wardrobe,
                    "accessories": eff_state_accessories,
                    "sheet_notes": eff_state_notes,
                }
            )

        pdir = self.project_store.project_dir(clean_slug)
        ref_paths: list[Path] = []
        ref_labels: list[str] = []
        rel_ref_path: str | None = None
        effective_ref_input = (reference_image_path or "").strip()
        if not effective_ref_input and clean_state_id is not None:
            base_portrait = _cast_sheet_path(base_member, pdir, state_id=None)
            if base_portrait:
                effective_ref_input = base_portrait

        if effective_ref_input:
            resolved_ref = resolve_safe_repo_path(effective_ref_input, pdir)
            if resolved_ref is None:
                raise PermissionError("reference_image_path escapes project root")
            if not resolved_ref.is_file():
                raise FileNotFoundError(
                    f"Reference image not found: {effective_ref_input}"
                )
            rel_ref_path = resolved_ref.resolve().relative_to(pdir.resolve()).as_posix()
            ref_paths = [resolved_ref]
            ref_labels = [member.name]

        cast_slot_id = "s1"
        panel_id = (
            f"cast_{profile_id}_{clean_state_id}"
            if clean_state_id is not None
            else f"cast_{profile_id}"
        )
        lead_desc = (
            f"{member.name}, {member.canonical_hair_lock}"
            if member.canonical_hair_lock
            else member.name
        )
        cast_slot_stub = Slot(
            slot_id=cast_slot_id,
            panel_id=panel_id,
            panel_type="character",
            shot_scale="medium_shot",
            chunks=(
                lead_desc,
                member.default_wardrobe or "",
                member.accessories or "",
                "",
            ),
            character_profile_ids=[member.id],
        )

        preset_obj = resolve_style_preset(getattr(project, "style_preset", None))
        preset_dna = str((preset_obj or {}).get("visual_dna") or "").strip()
        fallback_director = (
            " ".join(project.director_notes.strip().split())[:240]
            if (project.director_notes or "").strip()
            else ""
        )
        effective_art_style = (
            art_style.strip()
            if (art_style is not None and art_style.strip())
            else (
                (member.art_style or "").strip()
                or preset_dna
                or fallback_director
            )
        ).strip()
        effective_notes = (
            sheet_notes if sheet_notes is not None else member.sheet_notes
        ).strip()

        slot_model_counts: dict[str, int] = {}
        member_slot_model: str | None = None
        for p_item in project.pages:
            for s_item in p_item.slots.values():
                cand_m = str(s_item.model or "").strip()
                if not cand_m or is_video_model_name(cand_m):
                    continue
                if member.id in (s_item.character_profile_ids or []) and member_slot_model is None:
                    member_slot_model = cand_m
                slot_model_counts[cand_m] = slot_model_counts.get(cand_m, 0) + 1
        project_slot_model = member_slot_model or (
            max(slot_model_counts.items(), key=lambda kv: kv[1])[0]
            if slot_model_counts
            else None
        )

        explicit_engine_id = str(engine_id or "").strip() or None
        inherited_engine_id = (
            explicit_engine_id
            or (str(member.sheet_engine_id or "").strip() or None)
            or (str(getattr(project, "cast_sheet_engine_id", None) or "").strip() or None)
        )
        explicit_model_arg = str(model or "").strip() or None
        locked_model = (
            explicit_model_arg
            or (str(member.sheet_model or "").strip() or None)
            or (str(getattr(project, "cast_sheet_model", None) or "").strip() or None)
        )
        if use_qwen_charsheet and explicit_model_arg is None:
            engine, adapter = self._resolve_engine(inherited_engine_id, cast_slot_stub, project)
            probe_for_qwen = self.engine_registry.cached_probe(engine)
            qwen_probe_models = list(probe_for_qwen.models or []) if probe_for_qwen else []
            matched_qwen = next(
                (m for m in qwen_probe_models if str(m).strip().lower() == QWEN_21_CHARSHEET_MODEL.lower()),
                None,
            ) or next(
                (
                    m
                    for m in qwen_probe_models
                    if ("qwen_image_2.1" in str(m).lower() or "qwen-image-2.1" in str(m).lower())
                    and "turbo" not in str(m).lower()
                ),
                None,
            ) or next(
                (
                    m
                    for m in qwen_probe_models
                    if "qwen_image_2.1" in str(m).lower() or "qwen-image-2.1" in str(m).lower()
                ),
                None,
            )
            chosen_model = str(matched_qwen).strip() if matched_qwen else QWEN_21_CHARSHEET_MODEL
        elif inherited_engine_id is None and locked_model is None:
            dedicated = None if project_slot_model else self._find_dedicated_charsheet_engine()
            if dedicated is not None and not ref_paths:
                engine, adapter, chosen_model = dedicated
            else:
                engine, adapter = self._resolve_engine(None, cast_slot_stub, project)
                chosen_model = project_slot_model or engine.default_model
        else:
            engine, adapter = self._resolve_engine(inherited_engine_id, cast_slot_stub, project)
            chosen_model = locked_model or project_slot_model or engine.default_model

        if engine.adapter == "tiiny_ai" and (
            not chosen_model or not self._is_tiiny_image_model_name(chosen_model)
        ):
            chosen_model = None
            if ref_paths:
                chosen_model = TIINY_QWEN_IMAGE_MODEL
            elif hasattr(adapter, "resolve_charsheet_model"):
                try:
                    chosen_model = adapter.resolve_charsheet_model(engine)
                except Exception:
                    chosen_model = None
            if chosen_model is None:
                chosen_model = TIINY_ZIMAGE_MODEL

        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
            )

        probe_res = self.engine_registry.cached_probe(engine)
        probe_inventory = probe_res.inventory if probe_res else None
        probe_models = list(probe_res.models or []) if probe_res else []
        if (
            not chosen_model
            and engine.adapter in ("openai_image", "runpod_serverless", "fal_ai", "gemini_image")
            and probe_models
        ):
            chosen_model = probe_models[0]

        if (
            locked_model is None
            and engine.adapter in {"draw_things_grpc", "comfyui"}
            and probe_models
            and chosen_model
        ):
            cm_spec = resolve_model_capability(chosen_model, adapter=engine.adapter)
            cm_low = chosen_model.lower()
            style_low = effective_art_style.lower()
            is_anime_ckpt = (
                (cm_spec is not None and cm_spec.prompt_syntax == "booru_tags")
                or any(
                    tok in cm_low
                    for tok in ("nova_anime", "wai_", "illustrious", "pony", "hassaku", "animagine")
                )
            )
            non_anime_mandate = any(
                tok in style_low
                for tok in (
                    "photoreal",
                    "hyperreal",
                    "not anime",
                    "35mm",
                    "unreal engine",
                    "gta",
                    "rockstar",
                    "vice city",
                    "key art",
                    "live action",
                    "photograph",
                )
            )
            if is_anime_ckpt and non_anime_mandate:
                recs = recommend_models(
                    genre="photoreal",
                    runtime=engine.adapter,
                    installed_models=probe_models,
                    limit=1,
                )
                if recs and recs[0].model_id != chosen_model:
                    chosen_model = recs[0].model_id
                else:
                    for pref_tok in (
                        "qwen_image_2.1",
                        "flux_3_klein",
                        "ideogram_4.6",
                        "flux_2_klein",
                        "qwen_image",
                        "krea_2",
                        "z_image",
                        "flux",
                    ):
                        hit = next((m for m in probe_models if pref_tok in str(m).lower()), None)
                        if hit:
                            chosen_model = hit
                            break

        capabilities = classify_charsheet_model(
            chosen_model,
            engine.adapter,
            probe_inventory=probe_inventory,
            probe_models=probe_models,
        )
        family = str(capabilities["family"])

        effective_layout: CastSheetLayout = (
            sheet_layout or member.sheet_layout or "auto"
        )
        effective_pose: CastSheetPosePreset = (
            pose_preset or member.sheet_pose or "a_pose"
        )

        is_dedicated_charsheet = family == "zimage_charsheet"
        auto_portrait_warning: str | None = None
        if (
            effective_layout == "auto"
            and is_dedicated_charsheet
            and view_angle == "sheet"
            and not ref_paths
            and prefers_portrait_charsheet(
                member.name,
                member.canonical_hair_lock,
                member.default_wardrobe,
                effective_notes,
                accessories=member.accessories,
            )
        ):
            effective_layout = "portrait"
            if engine.adapter == "tiiny_ai" and model is None:
                chosen_model = TIINY_ZIMAGE_MODEL
                capabilities = classify_charsheet_model(
                    chosen_model,
                    engine.adapter,
                    probe_inventory=probe_inventory,
                    probe_models=probe_models,
                )
                family = str(capabilities["family"])
                is_dedicated_charsheet = family == "zimage_charsheet"
            auto_portrait_warning = (
                "Auto-selected 1-View Hero Portrait (832x1216) for compact non-human character "
                "to prevent 2x3 turnaround grid collapse."
            )

        is_turnaround = effective_layout == "turnaround" or (
            effective_layout == "auto" and is_dedicated_charsheet
        )

        if width is not None and height is not None:
            sheet_width, sheet_height = int(width), int(height)
        elif effective_layout == "turnaround":
            # Z-Image-Turbo-CharacterDesignSheet clones 4-5 figures when stretched to 1344x768;
            # keep it at its native 1024x1024 geometry where it reliably yields 3 clean views.
            sheet_width, sheet_height = (1024, 1024) if is_dedicated_charsheet else (1344, 768)
        elif effective_layout == "portrait":
            sheet_width, sheet_height = 832, 1216
        elif effective_layout == "square":
            sheet_width, sheet_height = 1024, 1024
        elif is_dedicated_charsheet:
            sheet_width, sheet_height = 1024, 1024
        elif engine.adapter == "blueprint":
            sheet_width, sheet_height = 768, 768
        else:
            sheet_width, sheet_height = 832, 1216

        crafted_pos, crafted_neg = craft_charsheet_prompts(
            name=member.name,
            canonical_hair_lock=member.canonical_hair_lock,
            default_wardrobe=member.default_wardrobe,
            accessories=member.accessories,
            palette_locks=member.palette_locks,
            negative_hair_bans=member.negative_hair_bans,
            art_style=effective_art_style,
            sheet_notes=effective_notes,
            family=family,
            sheet_layout="turnaround" if is_turnaround else effective_layout,
            pose_preset=effective_pose,
            view_angle=view_angle,
            has_reference=bool(ref_paths),
            is_wardrobe_override=is_wardrobe_override,
        )
        if custom_negative is not None and custom_negative.strip():
            crafted_neg = custom_negative.strip()

        has_custom_prompt = bool(custom_prompt is not None and custom_prompt.strip())
        pos_prompt = str(custom_prompt).strip() if has_custom_prompt else crafted_pos
        neg_prompt = crafted_neg
        if project.render_mode == "bw_manga":
            pos_prompt, neg_prompt = apply_bw_manga_prompt_directives(pos_prompt, neg_prompt)
        # Send crafted prompts verbatim through adapters so Inspect Prompt matches runtime 100%
        raw_prompt_override = True

        acc_notes_chunk = ", ".join(
            p for p in (member.accessories, effective_notes) if p and p.strip()
        )
        chunks: tuple[str, str, str, str] = (
            lead_desc,
            member.default_wardrobe or "",
            acc_notes_chunk,
            ", ".join(p for p in (effective_art_style, "clean solid pure white studio background") if p),
        )

        pose_controlnet_file = capabilities.get("pose_controlnet_file")
        non_human_member = is_non_human_subject(member.name, member.canonical_hair_lock)
        pose_controlnet_active = bool(
            capabilities.get("supports_pose_controlnet")
            and pose_controlnet_file
            and use_pose_controlnet is not False
            and (use_pose_controlnet is True or not non_human_member)
            and effective_pose != "dynamic"
            and not ref_paths
            and view_angle == "sheet"
        )

        next_seed_idx = max(
            len((state_obj.sheet_paths if state_obj is not None else member.sheet_paths) or []),
            int(member.sheet_generation_count or 0),
        )
        cast_ids = list(project.cast.keys())
        member_idx = cast_ids.index(member.id) if member.id in cast_ids else 0
        eff_seed = int(seed if seed is not None else (888201 + 313 * member_idx + 97 * next_seed_idx))

        warnings = detect_charsheet_warnings(
            capabilities=capabilities,
            adapter=engine.adapter,
            model_name=chosen_model,
            art_style=effective_art_style,
            canonical_hair_lock=member.canonical_hair_lock,
            default_wardrobe=member.default_wardrobe,
            accessories=member.accessories,
            sheet_layout="turnaround" if is_turnaround else effective_layout,
            has_reference=bool(ref_paths),
        )
        if auto_portrait_warning and auto_portrait_warning not in warnings:
            warnings.insert(0, auto_portrait_warning)

        cast_slot = cast_slot_stub.model_copy(
            update={"chunks": chunks, "negative_prompt": neg_prompt}
        )

        return {
            "clean_slug": clean_slug,
            "state_id": clean_state_id,
            "project": project,
            "member": member,
            "pdir": pdir,
            "engine": engine,
            "adapter": adapter,
            "engine_id": engine.id,
            "engine_name": engine.name,
            "model": chosen_model,
            "model_family": family,
            "sufficiency": capabilities["sufficiency"],
            "sufficiency_reason": capabilities["sufficiency_reason"],
            "supports_reference": capabilities["supports_reference"],
            "supports_pose_controlnet": capabilities["supports_pose_controlnet"],
            "pose_controlnet_file": pose_controlnet_file if pose_controlnet_active else None,
            "use_pose_controlnet": pose_controlnet_active,
            "width": sheet_width,
            "height": sheet_height,
            "seed": eff_seed,
            "sheet_layout": effective_layout,
            "pose_preset": effective_pose,
            "art_style": effective_art_style,
            "sheet_notes": effective_notes,
            "chunks": chunks,
            "cast_slot": cast_slot,
            "panel_id": panel_id,
            "cast_slot_id": cast_slot_id,
            "positive_prompt": pos_prompt,
            "negative_prompt": neg_prompt,
            "raw_prompt_override": raw_prompt_override,
            "reference_images": ref_paths,
            "reference_labels": ref_labels,
            "reference_image_path": rel_ref_path,
            "source_fields": {
                "name": member.name,
                "canonical_hair_lock": member.canonical_hair_lock,
                "default_wardrobe": member.default_wardrobe,
                "accessories": member.accessories,
                "art_style": effective_art_style,
                "sheet_layout": effective_layout,
                "sheet_pose": effective_pose,
                "sheet_notes": effective_notes,
                "negative_hair_bans": list(member.negative_hair_bans),
                "lora_name": member.lora_name,
                "lora_strength": member.lora_strength,
                "reference_image_path": rel_ref_path,
            },
            "warnings": warnings,
        }

    def preview_cast_sheet(
        self,
        slug: str,
        profile_id: str,
        *,
        state_id: str | None = None,
        engine_id: str | None = None,
        model: str | None = None,
        use_qwen_charsheet: bool = False,
        seed: int | None = None,
        sheet_layout: CastSheetLayout | None = None,
        pose_preset: CastSheetPosePreset | None = None,
        use_pose_controlnet: bool | None = None,
        art_style: str | None = None,
        sheet_notes: str | None = None,
        custom_prompt: str | None = None,
        custom_negative: str | None = None,
        width: int | None = None,
        height: int | None = None,
        reference_image_path: str | None = None,
        member_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the exact compiled prompt, capabilities, dimensions, seed, and warnings for Cast Bible preview."""
        spec = self.build_cast_sheet_spec(
            slug,
            profile_id,
            state_id=state_id,
            engine_id=engine_id,
            model=model,
            use_qwen_charsheet=use_qwen_charsheet,
            seed=seed,
            sheet_layout=sheet_layout,
            pose_preset=pose_preset,
            use_pose_controlnet=use_pose_controlnet,
            art_style=art_style,
            sheet_notes=sheet_notes,
            custom_prompt=custom_prompt,
            custom_negative=custom_negative,
            width=width,
            height=height,
            reference_image_path=reference_image_path,
            member_override=member_override,
        )
        return {
            "ok": True,
            "profile_id": profile_id,
            "state_id": spec["state_id"],
            "engine_id": spec["engine_id"],
            "engine_name": spec["engine_name"],
            "model": spec["model"],
            "model_family": spec["model_family"],
            "sufficiency": spec["sufficiency"],
            "sufficiency_reason": spec["sufficiency_reason"],
            "supports_reference": spec["supports_reference"],
            "supports_pose_controlnet": spec["supports_pose_controlnet"],
            "pose_controlnet_file": spec["pose_controlnet_file"],
            "use_pose_controlnet": spec["use_pose_controlnet"],
            "width": spec["width"],
            "height": spec["height"],
            "seed": spec["seed"],
            "sheet_layout": spec["sheet_layout"],
            "pose_preset": spec["pose_preset"],
            "art_style": spec["art_style"],
            "positive_prompt": spec["positive_prompt"],
            "negative_prompt": spec["negative_prompt"],
            "raw_prompt_override": spec["raw_prompt_override"],
            "reference_image_path": spec["reference_image_path"],
            "source_fields": spec["source_fields"],
            "warnings": spec["warnings"],
        }

    def render_cast_sheet(
        self,
        slug: str,
        profile_id: str,
        *,
        state_id: str | None = None,
        engine_id: str | None = None,
        model: str | None = None,
        use_qwen_charsheet: bool = False,
        seed: int | None = None,
        sheet_layout: CastSheetLayout | None = None,
        pose_preset: CastSheetPosePreset | None = None,
        use_pose_controlnet: bool | None = None,
        art_style: str | None = None,
        sheet_notes: str | None = None,
        custom_prompt: str | None = None,
        custom_negative: str | None = None,
        width: int | None = None,
        height: int | None = None,
        reference_image_path: str | None = None,
        auto_qa: bool = True,
        auto_heal: bool = True,
        max_heal_attempts: int = 2,
        use_vlm_qa: bool = True,
        job_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate a character sheet with automatic Cast-Sheet QA and bounded self-healing."""
        eff_max_heal = max(0, min(3, int(max_heal_attempts)))
        spec = self.build_cast_sheet_spec(
            slug,
            profile_id,
            state_id=state_id,
            engine_id=engine_id,
            model=model,
            use_qwen_charsheet=use_qwen_charsheet,
            seed=seed,
            sheet_layout=sheet_layout,
            pose_preset=pose_preset,
            use_pose_controlnet=use_pose_controlnet,
            art_style=art_style,
            sheet_notes=sheet_notes,
            custom_prompt=custom_prompt,
            custom_negative=custom_negative,
            width=width,
            height=height,
            reference_image_path=reference_image_path,
        )
        clean_slug: str = spec["clean_slug"]
        clean_state_id: str | None = spec["state_id"]
        member: CastMember = spec["member"]
        pdir: Path = spec["pdir"]
        engine: EngineConfig = spec["engine"]
        adapter = spec["adapter"]
        panel_id: str = spec["panel_id"]

        eff_job_id = job_id or f"cast_{uuid4().hex[:8]}"
        prepare_unified_memory_for_image_render(
            self.config_manager,
            self.engine_registry,
            engine,
            sse_bus=self.sse_bus,
            slug=clean_slug,
        )
        self._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=spec["model"],
            panel_id=panel_id,
            job_id=eff_job_id,
            slug=clean_slug,
            slot_id=spec["cast_slot_id"],
            page_number=1,
        )

        eff_loras = (
            [{"file": member.lora_name, "weight": member.lora_strength, "mode": "all"}]
            if member.lora_name
            else []
        )

        def _render_candidate(cand_spec: dict[str, Any], cand_render_id: str) -> AdapterRenderResult:
            cand_engine: EngineConfig = cand_spec["engine"]
            cand_adapter = cand_spec["adapter"]
            cand_model: str | None = cand_spec["model"]
            cand_w: int = cand_spec["width"]
            cand_h: int = cand_spec["height"]
            cand_layout: CastSheetLayout = cand_spec["sheet_layout"]
            cand_pose: CastSheetPosePreset = cand_spec["pose_preset"]
            cand_pose_cn: str | None = cand_spec["pose_controlnet_file"]
            cand_use_pose_cn: bool = bool(cand_spec["use_pose_controlnet"] and cand_pose_cn)
            cast_dir = pdir / "cast"
            cand_filename = (
                f"{profile_id}_{clean_state_id}_{cand_render_id}.png"
                if clean_state_id is not None
                else f"{profile_id}_sheet_{cand_render_id}.png"
            )
            if (
                "/" in cand_filename
                or "\\" in cand_filename
                or ".." in cand_filename
                or "\x00" in cand_filename
            ):
                raise PermissionError("Cast sheet output path escapes project cast directory")
            cand_out = resolve_safe_repo_path(cast_dir / cand_filename, cast_dir)
            if cand_out is None or cand_out.parent != cast_dir.resolve():
                raise PermissionError("Cast sheet output path escapes project cast directory")
            cand_out.parent.mkdir(parents=True, exist_ok=True)
            cand_pose_guide: Path | None = None
            if cand_use_pose_cn and cand_pose_cn:
                pose_path = resolve_safe_repo_path(
                    cast_dir / f"{profile_id}_pose_{cand_render_id}.png",
                    cast_dir,
                )
                if pose_path is None or pose_path.parent != cast_dir.resolve():
                    raise PermissionError("Cast sheet pose path escapes project cast directory")
                cand_pose_guide = render_openpose_sheet_guide(
                    pose_path,
                    width=cand_w,
                    height=cand_h,
                    layout="turnaround" if cand_layout == "turnaround" else "portrait",
                    pose_preset=cand_pose,
                )

            eng_lock = self._get_engine_lock(cand_engine)
            lock_ctx = (
                acquire_drawthings_render_lock(
                    cand_engine,
                    panel_id,
                    cancel_event=cancel_event,
                    model=cand_model,
                )
                if cand_engine.adapter == "draw_things_grpc"
                else eng_lock
            )
            with lock_ctx:
                self._reverify_protected_node_in_lock(
                    engine=cand_engine,
                    model_name=cand_model,
                    panel_id=panel_id,
                    job_id=eff_job_id,
                    slug=clean_slug,
                )
                with self.engine_registry.approval_gate.render_cancel_scope(
                    cand_engine.id, cancel_event
                ) as eff_cancel:
                    adapter_req = AdapterRenderRequest(
                        job_id=eff_job_id,
                        project_slug=clean_slug,
                        page_number=1,
                        slot_id=cand_spec["cast_slot_id"],
                        panel_id=panel_id,
                        render_id=cand_render_id,
                        out_path=cand_out,
                        width=cand_w,
                        height=cand_h,
                        chunks=cand_spec["chunks"],
                        prompt=cand_spec["positive_prompt"],
                        negative_prompt=cand_spec["negative_prompt"],
                        panel_type="character",
                        shot_scale="medium_shot",
                        seed=cand_spec["seed"],
                        model=cand_model,
                        loras=eff_loras,
                        reference_images=cand_spec["reference_images"],
                        reference_labels=cand_spec["reference_labels"],
                        art_style=cand_spec["art_style"] or None,
                        sheet_layout=cand_layout,
                        raw_prompt_override=cand_spec["raw_prompt_override"],
                        pose_image_path=cand_pose_guide,
                        pose_controlnet_file=cand_pose_cn if cand_use_pose_cn else None,
                        pose_preset=cand_pose,
                        cancel_event=eff_cancel,
                    )
                    try:
                        res = cand_adapter.render_panel(cand_engine, adapter_req)
                        self.engine_registry.clear_wedged(cand_engine.id)
                        return res
                    except Exception as exc:
                        wedged = is_drawthings_wedge_error(exc)
                        is_cancelled = eff_cancel.is_set() or (
                            "cancelled" in str(exc).lower() or "revoked" in str(exc).lower()
                        )
                        if wedged and not is_cancelled:
                            self.engine_registry.mark_wedged(
                                cand_engine.id, str(exc), panel_id=panel_id
                            )
                            self.sse_bus.publish_all(
                                "engine.status",
                                {
                                    "engine_id": cand_engine.id,
                                    "status": "wedged",
                                    "summary": str(exc)[:200],
                                },
                            )
                        if is_cancelled:
                            raise RenderCancelledError(str(exc)) from exc
                        raise

        def _should_auto_heal(qa_dict: dict[str, Any]) -> tuple[bool, bool]:
            """Return `(should_heal, prefer_portrait_fallback)`."""
            defects = list(qa_dict.get("defects") or [])
            if "blank_or_flat_canvas" in defects:
                return False, False
            vlm_mode = str(qa_dict.get("vlm_mode") or "deterministic_local")
            real_vlm = vlm_mode in {
                "tiiny_vlm",
                "lmstudio_vlm",
                "mlx_vlm",
                "ollama_vlm",
                "openai_compat_vlm",
                "openrouter_vlm",
            }
            layout_broken = (
                (not bool(qa_dict.get("layout_ok", True)))
                or ((qa_dict.get("row_count") or 0) >= 2)
                or ((qa_dict.get("cv_row_count") or 0) >= 2)
                or ((qa_dict.get("cv_figure_count") or 0) >= 4)
                or ((qa_dict.get("figure_count") or 0) >= 4)
            )
            bg_broken = not bool(qa_dict.get("studio_bg_cv_ok", True))
            trait_broken = (
                (not bool(qa_dict.get("hair_lock_ok", True)))
                or (not bool(qa_dict.get("palette_lock_ok", True)))
                or (not bool(qa_dict.get("artifact_blotch_free_ok", True)))
                or (not bool(qa_dict.get("trait_adherence_ok", True)))
            )
            vlm_failed = real_vlm and (not bool(qa_dict.get("passed", True)))
            any_failed = (
                (not bool(qa_dict.get("passed", True)))
                or (not bool(qa_dict.get("full_body_ok", True)))
                or (not bool(qa_dict.get("view_consistency_ok", True)))
            )
            if not (layout_broken or bg_broken or trait_broken or vlm_failed or any_failed):
                return False, False
            prefer_portrait = bool(
                layout_broken
                and (
                    spec["model_family"] == "zimage_charsheet"
                    or spec["sheet_layout"] in ("auto", "turnaround")
                )
            ) or bool(
                vlm_failed
                and spec["model_family"] == "zimage_charsheet"
                and (
                    not bool(qa_dict.get("view_consistency_ok", True))
                    or not bool(qa_dict.get("trait_adherence_ok", True))
                )
            )
            return True, prefer_portrait

        def _qa_rank(qa_dict: dict[str, Any]) -> tuple[int, int, int, int, int]:
            return (
                int(bool(qa_dict.get("passed", False))),
                int(bool(qa_dict.get("trait_adherence_ok", False)))
                + int(bool(qa_dict.get("hair_lock_ok", False)))
                + int(bool(qa_dict.get("palette_lock_ok", False)))
                + int(bool(qa_dict.get("artifact_blotch_free_ok", False))),
                int(bool(qa_dict.get("layout_ok", False))),
                int(bool(qa_dict.get("studio_background_ok", False))),
                int(qa_dict.get("score") or 0),
            )

        qa_report_model: CastSheetQaReport | None = None
        auto_healed = False
        heal_action: str | None = None
        active_spec = spec
        proj_obj: ProjectState = spec["project"]

        try:
            with self._track_active_render(
                engine_id=engine.id,
                job_id=eff_job_id,
                slug=clean_slug,
                page_number=1,
                slot=spec["cast_slot"],
                model=spec["model"],
                kind="cast_sheet",
                profile_id=profile_id,
                profile_name=member.name,
            ):
                init_render_id = f"ren_{uuid4().hex[:10]}"
                result = _render_candidate(spec, init_render_id)
                if cancel_event is not None and cancel_event.is_set():
                    raise RenderCancelledError("Render cancelled before persistence")

                if auto_qa and engine.adapter != "blueprint":
                    from panelpress.qa_service import audit_cast_sheet_image

                    try:
                        init_qa = audit_cast_sheet_image(
                            sheet_path=result.image_path,
                            member=member,
                            config_manager=self.config_manager,
                            engine_registry=self.engine_registry,
                            use_vlm=use_vlm_qa,
                            expected_layout=spec["sheet_layout"],
                            render_mode=proj_obj.render_mode,
                            project=proj_obj,
                        )
                    except Exception:
                        init_qa = None

                    best_qa = init_qa
                    if best_qa is not None and auto_heal and eff_max_heal > 0:
                        for attempt_idx in range(1, eff_max_heal + 1):
                            need_heal, prefer_portrait = _should_auto_heal(best_qa)
                            if not need_heal or (cancel_event is not None and cancel_event.is_set()):
                                break
                            heal_seed = int(spec["seed"]) + 137 * attempt_idx
                            heal_layout: CastSheetLayout = (
                                "portrait" if prefer_portrait else spec["sheet_layout"]
                            )
                            heal_model = model
                            if (
                                prefer_portrait
                                and engine.adapter == "tiiny_ai"
                                and spec["model_family"] == "zimage_charsheet"
                            ):
                                heal_model = TIINY_ZIMAGE_MODEL
                            heal_spec = self.build_cast_sheet_spec(
                                slug,
                                profile_id,
                                state_id=clean_state_id,
                                engine_id=engine.id,
                                model=heal_model,
                                use_qwen_charsheet=use_qwen_charsheet,
                                seed=heal_seed,
                                sheet_layout=heal_layout,
                                pose_preset=pose_preset,
                                use_pose_controlnet=use_pose_controlnet,
                                art_style=art_style,
                                sheet_notes=sheet_notes,
                                custom_prompt=None if prefer_portrait else custom_prompt,
                                custom_negative=custom_negative,
                                width=None if prefer_portrait else width,
                                height=None if prefer_portrait else height,
                                reference_image_path=reference_image_path,
                            )
                            heal_render_id = f"ren_{uuid4().hex[:10]}"
                            reason_tag = (
                                ", ".join(str(d) for d in (best_qa.get("defects") or [])[:2])
                                or f"score={best_qa.get('score')}/100"
                            )
                            try:
                                heal_result = _render_candidate(heal_spec, heal_render_id)
                                heal_qa = audit_cast_sheet_image(
                                    sheet_path=heal_result.image_path,
                                    member=member,
                                    config_manager=self.config_manager,
                                    engine_registry=self.engine_registry,
                                    use_vlm=use_vlm_qa,
                                    expected_layout=heal_spec["sheet_layout"],
                                    render_mode=proj_obj.render_mode,
                                    project=proj_obj,
                                )
                                if _qa_rank(heal_qa) >= _qa_rank(best_qa):
                                    old_path = result.image_path
                                    result = heal_result
                                    active_spec = heal_spec
                                    best_qa = heal_qa
                                    auto_healed = True
                                    action_verb = (
                                        "fallback_portrait" if prefer_portrait else "reroll_seed"
                                    )
                                    heal_action = (
                                        f"{action_verb} ({heal_spec['model'] or engine.id} "
                                        f"{heal_spec['width']}x{heal_spec['height']}; "
                                        f"attempt {attempt_idx}/{eff_max_heal}; replaced failed sheet: {reason_tag})"
                                    )
                                    try:
                                        if old_path.resolve() != result.image_path.resolve():
                                            old_path.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                                    if bool(best_qa.get("passed")):
                                        break
                                else:
                                    if not auto_healed:
                                        heal_action = (
                                            f"attempted_{'portrait' if prefer_portrait else 'reroll'}_kept_initial"
                                        )
                                    try:
                                        if heal_result.image_path.resolve() != result.image_path.resolve():
                                            heal_result.image_path.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                            except RenderCancelledError:
                                raise
                            except Exception as heal_exc:
                                if not auto_healed:
                                    heal_action = f"auto_heal_skipped ({str(heal_exc)[:120]})"
                                break

                    if best_qa is not None:
                        rel_for_qa = str(result.image_path.resolve().relative_to(pdir.resolve()))
                        qa_report_model = CastSheetQaReport.model_validate(
                            {
                                **best_qa,
                                "sheet_path": rel_for_qa,
                                "auto_healed": auto_healed,
                                "heal_action": heal_action,
                            }
                        )

            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("Render cancelled before persistence")
            rel_path = result.image_path.resolve().relative_to(pdir.resolve()).as_posix()
            with self.project_store.get_lock(clean_slug):
                if cancel_event is not None and cancel_event.is_set():
                    raise RenderCancelledError("Render cancelled before persistence")
                fresh = self.project_store.get_project(clean_slug)
                fresh_member = fresh.cast.get(profile_id)
                if fresh_member is None:
                    raise KeyError(f"Cast profile {profile_id!r} not found")
                if clean_state_id is not None:
                    fresh_state = (fresh_member.wardrobe_states or {}).get(clean_state_id)
                    if fresh_state is None:
                        raise KeyError(
                            f"Wardrobe state {clean_state_id!r} not found for cast profile {profile_id!r}"
                        )
                    prior_count = max(
                        len(fresh_member.sheet_paths or []),
                        len(fresh_state.sheet_paths or []),
                        int(fresh_member.sheet_generation_count or 0),
                    )
                    fresh_state.sheet_paths = [
                        rel_path,
                        *[sp for sp in (fresh_state.sheet_paths or []) if sp != rel_path],
                    ]
                    if qa_report_model is not None:
                        fresh_state.latest_sheet_qa = qa_report_model
                    elif (
                        fresh_state.latest_sheet_qa is not None
                        and (fresh_state.latest_sheet_qa.sheet_path or "").lstrip("/") != rel_path.lstrip("/")
                    ):
                        fresh_state.latest_sheet_qa = None
                    if not fresh_member.sheet_engine_id:
                        fresh_member.sheet_engine_id = engine.id
                    if not fresh_member.sheet_model and active_spec["model"]:
                        fresh_member.sheet_model = active_spec["model"]
                else:
                    prior_count = max(
                        len(fresh_member.sheet_paths or []),
                        int(fresh_member.sheet_generation_count or 0),
                    )
                    fresh_member.sheet_paths = [
                        rel_path,
                        *[sp for sp in (fresh_member.sheet_paths or []) if sp != rel_path],
                    ]
                    fresh_member.sheet_engine_id = engine.id
                    fresh_member.sheet_model = active_spec["model"]
                    if qa_report_model is not None:
                        fresh_member.latest_sheet_qa = qa_report_model
                    elif (
                        fresh_member.latest_sheet_qa is not None
                        and (fresh_member.latest_sheet_qa.sheet_path or "").lstrip("/") != rel_path.lstrip("/")
                    ):
                        fresh_member.latest_sheet_qa = None
                fresh_member.sheet_generation_count = prior_count + 1
                saved = self.project_store.save_project(fresh)
                saved_member = saved.cast[profile_id]
        finally:
            if engine.guard_policy and engine.guard_policy.require_human_approval:
                self.engine_registry.approval_gate.consume_panel_approval(engine.id, panel_id)

        chosen_model = active_spec["model"]
        sheet_width = active_spec["width"]
        sheet_height = active_spec["height"]
        eff_seed = active_spec["seed"]
        effective_layout = active_spec["sheet_layout"]
        effective_pose = active_spec["pose_preset"]
        effective_art_style = active_spec["art_style"]
        pos_prompt = active_spec["positive_prompt"]
        neg_prompt = active_spec["negative_prompt"]
        pose_cn_file = active_spec["pose_controlnet_file"]
        use_pose_cn = bool(active_spec["use_pose_controlnet"] and pose_cn_file)

        log_studio_event(
            "cast_sheet.generated",
            projects_dir=self.project_store.projects_dir,
            enabled=bool(saved.telemetry_enabled),
            slug=clean_slug,
            profile_id=profile_id,
            state_id=clean_state_id,
            engine_id=engine.id,
            model=chosen_model,
            width=sheet_width,
            height=sheet_height,
            sheet_path=rel_path,
            qa_passed=qa_report_model.passed if qa_report_model else None,
            qa_score=qa_report_model.score if qa_report_model else None,
            auto_healed=auto_healed,
        )
        self.sse_bus.publish(
            clean_slug,
            "cast_sheet.generated",
            {
                "project_slug": clean_slug,
                "profile_id": profile_id,
                "state_id": clean_state_id,
                "profile_name": saved_member.name,
                "engine_id": engine.id,
                "model": chosen_model,
                "sheet_path": rel_path,
                "qa_passed": qa_report_model.passed if qa_report_model else None,
                "qa_score": qa_report_model.score if qa_report_model else None,
                "auto_healed": auto_healed,
            },
        )

        return {
            "ok": True,
            "profile_id": profile_id,
            "state_id": clean_state_id,
            "engine_id": engine.id,
            "model": chosen_model,
            "model_family": active_spec["model_family"],
            "sufficiency": active_spec["sufficiency"],
            "sufficiency_reason": active_spec["sufficiency_reason"],
            "pose_preset": effective_pose,
            "pose_controlnet_used": pose_cn_file if use_pose_cn else None,
            "warnings": active_spec["warnings"],
            "width": sheet_width,
            "height": sheet_height,
            "seed": eff_seed,
            "sheet_layout": effective_layout,
            "art_style": effective_art_style,
            "positive_prompt": pos_prompt,
            "negative_prompt": neg_prompt,
            "sheet_path": rel_path,
            "qa_report": qa_report_model.model_dump(mode="json") if qa_report_model else None,
            "auto_healed": auto_healed,
            "heal_action": heal_action,
            "cast_member": saved_member.model_dump(mode="json"),
            "project": saved.model_dump(mode="json"),
        }

    def _find_reference_capable_engine(
        self,
        project: ProjectState,
    ) -> tuple[EngineConfig, Any, str | None] | None:
        """Scan enabled engines dynamically for the best reference-capable image model (no hardcoded host IDs)."""
        candidates: list[tuple[int, EngineConfig, Any, str | None]] = []
        for eng in self.config_manager.load().engines:
            if not eng.enabled or eng.role not in {"image", "both"}:
                continue
            adp = self.engine_registry.get_image_adapter(eng.adapter)
            if adp is None:
                continue
            probe = self.engine_registry.cached_probe(eng)
            if eng.adapter != "blueprint" and not probe.online:
                try:
                    probe = self.engine_registry.probe(eng)
                except Exception:
                    pass
            if not probe.online:
                continue
            inv = probe.inventory if probe else None
            models = list(probe.models or [])
            if eng.default_model and eng.default_model not in models:
                models.append(eng.default_model)
            for m_name in models or [None]:
                caps = classify_charsheet_model(m_name, eng.adapter, probe_inventory=inv, probe_models=models)
                if not caps.get("supports_reference"):
                    continue
                fam = str(caps.get("family"))
                if fam == "qwen_image" and eng.adapter == "draw_things_grpc":
                    score = 100
                elif fam == "flux_kontext":
                    score = 95
                elif fam == "qwen_image":
                    score = 90
                elif fam == "cloud_image":
                    score = 80
                else:
                    score = 60
                if eng.id == project.default_image_engine_id:
                    score += 5
                candidates.append((score, eng, adp, m_name))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_eng, best_adp, best_model = candidates[0]
        return best_eng, best_adp, best_model

    def render_stitched_turnaround(
        self,
        slug: str,
        profile_id: str,
        *,
        hero_image_path: str | None = None,
        engine_id: str | None = None,
        model: str | None = None,
        art_style: str | None = None,
        sheet_notes: str | None = None,
        pose_preset: CastSheetPosePreset | None = None,
        seed: int | None = None,
        allow_insufficient_override: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """
        Build a consistent 3-view (Front | Side | Back) turnaround sheet from a locked Hero Front image
        by generating 90-degree Side and 180-degree Back views via reference conditioning and stitching them.
        """
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        member = project.cast.get(profile_id)
        if member is None:
            raise KeyError(f"Cast profile {profile_id!r} not found")

        pdir = self.project_store.project_dir(clean_slug)
        raw_hero = (hero_image_path or "").strip() or (
            member.sheet_paths[0] if member.sheet_paths else ""
        )
        if not raw_hero:
            raise ValueError(
                "Generate or pin at least one Hero Front character sheet before building a 3-view turnaround."
            )
        resolved_hero = resolve_safe_repo_path(raw_hero, pdir)
        if resolved_hero is None:
            raise PermissionError("hero_image_path escapes project root")
        if not resolved_hero.is_file():
            raise FileNotFoundError(f"Hero image not found: {raw_hero}")
        hero_rel = str(resolved_hero.resolve().relative_to(pdir.resolve()))

        chosen_engine_id = engine_id
        chosen_model = model
        if chosen_engine_id is None and chosen_model is None:
            ref_pick = self._find_reference_capable_engine(project)
            if ref_pick is not None:
                picked_eng, _, picked_model = ref_pick
                chosen_engine_id = picked_eng.id
                chosen_model = picked_model
            elif not allow_insufficient_override:
                raise ValueError(
                    "No online reference-capable image model detected (such as Qwen Image 2.1, FLUX Kontext/Klein, "
                    "or a Cloud Image endpoint). Connect one or enable 'Allow override' to attempt anyway."
                )

        side_spec = self.build_cast_sheet_spec(
            clean_slug,
            profile_id,
            engine_id=chosen_engine_id,
            model=chosen_model,
            seed=seed,
            sheet_layout="portrait",
            pose_preset=pose_preset,
            art_style=art_style,
            sheet_notes=sheet_notes,
            reference_image_path=hero_rel,
            view_angle="side",
        )
        if not side_spec["supports_reference"] and not allow_insufficient_override:
            raise ValueError(
                f"Selected model ({side_spec['model'] or side_spec['engine_name']}) does not support reference "
                "conditioning for consistent Side/Back turnaround views. Switch to Qwen Image 2.1, FLUX Kontext/Klein, "
                "or a Cloud Image endpoint (or enable override)."
            )

        back_seed = int(side_spec["seed"]) + 11
        back_spec = self.build_cast_sheet_spec(
            clean_slug,
            profile_id,
            engine_id=side_spec["engine_id"],
            model=side_spec["model"],
            seed=back_seed,
            sheet_layout="portrait",
            pose_preset=pose_preset,
            art_style=art_style,
            sheet_notes=sheet_notes,
            reference_image_path=hero_rel,
            view_angle="back",
        )

        engine: EngineConfig = side_spec["engine"]
        adapter = side_spec["adapter"]
        eff_model: str | None = side_spec["model"]
        panel_id = side_spec["panel_id"]
        job_id = f"turn_{uuid4().hex[:8]}"
        prepare_unified_memory_for_image_render(
            self.config_manager,
            self.engine_registry,
            engine,
            sse_bus=self.sse_bus,
            slug=clean_slug,
        )
        self._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=eff_model,
            panel_id=panel_id,
            job_id=job_id,
            slug=clean_slug,
            slot_id=side_spec["cast_slot_id"],
            page_number=1,
        )

        eff_loras = (
            [{"file": member.lora_name, "weight": member.lora_strength, "mode": "all"}]
            if member.lora_name
            else []
        )
        eng_lock = self._get_engine_lock(engine)
        lock_ctx = (
            acquire_drawthings_render_lock(
                engine,
                panel_id,
                cancel_event=cancel_event,
                model=eff_model,
            )
            if engine.adapter == "draw_things_grpc"
            else eng_lock
        )

        side_rid = f"ren_{uuid4().hex[:10]}"
        back_rid = f"ren_{uuid4().hex[:10]}"
        stitched_rid = f"ren_{uuid4().hex[:10]}"
        side_path = pdir / "cast" / f"{profile_id}_side_{side_rid}.png"
        back_path = pdir / "cast" / f"{profile_id}_back_{back_rid}.png"
        stitched_path = pdir / "cast" / f"{profile_id}_turnaround_{stitched_rid}.png"
        side_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with lock_ctx:
                self._reverify_protected_node_in_lock(
                    engine=engine,
                    model_name=eff_model,
                    panel_id=panel_id,
                    job_id=job_id,
                    slug=clean_slug,
                )
                with self.engine_registry.approval_gate.render_cancel_scope(
                    engine.id, cancel_event
                ) as eff_cancel:
                    with self._track_active_render(
                        engine_id=engine.id,
                        job_id=job_id,
                        slug=clean_slug,
                        page_number=1,
                        slot=side_spec["cast_slot"],
                        model=eff_model,
                        kind="cast_sheet",
                        profile_id=profile_id,
                        profile_name=f"{member.name} (3-View Turnaround)",
                    ):
                        side_req = AdapterRenderRequest(
                            job_id=job_id,
                            project_slug=clean_slug,
                            page_number=1,
                            slot_id=side_spec["cast_slot_id"],
                            panel_id=panel_id,
                            render_id=side_rid,
                            out_path=side_path,
                            width=side_spec["width"],
                            height=side_spec["height"],
                            chunks=side_spec["chunks"],
                            prompt=side_spec["positive_prompt"],
                            negative_prompt=side_spec["negative_prompt"],
                            panel_type="character",
                            shot_scale="medium_shot",
                            seed=side_spec["seed"],
                            model=eff_model,
                            loras=eff_loras,
                            reference_images=side_spec["reference_images"],
                            reference_labels=side_spec["reference_labels"],
                            art_style=side_spec["art_style"] or None,
                            sheet_layout="portrait",
                            raw_prompt_override=True,
                            cancel_event=eff_cancel,
                        )
                        side_res = adapter.render_panel(engine, side_req)

                        back_req = AdapterRenderRequest(
                            job_id=job_id,
                            project_slug=clean_slug,
                            page_number=1,
                            slot_id=back_spec["cast_slot_id"],
                            panel_id=panel_id,
                            render_id=back_rid,
                            out_path=back_path,
                            width=back_spec["width"],
                            height=back_spec["height"],
                            chunks=back_spec["chunks"],
                            prompt=back_spec["positive_prompt"],
                            negative_prompt=back_spec["negative_prompt"],
                            panel_type="character",
                            shot_scale="medium_shot",
                            seed=back_spec["seed"],
                            model=eff_model,
                            loras=eff_loras,
                            reference_images=back_spec["reference_images"],
                            reference_labels=back_spec["reference_labels"],
                            art_style=back_spec["art_style"] or None,
                            sheet_layout="portrait",
                            raw_prompt_override=True,
                            cancel_event=eff_cancel,
                        )
                        back_res = adapter.render_panel(engine, back_req)
                    self.engine_registry.clear_wedged(engine.id)
        finally:
            if engine.guard_policy and engine.guard_policy.require_human_approval:
                self.engine_registry.approval_gate.consume_panel_approval(engine.id, panel_id)

        stitch_turnaround_sheet(
            resolved_hero,
            side_res.image_path,
            back_res.image_path,
            stitched_path,
            character_name=member.name,
            canvas_size=(1920, 1024),
        )

        stitched_rel = str(stitched_path.resolve().relative_to(pdir.resolve()))
        side_rel = str(side_res.image_path.resolve().relative_to(pdir.resolve()))
        back_rel = str(back_res.image_path.resolve().relative_to(pdir.resolve()))

        with self.project_store.get_lock(clean_slug):
            fresh = self.project_store.get_project(clean_slug)
            fresh_member = fresh.cast.get(profile_id)
            if fresh_member is None:
                raise KeyError(f"Cast profile {profile_id!r} not found")
            prior_count = max(
                len(fresh_member.sheet_paths or []),
                int(fresh_member.sheet_generation_count or 0),
            )
            fresh_member.sheet_paths = [
                stitched_rel,
                *[sp for sp in (fresh_member.sheet_paths or []) if sp != stitched_rel],
            ]
            fresh_member.variant_sheets = {
                **(fresh_member.variant_sheets or {}),
                "turnaround_views": [hero_rel, side_rel, back_rel],
            }
            fresh_member.sheet_generation_count = prior_count + 1
            if (
                fresh_member.latest_sheet_qa is not None
                and (fresh_member.latest_sheet_qa.sheet_path or "").lstrip("/") != stitched_rel.lstrip("/")
            ):
                fresh_member.latest_sheet_qa = None
            saved = self.project_store.save_project(fresh)
            saved_member = saved.cast[profile_id]

        log_studio_event(
            "cast_sheet.generated",
            projects_dir=self.project_store.projects_dir,
            enabled=bool(saved.telemetry_enabled),
            slug=clean_slug,
            profile_id=profile_id,
            engine_id=engine.id,
            model=eff_model,
            width=1920,
            height=1024,
            sheet_path=stitched_rel,
        )
        self.sse_bus.publish(
            clean_slug,
            "cast_sheet.generated",
            {
                "project_slug": clean_slug,
                "profile_id": profile_id,
                "profile_name": saved_member.name,
                "engine_id": engine.id,
                "model": eff_model,
                "sheet_path": stitched_rel,
            },
        )

        return {
            "ok": True,
            "profile_id": profile_id,
            "engine_id": engine.id,
            "model": eff_model,
            "sheet_path": stitched_rel,
            "views": [hero_rel, side_rel, back_rel],
            "width": 1920,
            "height": 1024,
            "warnings": side_spec["warnings"],
            "cast_member": saved_member.model_dump(mode="json"),
            "project": saved.model_dump(mode="json"),
        }

    def prepare_location_sheet_spec(
        self,
        slug: str,
        location_id: str,
        *,
        engine_id: str | None = None,
        model: str | None = None,
        seed: int | None = None,
        width: int = 1024,
        height: int = 640,
    ) -> dict[str, Any]:
        """Resolve engine, model, geometry, and prompts for a Location Bible establishing plate."""
        clean_slug = validate_slug(slug)
        clean_lid = str(location_id or "").strip()
        if not clean_lid:
            raise ValueError("location_id is required")

        project = self.project_store.get_project(clean_slug)
        loc = project.locations.get(clean_lid)
        if loc is None:
            raise ValueError(f"Location profile {clean_lid!r} not found")
        pdir = self.project_store.project_dir(clean_slug)

        panel_id = f"loc_{clean_lid}"
        temp_slot = Slot(
            slot_id="s1",
            panel_id=panel_id,
            panel_type="environment",
            location_id=clean_lid,
        )
        engine, adapter = self._resolve_engine(engine_id, temp_slot, project)

        chosen_model = model
        if not chosen_model and engine.adapter in {"draw_things_grpc", "comfyui"}:
            probe = self.engine_registry.cached_probe(engine)
            if probe is None and engine.enabled:
                try:
                    probe = self.engine_registry.probe(engine)
                except Exception:
                    probe = None
            still_files = [
                str(f).strip()
                for f in ((probe.models if probe else None) or [])
                if f and not is_video_model_name(str(f))
            ]
            for pref in ("qwen_image_2.1_turbo", "z_image_turbo", "flux_3_klein", "qwen_image_2.1"):
                cand = next((f for f in still_files if pref in f.lower()), None)
                if cand:
                    chosen_model = cand
                    break
            if not chosen_model and still_files:
                recs = recommend_models(
                    genre="environment",
                    runtime=engine.adapter,
                    installed_models=still_files,
                    limit=1,
                )
                if recs:
                    chosen_model = recs[0].model_id
        if not chosen_model:
            extra_img_model = (
                str((engine.extra or {}).get("default_image_model") or "").strip() or None
                if engine.role == "both"
                else None
            )
            chosen_model = extra_img_model or engine.default_model
        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still location plate rendering"
            )

        w_aligned = max(64, (int(width) // 64) * 64)
        h_aligned = max(64, (int(height) // 64) * 64)
        style_part = (loc.art_style or "").strip()
        if not style_part:
            for member in project.cast.values():
                if (member.art_style or "").strip():
                    style_part = member.art_style.strip()
                    break
        if not style_part:
            style_part = (
                "black and white high-contrast manga ink linework, monochrome"
                if project.render_mode == "bw_manga"
                else "cinematic graphic novel architectural illustration"
            )

        desc_parts = [
            style_part,
            f"architectural environment concept plate of {loc.name}",
            loc.visual_description.strip() or f"detailed comic backdrop for {loc.name}",
            loc.lighting_mood.strip(),
            "wide establishing shot, empty scene, no people, no humans, no characters, crisp architectural continuity, clean composition",
        ]
        positive_prompt = ", ".join(p for p in desc_parts if p)
        negative_prompt = (
            "people, humans, person, character, crowd, silhouette, "
            "text, watermark, speech bubble, comic border, split panel"
        )
        eff_seed = (
            int(seed)
            if seed is not None
            else int.from_bytes(os.urandom(4), "big") % 2_000_000_000
        )
        return {
            "clean_slug": clean_slug,
            "clean_lid": clean_lid,
            "project": project,
            "loc": loc,
            "pdir": pdir,
            "panel_id": panel_id,
            "temp_slot": temp_slot,
            "engine": engine,
            "adapter": adapter,
            "engine_id": engine.id,
            "model": chosen_model,
            "width": w_aligned,
            "height": h_aligned,
            "style_part": style_part,
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "seed": eff_seed,
        }

    def render_location_sheet(
        self,
        slug: str,
        location_id: str,
        *,
        engine_id: str | None = None,
        model: str | None = None,
        seed: int | None = None,
        width: int = 1024,
        height: int = 640,
        job_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Render a zero-character establishing plate for a Location Bible entry."""
        spec = self.prepare_location_sheet_spec(
            slug,
            location_id,
            engine_id=engine_id,
            model=model,
            seed=seed,
            width=width,
            height=height,
        )
        clean_slug: str = spec["clean_slug"]
        clean_lid: str = spec["clean_lid"]
        loc = spec["loc"]
        pdir: Path = spec["pdir"]
        panel_id: str = spec["panel_id"]
        temp_slot: Slot = spec["temp_slot"]
        engine: EngineConfig = spec["engine"]
        adapter = spec["adapter"]
        chosen_model: str | None = spec["model"]
        w_aligned: int = spec["width"]
        h_aligned: int = spec["height"]
        style_part: str = spec["style_part"]
        positive_prompt: str = spec["positive_prompt"]
        negative_prompt: str = spec["negative_prompt"]
        eff_seed: int = spec["seed"]

        eff_job_id = job_id or f"loc_{uuid4().hex[:8]}"
        prepare_unified_memory_for_image_render(
            self.config_manager,
            self.engine_registry,
            engine,
            sse_bus=self.sse_bus,
            slug=clean_slug,
        )
        self._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=chosen_model,
            panel_id=panel_id,
            job_id=eff_job_id,
            slug=clean_slug,
            slot_id="s1",
            page_number=1,
        )

        render_id = f"loc_{int(time.time())}_{uuid4().hex[:6]}"
        out_path = pdir / "locations" / f"{clean_lid}_plate_{render_id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        eng_lock = self._get_engine_lock(engine)
        lock_ctx = (
            acquire_drawthings_render_lock(
                engine,
                panel_id,
                cancel_event=cancel_event,
                model=chosen_model,
            )
            if engine.adapter == "draw_things_grpc"
            else eng_lock
        )
        try:
            with lock_ctx:
                self._reverify_protected_node_in_lock(
                    engine=engine,
                    model_name=chosen_model,
                    panel_id=panel_id,
                    job_id=eff_job_id,
                    slug=clean_slug,
                )
                with self.engine_registry.approval_gate.render_cancel_scope(
                    engine.id, cancel_event
                ) as eff_cancel:
                    adapter_req = AdapterRenderRequest(
                        job_id=eff_job_id,
                        project_slug=clean_slug,
                        page_number=1,
                        slot_id="s1",
                        panel_id=panel_id,
                        render_id=render_id,
                        out_path=out_path,
                        width=w_aligned,
                        height=h_aligned,
                        chunks=[
                            f"{loc.name} architectural establishing shot, no people",
                            loc.lighting_mood.strip() or "consistent ambient lighting",
                            "empty scene, no characters, clean spatial landmarks",
                            loc.visual_description.strip() or style_part,
                        ],
                        prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        panel_type="environment",
                        shot_scale="wide_shot",
                        seed=eff_seed,
                        model=chosen_model,
                        loras=[],
                        reference_images=[],
                        reference_labels=[],
                        art_style=style_part,
                        raw_prompt_override=True,
                        cancel_event=eff_cancel,
                    )
                    try:
                        with self._track_active_render(
                            engine_id=engine.id,
                            job_id=eff_job_id,
                            slug=clean_slug,
                            page_number=1,
                            slot=temp_slot,
                            model=chosen_model,
                            kind="location_sheet",
                            profile_id=clean_lid,
                            profile_name=loc.name,
                        ):
                            res = adapter.render_panel(engine, adapter_req)
                        self.engine_registry.clear_wedged(engine.id)
                    except Exception as exc:
                        wedged = is_drawthings_wedge_error(exc)
                        is_cancelled = eff_cancel.is_set() or (
                            "cancelled" in str(exc).lower() or "revoked" in str(exc).lower()
                        )
                        if wedged and not is_cancelled:
                            self.engine_registry.mark_wedged(
                                engine.id, str(exc), panel_id=panel_id
                            )
                            self.sse_bus.publish_all(
                                "engine.status",
                                {
                                    "engine_id": engine.id,
                                    "status": "wedged",
                                    "summary": str(exc)[:200],
                                },
                            )
                        if is_cancelled:
                            raise RenderCancelledError(str(exc)) from exc
                        raise
        finally:
            if engine.guard_policy and engine.guard_policy.require_human_approval:
                self.engine_registry.approval_gate.consume_panel_approval(engine.id, panel_id)

        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelledError("Render cancelled before persistence")
        rel_path = str(res.image_path.resolve().relative_to(pdir.resolve()))
        with self.project_store.get_lock(clean_slug):
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("Render cancelled before persistence")
            fresh = self.project_store.get_project(clean_slug)
            fresh_loc = fresh.locations.get(clean_lid)
            if fresh_loc is None:
                raise ValueError(f"Location profile {clean_lid!r} not found")
            fresh_loc.sheet_paths = [
                rel_path,
                *[sp for sp in (fresh_loc.sheet_paths or []) if sp != rel_path],
            ][:4]
            saved = self.project_store.save_project(fresh)

        actual_model = str(getattr(res, "model", None) or "").strip() or chosen_model
        log_studio_event(
            "location_sheet.generated",
            projects_dir=self.project_store.projects_dir,
            enabled=bool(saved.telemetry_enabled),
            slug=clean_slug,
            location_id=clean_lid,
            engine_id=engine.id,
            model=actual_model,
            width=res.width,
            height=res.height,
            image_path=rel_path,
        )
        self.sse_bus.publish(
            clean_slug,
            "location_sheet.generated",
            {
                "project_slug": clean_slug,
                "location_id": clean_lid,
                "location_name": loc.name,
                "engine_id": engine.id,
                "model": actual_model,
                "image_path": rel_path,
            },
        )
        return {
            "ok": True,
            "location_id": clean_lid,
            "engine_id": engine.id,
            "model": actual_model,
            "image_path": rel_path,
            "width": res.width,
            "height": res.height,
            "project": saved.model_dump(mode="json"),
        }


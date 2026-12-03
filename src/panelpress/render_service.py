"""Slot render & inpaint orchestration, Directive 5 pre-queue validation, and SSE telemetry."""

from __future__ import annotations

import base64
import io
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, UnidentifiedImageError

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    extract_mask_luma,
)
from panelpress.adapters.drawthings_client import (
    acquire_drawthings_render_lock,
    compile_drawthings_prompt,
    is_drawthings_wedge_error,
)
from panelpress.adapters.drawthings_grpc import is_video_model_spec
from panelpress.adapters.registry import EngineRegistry
from panelpress.approval_gate import (
    ApprovalRequiredError,
    HeadroomIneligibleError,
)
from panelpress.config import ConfigManager
from panelpress.models import (
    UNIVERSAL_NEGATIVE,
    CastMember,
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
from panelpress.telemetry import log_studio_event, telemetry_logger
from panelpress.templates_meta import KOMA_TEMPLATES


class MaskValidationError(ValueError):
    """Raised when an inpaint mask fails Directive 5 validation (maps to HTTP 422)."""


class SlotLockedError(RuntimeError):
    """Raised when attempting to overwrite a locked/approved slot without `override_locked=True`."""


class UnknownEngineError(KeyError):
    """Raised when a requested `engine_id` does not exist in config (maps to HTTP 404)."""


class RenderCancelledError(RuntimeError):
    """Raised when an active render or inpaint is cancelled or revoked mid-flight (maps to HTTP 409)."""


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


def build_region_mask_image(width: int, height: int, region: Any) -> Image.Image:
    """Create a feathered grayscale mask (`L`, 64px aligned) for a named region or [x0,y0,x1,y1] box."""
    if isinstance(region, (list, tuple)) and len(region) == 4:
        x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in region]
    else:
        rname = str(region or "face").strip().lower()
        boxes = {
            "face": (0.20, 0.08, 0.80, 0.56),
            "hands": (0.18, 0.42, 0.82, 0.90),
            "upper_half": (0.04, 0.04, 0.96, 0.54),
            "lower_half": (0.04, 0.46, 0.96, 0.96),
        }
        x0, y0, x1, y1 = boxes.get(rname, (0.20, 0.12, 0.80, 0.65))

    if x1 <= x0:
        x0, x1 = 0.2, 0.8
    if y1 <= y0:
        y0, y1 = 0.15, 0.65

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    px0, py0 = int(round(x0 * width)), int(round(y0 * height))
    px1, py1 = int(round(x1 * width)), int(round(y1 * height))
    draw.rectangle([px0, py0, max(px0 + 16, px1), max(py0 + 16, py1)], fill=255)
    return mask.filter(
        ImageFilter.GaussianBlur(radius=max(4, min(width, height) // 64))
    )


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
    mask_im: Image.Image | None = None
    existing_mask_path: Path | None = None

    if req.mask_b64 is not None:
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
        if isinstance(req.region, str) and req.region.strip().lower() in (
            "full_img2img",
            "full",
            "none",
            "",
        ):
            return False, None, None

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
    else:
        return False, None, None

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
        if req.auto_align:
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
    r"\b(?:looking\s+at|staring\s+at|glancing\s+at|watching|thinking\s+(?:of|about)|hearing|listening\s+to|eyes\s+on|facing)\s+[a-z0-9_-]+\b"
)


def _cast_sheet_path(member: CastMember, pdir: Path) -> str | None:
    """Return the first existing relative cast sheet path on disk for `member`, or None."""
    for sp in member.sheet_paths or []:
        if sp:
            resolved = resolve_safe_repo_path(sp, pdir)
            if resolved and resolved.is_file():
                return sp
    for vlist in (member.variant_sheets or {}).values():
        for sp in vlist:
            if sp:
                resolved = resolve_safe_repo_path(sp, pdir)
                if resolved and resolved.is_file():
                    return sp
    return None


def resolve_slot_cast_members(
    slot: Slot,
    project: ProjectState,
    *,
    has_explicit_refs: bool = False,
) -> list[CastMember]:
    """
    Resolve ordered `CastMember`s depicted in `slot`:
    - Skips `panel_type == "environment"`.
    - Matches pinned `character_profile_ids`, then prompt/dialogue mentions (filtering gaze phrases),
      then single-cast fallback when no explicit reference images are attached.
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

    # 1. Pinned character_profile_ids
    pinned_tokens = {pid.strip().lower() for pid in slot.character_profile_ids if pid}
    for pid in slot.character_profile_ids:
        target = pid.strip().lower()
        for member in cast_items:
            if member.id.lower() == target or member.name.lower() == target:
                _add_member(member)
                break

    # 2. Text & speaker mention scan with gaze-phrase filter
    dlg_speakers = [
        str(b.speaker or "")
        for b in slot.balloons
        if str(b.speaker or "").strip().lower() != "caption"
    ]
    scan_text = " ".join([*(c for c in slot.chunks if c), *dlg_speakers]).lower()
    has_shared_interaction = any(tok in scan_text for tok in _SHARED_SCENE_TOKENS)
    gaze_stripped_scan = _GAZE_PHRASE_RE.sub(" ", scan_text)
    eff_scan_text = scan_text if has_shared_interaction else gaze_stripped_scan

    scan_matches: list[tuple[int, int, CastMember]] = []
    for idx, member in enumerate(cast_items):
        if member.id in matched_ids or member.id.lower() in pinned_tokens:
            continue
        pname = member.name.strip().lower()
        pname_clean = re.sub(r"\([^)]*\)", " ", pname).strip()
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
                if len(tok) >= 3:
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
        if _cast_sheet_path(member, pdir) is None
    ]


def resolve_slot_reference_images(
    slot: Slot,
    project: ProjectState,
    pdir: Path,
) -> tuple[list[Path], list[str]]:
    """
    Resolve safe reference image paths and character labels for a slot:
    - Explicit `slot.reference_images` always honored (even for environment panels).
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

    # 1. Explicit slot reference images
    for raw_ref in slot.reference_images:
        if raw_ref:
            _add_ref(Path(raw_ref).stem, raw_ref)

    if slot.panel_type == "environment":
        return [p for _, p in ordered[:10]], [lbl for lbl, _ in ordered[:10]]

    # 2-4. Pinned, mention-matched, and single-cast fallback cast sheets
    for member in resolve_slot_cast_members(
        slot, project, has_explicit_refs=bool(ordered)
    ):
        sp = _cast_sheet_path(member, pdir)
        if sp:
            _add_ref(member.name, sp)

    capped = ordered[:10]
    return [p for _, p in capped], [lbl for lbl, _ in capped]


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
        kind: Literal["render", "inpaint"],
    ) -> Iterator[None]:
        """Track the active render/inpaint on `engine_id` for cross-tab busy reporting."""
        self.engine_registry.set_active_render(
            engine_id,
            {
                "job_id": job_id,
                "project_slug": slug,
                "page_number": page_number,
                "slot_id": slot.slot_id,
                "panel_id": slot.panel_id,
                "model": model,
                "started_at": time.time(),
                "kind": kind,
            },
        )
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
    ) -> tuple[str, str]:
        raw_pos = (
            override_prompt
            if override_prompt is not None
            else ", ".join(c.strip() for c in slot.chunks if c and c.strip())
        )
        raw_neg = override_neg if override_neg is not None else slot.negative_prompt

        if engine.adapter == "draw_things_grpc":
            speakers = [b.speaker for b in slot.balloons if b.speaker]
            return compile_drawthings_prompt(
                positive=raw_pos,
                negative=raw_neg,
                panel_type=slot.panel_type,
                model_name=str(model_name or ""),
                cast=project.cast,
                character_profile_ids=slot.character_profile_ids,
                dialogue_speakers=speakers,
                has_references=bool(ref_labels),
                reference_labels=ref_labels,
            )
        return raw_pos, raw_neg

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
    ) -> tuple[Slot, PanelRender]:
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
            if is_default_cc and can_auto_center:
                det = detect_face_and_eye_regions(out_path, fresh_face_detection_panel_data(slot))
                if isinstance(det, dict) and det.get("recommended_crop_center"):
                    rc = det["recommended_crop_center"]
                    resolved_cc = (float(rc[0]), float(rc[1]))

            extract_512_audit_crop(out_path, resolved_cc, crop_path)
            qa_rep = VlmQaReport(
                width=result.width,
                height=result.height,
                latent_aligned_64px=(result.width % 64 == 0 and result.height % 64 == 0),
                recommended_crop_center=resolved_cc,
            )

        rel_img = str(out_path.resolve().relative_to(pdir.resolve()))
        rel_crop = str(crop_path.resolve().relative_to(pdir.resolve()))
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
        )

        try:
            with self.project_store.get_lock(slug):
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
        ref_paths, ref_labels = resolve_slot_reference_images(slot, project, pdir)
        pos_prompt, neg_prompt = self._compile_prompts(
            engine=engine,
            slot=slot,
            project=project,
            model_name=chosen_model,
            ref_labels=ref_labels,
        )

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

        if slot.panel_type != "environment":
            if loras:
                for item in loras:
                    if isinstance(item, dict):
                        _add_lora(
                            item.get("file"),
                            float(item.get("weight", 0.75)),
                            str(item.get("mode") or "all"),
                        )
            else:
                for lspec in slot.loras or []:
                    _add_lora(lspec.file, lspec.weight, lspec.mode)
                if slot.lora_name:
                    _add_lora(slot.lora_name, slot.lora_strength, "all")
                for cid in slot.character_profile_ids or []:
                    member = project.cast.get(cid)
                    if member and member.lora_name:
                        _add_lora(member.lora_name, member.lora_strength, "all")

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
                        slot.chunks[0],
                        slot.chunks[1],
                        slot.chunks[2],
                        slot.chunks[3],
                    ),
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    panel_type=slot.panel_type,
                    shot_scale=slot.shot_scale,
                    seed=int(seed),
                    model=chosen_model,
                    sampler=sampler or slot.sampler or "DPM++ 2M AYS",
                    steps=int(steps if steps is not None else (slot.steps if slot.steps is not None else 24)),
                    cfg_scale=float(cfg_scale if cfg_scale is not None else (slot.cfg_scale if slot.cfg_scale is not None else 5.5)),
                    clip_skip=int(clip_skip if clip_skip is not None else (slot.clip_skip if slot.clip_skip is not None else 2)),
                    shift=float(shift if shift is not None else (slot.shift if slot.shift is not None else 1.0)),
                    hires_fix=hires_fix,
                    upscaler=upscaler,
                    loras=eff_loras,
                    reference_images=ref_paths,
                    reference_labels=ref_labels,
                    crop_center=slot.crop_center,
                    priority=priority,
                    force_raw_knobs=force_raw_knobs,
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
        chosen_model = req.model or slot.model or engine.default_model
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
            candidate_seed = 888201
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
                        },
                    )
                    cs_res = self.render_cast_sheet(
                        clean_slug,
                        member.id,
                        engine_id=fallback_eid,
                        model=None,
                        cancel_event=cancel_event,
                    )
                    generated_cast_sheets.append(
                        {
                            "profile_id": member.id,
                            "profile_name": member.name,
                            "sheet_path": cs_res.get("sheet_path"),
                            "engine_id": cs_res.get("engine_id"),
                            "model": cs_res.get("model"),
                        }
                    )
                project = self.project_store.get_project(clean_slug)
                page, slot = self.project_store.resolve_slot(
                    project, slot.slot_id, page_number=page.page_number
                )

        result = self._execute_candidate_render(
            slug=clean_slug,
            page=page,
            slot=slot,
            project=project,
            pdir=pdir,
            engine=engine,
            adapter=adapter,
            chosen_model=chosen_model,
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
        )
        return {
            "ok": True,
            "page_number": page.page_number,
            "slot": updated_slot.model_dump(mode="json"),
            "render": panel_render.model_dump(mode="json"),
            "generated_cast_sheets": generated_cast_sheets,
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

        engine, adapter = self._resolve_engine(req.engine_id, slot, project)
        chosen_model = req.model or slot.model or engine.default_model
        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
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
                    cancel_event=eff_cancel,
                    init_image_path=init_path,
                    mask_path=mask_path,
                    strength=float(req.strength),
                    is_masked=is_masked,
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
            override_locked=req.override_locked,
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

    def render_cast_sheet(
        self,
        slug: str,
        profile_id: str,
        *,
        engine_id: str | None = None,
        model: str | None = None,
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Generate a character sheet (auto-preferring dedicated turnaround models) and prepend it to `member.sheet_paths`."""
        clean_slug = validate_slug(slug)
        project = self.project_store.get_project(clean_slug)
        member = project.cast.get(profile_id)
        if member is None:
            raise KeyError(f"Cast profile {profile_id!r} not found")

        cast_slot_id = "s1"
        panel_id = f"cast_{profile_id}"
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

        if engine_id is None and model is None:
            dedicated = self._find_dedicated_charsheet_engine()
            if dedicated is not None:
                engine, adapter, chosen_model = dedicated
            else:
                engine, adapter = self._resolve_engine(None, cast_slot_stub, project)
                chosen_model = engine.default_model
        else:
            engine, adapter = self._resolve_engine(engine_id, cast_slot_stub, project)
            chosen_model = model or engine.default_model
            if chosen_model is None and hasattr(adapter, "resolve_charsheet_model"):
                try:
                    chosen_model = adapter.resolve_charsheet_model(engine)
                except Exception:
                    chosen_model = None

        if is_video_model_name(chosen_model):
            raise ValueError(
                f"Video model {chosen_model!r} is rejected for still panel rendering"
            )

        is_dedicated_charsheet = bool(
            chosen_model and "characterdesignsheet" in chosen_model.lower()
        )
        if is_dedicated_charsheet:
            sheet_width, sheet_height = 1024, 1024
            desc_parts = [
                lead_desc,
                member.default_wardrobe,
                member.accessories,
            ]
            chunks: tuple[str, str, str, str] = (
                lead_desc,
                member.default_wardrobe or "",
                member.accessories or "",
                "clean solid white studio background",
            )
            neg_parts = [
                UNIVERSAL_NEGATIVE,
                ", ".join(member.negative_hair_bans),
                "text, watermark, blurry",
            ]
        else:
            sheet_width, sheet_height = 768, 768
            desc_parts = [
                lead_desc,
                member.default_wardrobe,
                member.accessories,
                "clean character reference portrait, front-facing upper-body to full figure, neutral studio background, crisp anime linework and cel shading",
            ]
            chunks = (
                lead_desc,
                member.default_wardrobe or "",
                member.accessories or "",
                "clean character reference portrait, front-facing upper-body to full figure, neutral studio background",
            )
            neg_parts = [
                UNIVERSAL_NEGATIVE,
                ", ".join(member.negative_hair_bans),
                "split screen, multiple views, turnaround, collage, text, watermark",
            ]
        raw_neg = ", ".join(p for p in neg_parts if p and p.strip())
        cast_slot = cast_slot_stub.model_copy(
            update={"chunks": chunks, "negative_prompt": raw_neg}
        )

        job_id = f"cast_{uuid4().hex[:8]}"
        render_id = f"ren_{uuid4().hex[:10]}"
        pdir = self.project_store.project_dir(clean_slug)
        out_path = pdir / "cast" / f"{profile_id}_sheet_{render_id}.png"
        eff_seed = int(
            seed if seed is not None else (888201 + 97 * len(member.sheet_paths or []))
        )

        self._check_protected_node(
            engine=engine,
            adapter=adapter,
            model_name=chosen_model,
            panel_id=panel_id,
            job_id=job_id,
            slug=clean_slug,
            slot_id=cast_slot_id,
            page_number=1,
        )

        raw_pos = ", ".join(p.strip() for p in desc_parts if p and p.strip())
        if engine.adapter == "draw_things_grpc":
            pos_prompt, neg_prompt = compile_drawthings_prompt(
                positive=raw_pos,
                negative=raw_neg,
                panel_type="character",
                model_name=str(chosen_model or ""),
                cast=[member],
                character_profile_ids=[member.id],
                has_references=False,
            )
        else:
            pos_prompt, neg_prompt = raw_pos, raw_neg

        out_path.parent.mkdir(parents=True, exist_ok=True)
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
                    job_id=job_id,
                    slug=clean_slug,
                )
                with self.engine_registry.approval_gate.render_cancel_scope(
                    engine.id, cancel_event
                ) as eff_cancel:
                    adapter_req = AdapterRenderRequest(
                        job_id=job_id,
                        project_slug=clean_slug,
                        page_number=1,
                        slot_id=cast_slot_id,
                        panel_id=panel_id,
                        render_id=render_id,
                        out_path=out_path,
                        width=sheet_width,
                        height=sheet_height,
                        chunks=chunks,
                        prompt=pos_prompt,
                        negative_prompt=neg_prompt,
                        panel_type="character",
                        shot_scale="medium_shot",
                        seed=eff_seed,
                        model=chosen_model,
                        loras=eff_loras,
                        cancel_event=eff_cancel,
                    )
                    try:
                        with self._track_active_render(
                            engine_id=engine.id,
                            job_id=job_id,
                            slug=clean_slug,
                            page_number=1,
                            slot=cast_slot,
                            model=chosen_model,
                            kind="render",
                        ):
                            result = adapter.render_panel(engine, adapter_req)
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
                        if is_cancelled:
                            raise RenderCancelledError(str(exc)) from exc
                        raise

            rel_path = str(result.image_path.resolve().relative_to(pdir.resolve()))
            with self.project_store.get_lock(clean_slug):
                fresh = self.project_store.get_project(clean_slug)
                fresh_member = fresh.cast.get(profile_id)
                if fresh_member is None:
                    raise KeyError(f"Cast profile {profile_id!r} not found")
                fresh_member.sheet_paths = [
                    rel_path,
                    *[sp for sp in (fresh_member.sheet_paths or []) if sp != rel_path],
                ]
                saved = self.project_store.save_project(fresh)
                saved_member = saved.cast[profile_id]
        finally:
            if engine.guard_policy and engine.guard_policy.require_human_approval:
                self.engine_registry.approval_gate.consume_panel_approval(engine.id, panel_id)

        log_studio_event(
            "cast_sheet.generated",
            projects_dir=self.project_store.projects_dir,
            enabled=bool(saved.telemetry_enabled),
            slug=clean_slug,
            profile_id=profile_id,
            engine_id=engine.id,
            model=chosen_model,
            width=sheet_width,
            height=sheet_height,
            sheet_path=rel_path,
        )
        self.sse_bus.publish(
            clean_slug,
            "cast_sheet.generated",
            {
                "project_slug": clean_slug,
                "profile_id": profile_id,
                "profile_name": saved_member.name,
                "engine_id": engine.id,
                "model": chosen_model,
                "sheet_path": rel_path,
            },
        )

        return {
            "ok": True,
            "profile_id": profile_id,
            "engine_id": engine.id,
            "model": chosen_model,
            "sheet_path": rel_path,
            "cast_member": saved_member.model_dump(mode="json"),
            "project": saved.model_dump(mode="json"),
        }


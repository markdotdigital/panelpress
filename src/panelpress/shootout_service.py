"""Interactive A/B Style & Model Shootout Lab service for side-by-side slot comparison & promotion."""

from __future__ import annotations

import copy
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from panelpress.adapters.cloud_image import RenderCancelledError
from panelpress.approval_gate import ApprovalRequiredError
from panelpress.compositor.koma import render_koma_page
from panelpress.models import (
    LoraSpec,
    PageChromeConfig,
    RenderRequest,
    SlotQaRequest,
)
from panelpress.project_store import validate_slug
from panelpress.qa_service import run_slot_qa
from panelpress.render_service import EngineUnavailableError, RenderService, SlotLockedError
from panelpress.style_presets import resolve_style_preset


class ShootoutCandidateSpec(BaseModel):
    label: str = ""
    style_preset: str | None = None
    model: str | None = None
    engine_id: str | None = None
    loras: list[dict[str, Any]] | None = None
    steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


_SHOOTOUT_LOCKS_GUARD = threading.Lock()
_SHOOTOUT_LOCKS: dict[str, threading.Lock] = {}


def _get_shootout_lock(slug: str) -> threading.Lock:
    with _SHOOTOUT_LOCKS_GUARD:
        lk = _SHOOTOUT_LOCKS.get(slug)
        if lk is None:
            lk = threading.Lock()
            _SHOOTOUT_LOCKS[slug] = lk
        return lk


class SlotShootoutRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    candidates: list[ShootoutCandidateSpec] = Field(min_length=2, max_length=4)
    shared_seed: int | None = Field(default=None, ge=0)
    run_qa: bool = True
    override_locked: bool = False
    async_mode: bool = False


class SlotShootoutPromoteRequest(BaseModel):
    render_id: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    apply_style_to_project: bool = False
    pin_model_to_slot: bool = False
    override_locked: bool = False


def _merge_negative_guard(base_neg: str, guard: str | None) -> str:
    parts = [p.strip() for p in str(base_neg or "").split(",") if p.strip()]
    seen = {p.lower() for p in parts}
    for term in str(guard or "").split(","):
        clean = term.strip()
        if clean and clean.lower() not in seen:
            parts.append(clean)
            seen.add(clean.lower())
    return ", ".join(parts)


def run_slot_shootout(
    *,
    slug: str,
    slot_id_or_panel_id: str,
    req: SlotShootoutRequest,
    render_service: RenderService,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    job_id: str | None = None,
    on_engine_start: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """
    Render 2..4 style/model candidates on a single slot without permanently mutating
    project style or losing the original slot prompt/active render, then score each
    candidate side-by-side so the creator or agent can 1-click promote the winner.
    """
    clean_slug = validate_slug(slug)

    # Fail fast on any unknown style_preset or unsafe LoRA spec before mutating state or touching GPU queues
    import math as _math

    resolved_presets: list[dict[str, Any] | None] = []
    for cand in req.candidates:
        raw_sp = str(cand.style_preset or "").strip()
        if raw_sp:
            preset_obj = resolve_style_preset(raw_sp)
            if preset_obj is None:
                raise ValueError(f"Unknown style_preset {raw_sp!r} in shootout candidate")
            resolved_presets.append(preset_obj)
        else:
            resolved_presets.append(None)
        if cand.loras is not None:
            for item in cand.loras:
                if not isinstance(item, dict):
                    raise ValueError("Invalid LoRA specification in shootout candidate")
                lfile = str(item.get("file") or "").strip()
                if lfile and (".." in lfile or "/" in lfile or "\\" in lfile):
                    raise ValueError(f"Unsafe LoRA filename {lfile!r} in shootout candidate")
                if "weight" in item and item["weight"] is not None:
                    lw = float(item["weight"])
                    if not _math.isfinite(lw) or lw < -2.0 or lw > 3.0:
                        raise ValueError(f"LoRA weight {lw!r} out of allowed range [-2.0, 3.0]")

    shootout_lock = _get_shootout_lock(clean_slug)
    if not shootout_lock.acquire(blocking=False):
        raise EngineUnavailableError(
            f"Another A/B shootout is already running on project {clean_slug!r}; wait for it to finish."
        )
    try:
        return _run_slot_shootout_locked(
            clean_slug=clean_slug,
            slot_id_or_panel_id=slot_id_or_panel_id,
            req=req,
            resolved_presets=resolved_presets,
            render_service=render_service,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
            job_id=job_id,
            on_engine_start=on_engine_start,
        )
    finally:
        shootout_lock.release()


def _run_slot_shootout_locked(
    *,
    clean_slug: str,
    slot_id_or_panel_id: str,
    req: SlotShootoutRequest,
    resolved_presets: list[dict[str, Any] | None],
    render_service: RenderService,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    job_id: str | None = None,
    on_engine_start: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    store = render_service.project_store
    sse_bus = render_service.sse_bus

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot = store.resolve_slot(
            project, slot_id_or_panel_id, page_number=req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to run A/B shootout."
            )
        target_page_number = page.page_number
        target_slot_id = slot.slot_id
        target_panel_id = slot.panel_id
        orig_active_render_id = slot.active_render_id
        orig_crop_center = slot.crop_center
        orig_chunks = list(slot.chunks)
        orig_negative = str(slot.negative_prompt or "")
        orig_model = slot.model
        orig_loras = copy.deepcopy(slot.loras)
        orig_project_style = project.style_preset
        orig_had_composite = bool(page.composite_path)

    base_seed = (
        int(req.shared_seed)
        if req.shared_seed is not None
        else (secrets.randbelow(2_147_483_000) + 1)
    )
    total_candidates = len(req.candidates)
    results: list[dict[str, Any]] = []

    def _notify(pct: float, stage: str, detail: str, done_count: int) -> None:
        payload = {
            "slug": clean_slug,
            "page_number": target_page_number,
            "slot_id": target_slot_id,
            "panel_id": target_panel_id,
            "stage": stage,
            "progress_pct": round(max(0.0, min(100.0, pct)), 1),
            "detail": detail,
            "candidates_done": done_count,
            "candidates_total": total_candidates,
        }
        if progress_cb is not None:
            try:
                progress_cb(payload)
            except Exception:
                pass
        if sse_bus is not None:
            try:
                sse_bus.publish(clean_slug, "slot.shootout.progress", payload)
            except Exception:
                pass

    try:
        for idx, cand in enumerate(req.candidates):
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("A/B Shootout cancelled by user")

            preset_obj = resolved_presets[idx]
            preset_id = str(preset_obj["id"]) if preset_obj is not None else None
            label = (
                cand.label.strip()
                or (
                    f"{preset_obj['label']}" + (f" · {cand.model}" if cand.model else "")
                    if preset_obj is not None
                    else (cand.model or f"Candidate {idx + 1}")
                )
            )
            _notify(
                (idx / float(max(1, total_candidates))) * 100.0,
                "rendering_candidate",
                f"Rendering candidate {idx + 1}/{total_candidates}: {label}",
                idx,
            )

            # Prepare temporary candidate prompt & style guard cleanly
            cand_chunks = list(orig_chunks)
            while len(cand_chunks) < 4:
                cand_chunks.append("")
            cand_neg = orig_negative
            if preset_obj is not None:
                vis_dna = str(preset_obj.get("visual_dna") or "").strip()
                if vis_dna:
                    cand_chunks[3] = vis_dna
                cand_neg = _merge_negative_guard(cand_neg, preset_obj.get("negative_style_guard"))

            cand_lora_models: list[LoraSpec] = []
            if cand.loras is not None:
                for item in cand.loras:
                    if isinstance(item, dict) and str(item.get("file") or "").strip():
                        cand_lora_models.append(
                            LoraSpec(
                                file=str(item["file"]).strip(),
                                weight=float(item.get("weight", 0.85)),
                            )
                        )
            elif preset_obj is not None and preset_obj.get("preferred_loras"):
                # Let render_service auto-bind preferred LoRAs based on project.style_preset
                cand_lora_models = []
            else:
                cand_lora_models = copy.deepcopy(orig_loras)

            with store.get_lock(clean_slug):
                fresh = store.get_project(clean_slug)
                pg_f = fresh.pages[target_page_number - 1]
                sl_f = pg_f.slots[target_slot_id]
                sl_f.chunks = cand_chunks[:4]
                sl_f.negative_prompt = cand_neg
                sl_f.loras = cand_lora_models
                # Always reset to orig_project_style when candidate omits style_preset (prevents leakage)
                fresh.style_preset = preset_id if preset_id is not None else orig_project_style
                store.save_project(fresh)

            if on_engine_start is not None:
                try:
                    eng_obj, _ = render_service._resolve_engine(cand.engine_id, sl_f, fresh)
                    on_engine_start(eng_obj.id, eng_obj.adapter)
                except Exception:
                    pass

            cand_seed = int(cand.seed) if cand.seed is not None else base_seed
            t0 = time.monotonic()
            render_req = RenderRequest(
                page_number=target_page_number,
                engine_id=cand.engine_id,
                model=cand.model,
                steps=cand.steps,
                cfg_scale=cand.cfg_scale,
                seed=cand_seed,
                job_id=job_id,
                override_locked=True,
                require_prompt=False,
                async_mode=False,
            )
            try:
                r_out = render_service.render_slot(
                    clean_slug,
                    target_slot_id,
                    render_req,
                    cancel_event=cancel_event,
                )
            except (RenderCancelledError, ApprovalRequiredError):
                raise
            except Exception as exc:
                results.append(
                    {
                        "index": idx,
                        "label": label,
                        "ok": False,
                        "error": str(exc),
                        "style_preset": preset_id,
                        "model": cand.model,
                        "engine_id": cand.engine_id,
                        "seed": cand_seed,
                        "latency_s": round(time.monotonic() - t0, 2),
                    }
                )
                continue

            latency_s = round(time.monotonic() - t0, 2)
            ren_dict = dict(r_out.get("render") or {})
            rid = str(ren_dict.get("render_id") or "")

            # Tag the render record with shootout metadata
            with store.get_lock(clean_slug):
                fresh = store.get_project(clean_slug)
                sl_f = fresh.pages[target_page_number - 1].slots[target_slot_id]
                for rr in sl_f.renders:
                    if rr.render_id == rid:
                        rr.style_preset = preset_id
                        rr.shootout_label = label
                        break
                store.save_project(fresh)

            qa_score: int | None = None
            qa_passed: bool | None = None
            qa_defects: list[str] = []
            ocr_baked = False
            if req.run_qa and rid:
                try:
                    qa_res = run_slot_qa(
                        slug=clean_slug,
                        slot_id_or_panel_id=target_slot_id,
                        req=SlotQaRequest(
                            page_number=target_page_number,
                            render_id=rid,
                            use_vlm=False,
                            auto_reroll=False,
                        ),
                        config_manager=render_service.config_manager,
                        project_store=store,
                        engine_registry=render_service.engine_registry,
                        render_service=render_service,
                    )
                    qrep = dict(qa_res.get("qa_report") or {})
                    qa_score = int(qrep["score"]) if qrep.get("score") is not None else None
                    qa_passed = bool(qrep.get("pass", qrep.get("passed", True)))
                    qa_defects = list(qrep.get("defects") or [])
                    ocr_baked = bool(qrep.get("ocr_baked_text_detected", False))
                except Exception:
                    pass

            rel_path = str(ren_dict.get("image_path") or "").lstrip("/")
            results.append(
                {
                    "index": idx,
                    "label": label,
                    "ok": True,
                    "render_id": rid,
                    "image_path": rel_path,
                    "image_url": f"/api/projects/{clean_slug}/files/{rel_path}" if rel_path else None,
                    "style_preset": preset_id,
                    "model": str(ren_dict.get("model") or cand.model or ""),
                    "engine_id": str(ren_dict.get("engine_id") or cand.engine_id or ""),
                    "seed": int(ren_dict.get("seed") or cand_seed),
                    "width": int(ren_dict.get("width") or 0),
                    "height": int(ren_dict.get("height") or 0),
                    "latency_s": latency_s,
                    "qa_score": qa_score,
                    "qa_passed": qa_passed,
                    "ocr_baked_text_detected": ocr_baked,
                    "defects": qa_defects,
                }
            )
    finally:
        # Always restore original project style + slot prompt/model/loras/active_render/crop_center
        with store.get_lock(clean_slug):
            fresh = store.get_project(clean_slug)
            fresh.style_preset = orig_project_style
            pg_f = fresh.pages[target_page_number - 1]
            sl_f = pg_f.slots[target_slot_id]
            sl_f.chunks = orig_chunks
            sl_f.negative_prompt = orig_negative
            sl_f.model = orig_model
            sl_f.loras = orig_loras
            sl_f.crop_center = orig_crop_center
            if orig_active_render_id and any(r.render_id == orig_active_render_id for r in sl_f.renders):
                sl_f.active_render_id = orig_active_render_id
            elif orig_active_render_id is None:
                sl_f.active_render_id = None
            store.save_project(fresh)
        if orig_had_composite:
            try:
                render_service._refresh_existing_page_composite(clean_slug, target_page_number)
            except Exception:
                pass

    # Pick recommended winner among succeeded candidates
    succeeded = [r for r in results if r.get("ok") and r.get("render_id")]
    recommended_winner_render_id: str | None = None
    if succeeded:
        best = max(
            succeeded,
            key=lambda r: (
                1 if r.get("qa_passed") is not False else 0,
                0 if r.get("ocr_baked_text_detected") else 1,
                int(r.get("qa_score") if r.get("qa_score") is not None else 80),
                -float(r.get("latency_s") or 0.0),
            ),
        )
        recommended_winner_render_id = str(best["render_id"])

    selected_for_empty_slot = False
    with store.get_lock(clean_slug):
        final_project = store.get_project(clean_slug)
        final_slot = final_project.pages[target_page_number - 1].slots[target_slot_id]
        # If slot had no prior active render, select the recommended winner immediately
        if not orig_active_render_id and recommended_winner_render_id:
            final_slot.active_render_id = recommended_winner_render_id
            final_project = store.save_project(final_project)
            final_slot = final_project.pages[target_page_number - 1].slots[target_slot_id]
            selected_for_empty_slot = True
    if selected_for_empty_slot and orig_had_composite:
        try:
            render_service._refresh_existing_page_composite(clean_slug, target_page_number)
        except Exception:
            pass

    payload_out: dict[str, Any] = {
        "ok": True,
        "slug": clean_slug,
        "page_number": target_page_number,
        "slot_id": target_slot_id,
        "panel_id": target_panel_id,
        "shared_seed": base_seed,
        "candidate_count": total_candidates,
        "succeeded_count": len(succeeded),
        "recommended_winner_render_id": recommended_winner_render_id,
        "candidates": results,
        "slot": final_slot.model_dump(mode="json"),
        "project": final_project.model_dump(mode="json"),
    }
    _notify(100.0, "completed", f"Shootout complete ({len(succeeded)}/{total_candidates} rendered)", total_candidates)
    if sse_bus is not None:
        try:
            sse_bus.publish(
                clean_slug,
                "slot.shootout.completed",
                {
                    "page_number": target_page_number,
                    "slot_id": target_slot_id,
                    "panel_id": target_panel_id,
                    "recommended_winner_render_id": recommended_winner_render_id,
                    "succeeded_count": len(succeeded),
                    "candidate_count": total_candidates,
                },
            )
        except Exception:
            pass
    return payload_out


def promote_shootout_winner(
    *,
    slug: str,
    slot_id_or_panel_id: str,
    req: SlotShootoutPromoteRequest,
    render_service: RenderService,
) -> dict[str, Any]:
    """Promote a shootout render to active_render_id, optionally applying its style & model."""
    clean_slug = validate_slug(slug)
    store = render_service.project_store
    sse_bus = render_service.sse_bus
    ts_ms = int(time.time() * 1000)
    applied_style: str | None = None
    pinned_model: str | None = None

    with store.get_lock(clean_slug):
        project = store.get_project(clean_slug)
        page, slot = store.resolve_slot(
            project, slot_id_or_panel_id, page_number=req.page_number
        )
        if (slot.locked or slot.approval_state == "approved") and not req.override_locked:
            raise SlotLockedError(
                f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to promote winner."
            )
        target_render = next(
            (r for r in slot.renders if r.render_id == req.render_id.strip()),
            None,
        )
        if target_render is None:
            raise FileNotFoundError(
                f"Render {req.render_id!r} not found in slot {slot.panel_id or slot.slot_id}"
            )

        slot.active_render_id = target_render.render_id
        if req.pin_model_to_slot and target_render.model:
            slot.model = target_render.model
            pinned_model = target_render.model
        if req.apply_style_to_project and target_render.style_preset:
            preset = resolve_style_preset(target_render.style_preset)
            if preset is not None:
                project.style_preset = str(preset["id"])
                project.dialogue_font = str(preset["dialogue_font"])
                project.sfx_font = str(preset["sfx_font"])
                project.title_font = str(preset["title_font"])
                project.render_mode = preset["render_mode"]
                project.reading_direction = preset["reading_direction"]
                project.page_chrome = PageChromeConfig.model_validate(preset["page_chrome"])
                applied_style = str(preset["id"])

        pdir = store.project_dir(clean_slug)
        page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
        render_koma_page(
            page,
            str(page_out),
            comic_title=project.title,
            project_root=pdir,
            dialogue_font=project.dialogue_font,
            sfx_font=project.sfx_font,
            title_font=project.title_font,
            render_mode=project.render_mode,
            reading_direction=project.reading_direction,
            page_chrome=project.page_chrome,
            harmonize_tones=project.tone_harmonization,
        )
        rel_comp = f"pages/{page_out.name}"
        page.composite_path = rel_comp
        saved = store.save_project(project)
        saved_page = saved.pages[page.page_number - 1]
        saved_slot = saved_page.slots[slot.slot_id]

    composite_url = f"/api/projects/{clean_slug}/files/{rel_comp}?t={ts_ms}"
    if sse_bus is not None:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": saved_page.page_number,
                "composite_url": composite_url,
                "updated_at": saved.updated_at,
            },
        )
    return {
        "ok": True,
        "slug": clean_slug,
        "page_number": saved_page.page_number,
        "slot_id": saved_slot.slot_id,
        "render": target_render.model_dump(mode="json"),
        "applied_style_preset": applied_style,
        "pinned_model": pinned_model,
        "composite_url": composite_url,
        "slot": saved_slot.model_dump(mode="json"),
        "project": saved.model_dump(mode="json"),
    }

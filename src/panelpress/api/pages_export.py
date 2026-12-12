"""Page composition, 512x512 audit re-crop, 300 DPI Tankobon PDF, and continuity sheet endpoints."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from PIL import UnidentifiedImageError
from pydantic import BaseModel, ValidationError

from panelpress.adapters.blueprint import BlueprintAdapter, register_blueprint_adapter
from panelpress.adapters.registry import EngineRegistry
from panelpress.compositor.export import (
    build_continuity_progression_sheet,
    export_project_pdf,
    extract_512_audit_crop,
)
from panelpress.compositor.koma import render_koma_page
from panelpress.json_utils import validation_error_detail
from panelpress.models import (
    CoverMeta,
    CropRequest,
    Page,
    PageSnapshot,
    ProjectState,
    Slot,
)
from panelpress.project_store import (
    AmbiguousSlotError,
    ProjectNotFoundError,
    SlotNotFoundError,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.telemetry import log_studio_event
from panelpress.templates_meta import KOMA_TEMPLATES


class PageCompositeBody(BaseModel):
    save_snapshot: bool = False
    scene_header: str | None = None
    cover_meta: CoverMeta | dict[str, Any] | None = None
    slots: dict[str, dict[str, Any]] | None = None


class ActiveRenderBody(BaseModel):
    render_id: str
    page_number: int | None = None
    override_locked: bool = False


class ExportPdfBody(BaseModel):
    page_numbers: list[int] | None = None


def register_adapters(registry: EngineRegistry) -> BlueprintAdapter:
    """Explicit registration hook for the full BlueprintAdapter."""
    return register_blueprint_adapter(registry)


def _ensure_blueprint_registered(request: Request) -> BlueprintAdapter:
    return register_blueprint_adapter(request.app.state.engine_registry)


router = APIRouter(
    tags=["pages_export"],
    dependencies=[Depends(_ensure_blueprint_registered)],
)


def _file_url(slug: str, rel_path: str, ts_ms: int) -> str:
    clean_rel = rel_path.lstrip("/")
    return f"/api/projects/{slug}/files/{clean_rel}?t={ts_ms}"


def _apply_page_updates(page: Page, req: PageCompositeBody) -> None:
    if req.scene_header is not None:
        page.scene_header = str(req.scene_header)

    if req.cover_meta is not None:
        raw_cm = (
            req.cover_meta.model_dump(mode="python")
            if isinstance(req.cover_meta, CoverMeta)
            else dict(req.cover_meta)
        )
        base_cm = (
            page.cover_meta.model_dump(mode="python")
            if page.cover_meta
            else CoverMeta().model_dump(mode="python")
        )
        base_cm.update(raw_cm)
        page.cover_meta = CoverMeta.model_validate(base_cm)

    if req.slots is not None:
        for sid, slot_patch in req.slots.items():
            if sid not in page.slots:
                raise SlotNotFoundError(
                    f"Slot {sid!r} not found on page {page.page_number}"
                )
            if not isinstance(slot_patch, dict):
                raise ValueError(f"Slot patch for {sid!r} must be an object")
            cur = page.slots[sid].model_dump(mode="python")
            for k, v in slot_patch.items():
                if k in {"slot_id", "panel_id"}:
                    continue
                cur[k] = v
            page.slots[sid] = Slot.model_validate(cur)


def _count_rendered_slots(project: ProjectState, pdir: Path) -> tuple[int, int]:
    total_slots = 0
    rendered_count = 0
    panels_dir = pdir / "panels"
    for page in project.pages:
        slot_ids = KOMA_TEMPLATES[page.template_id]["slot_ids"]
        for sid in slot_ids:
            slot = page.slots.get(sid)
            if slot is None:
                continue
            total_slots += 1
            active_render = None
            if slot.active_render_id:
                active_render = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
            if active_render is None and slot.renders:
                active_render = slot.renders[-1]

            found = False
            if active_render is not None and active_render.image_path:
                safe = resolve_safe_repo_path(active_render.image_path, pdir)
                if safe is not None and safe.is_file():
                    found = True
            if not found and slot.panel_id:
                fallback = panels_dir / f"panel_{slot.panel_id}.png"
                if fallback.is_file():
                    found = True
            if found:
                rendered_count += 1
    return total_slots, rendered_count


@router.post("/api/projects/{slug}/pages/{n}/composite")
def composite_page(
    request: Request,
    slug: str,
    n: int,
    body: PageCompositeBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus
    req = body or PageCompositeBody()

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    meta_out: dict[str, Any] = {}
    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        if n < 1 or n > len(project.pages):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {n} not found in project {clean_slug!r}",
            )

        working = project.model_copy(deep=True)
        target_page = working.pages[n - 1]
        try:
            _apply_page_updates(target_page, req)
            if req.save_snapshot:
                snap = PageSnapshot(
                    reason="manual",
                    template_id=target_page.template_id,
                    scene_header=target_page.scene_header,
                    cover_meta=copy.deepcopy(target_page.cover_meta),
                    slots=copy.deepcopy(target_page.slots),
                )
                target_page.snapshots = (target_page.snapshots + [snap])[-20:]
            validated = ProjectState.model_validate(working.model_dump(mode="python"))
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc
        except SlotNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        pdir = store.project_dir(clean_slug)
        page_to_render = validated.pages[n - 1]
        page_out = pdir / "pages" / f"page_{n:03d}.png"
        try:
            render_koma_page(
                page_to_render,
                str(page_out),
                comic_title=validated.title,
                project_root=pdir,
                metadata_out=meta_out,
                dialogue_font=validated.dialogue_font,
                sfx_font=validated.sfx_font,
                title_font=validated.title_font,
                render_mode=validated.render_mode,
                reading_direction=validated.reading_direction,
            )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Corrupt or unreadable panel image during composite: {exc}",
            ) from exc
        rel_composite = f"pages/{page_out.name}"
        page_to_render.composite_path = rel_composite
        saved = store.save_project(validated)
        updated_page = saved.pages[n - 1]

    composite_url = _file_url(clean_slug, rel_composite, ts_ms)
    sse_bus.publish(
        clean_slug,
        "page.composited",
        {
            "page_number": n,
            "composite_url": composite_url,
            "updated_at": saved.updated_at,
        },
    )

    return {
        "ok": True,
        "page_number": n,
        "composite_path": rel_composite,
        "composite_url": composite_url,
        "page_url": composite_url,
        "panel_count": int(meta_out.get("panel_count", 0)),
        "panel_lettering": list(meta_out.get("panel_lettering", [])),
        "page": updated_page.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/slots/{slot_id}/crop")
def recrop_slot_audit(
    request: Request,
    slug: str,
    slot_id: str,
    page_number: int | None = Query(default=None, ge=1),
    body: CropRequest | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    req = body or CropRequest()
    resolved_page = req.page_number if req.page_number is not None else page_number

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
            page, slot = store.resolve_slot(
                project, slot_id, page_number=resolved_page
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except SlotNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except AmbiguousSlotError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        target_render = None
        if req.render_id:
            target_render = next(
                (r for r in slot.renders if r.render_id == req.render_id),
                None,
            )
            if target_render is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Render {req.render_id!r} not found in slot {slot.panel_id or slot.slot_id}",
                )
        else:
            if slot.active_render_id:
                target_render = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
            if target_render is None and slot.renders:
                target_render = slot.renders[-1]
            if target_render is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Slot {slot.panel_id or slot.slot_id} has no renders to crop",
                )

        pdir = store.project_dir(clean_slug)
        panel_path = resolve_safe_repo_path(target_render.image_path, pdir)
        if panel_path is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Render image path escapes project root",
            )
        if not panel_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Rendered panel file not found: {target_render.image_path}",
            )

        crops_dir = (pdir / "crops").resolve()
        crop_out = resolve_safe_repo_path(
            f"crops/{target_render.render_id}_crop_512.png", pdir
        )
        if crop_out is None or crop_out.parent != crops_dir:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Crop output path escapes project crops directory",
            )
        try:
            extract_512_audit_crop(panel_path, req.crop_center, crop_out)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        rel_crop = f"crops/{crop_out.name}"
        slot.crop_center = req.crop_center
        target_render.crop_512_path = rel_crop
        saved = store.save_project(project)
        updated_page = next(
            p for p in saved.pages if p.page_number == page.page_number
        )
        updated_slot = updated_page.slots[slot.slot_id]

    crop_url = _file_url(clean_slug, rel_crop, ts_ms)
    return {
        "ok": True,
        "page_number": updated_page.page_number,
        "slot_id": updated_slot.slot_id,
        "panel_id": updated_slot.panel_id,
        "render_id": target_render.render_id,
        "crop_center": list(updated_slot.crop_center),
        "crop_512_path": rel_crop,
        "crop_url": crop_url,
        "slot": updated_slot.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/export/pdf")
def export_pdf(
    request: Request,
    slug: str,
    body: ExportPdfBody | None = Body(default=None),
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    composited_events: list[tuple[int, str]] = []
    page_urls: list[str] = []

    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        if body is not None and body.page_numbers is not None:
            by_num = {p.page_number: p for p in project.pages}
            selected_pages: list[Page] = []
            for pnum in body.page_numbers:
                if pnum not in by_num:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Page {pnum} not found in project {clean_slug!r}",
                    )
                selected_pages.append(by_num[pnum])
        else:
            selected_pages = list(project.pages)

        if not selected_pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot export PDF for a project with 0 pages",
            )

        pdir = store.project_dir(clean_slug)
        rendered_paths: list[Path] = []
        for page in selected_pages:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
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
                )
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Corrupt or unreadable panel image on page {page.page_number}: {exc}",
                ) from exc
            rel_comp = f"pages/{page_out.name}"
            page.composite_path = rel_comp
            rendered_paths.append(page_out)
            url = _file_url(clean_slug, rel_comp, ts_ms)
            page_urls.append(url)
            composited_events.append((page.page_number, url))

        pdf_out = pdir / "exports" / f"{clean_slug}_tankobon.pdf"
        try:
            export_project_pdf(rendered_paths, pdf_out)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to compile PDF from rendered pages: {exc}",
            ) from exc

        rel_pdf = f"exports/{pdf_out.name}"
        project.pdf_path = rel_pdf
        saved = store.save_project(project)

    for pnum, comp_url in composited_events:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": pnum,
                "composite_url": comp_url,
                "updated_at": saved.updated_at,
            },
        )

    pdf_url = _file_url(clean_slug, rel_pdf, ts_ms)
    return {
        "ok": True,
        "slug": clean_slug,
        "page_count": len(rendered_paths),
        "pdf_path": rel_pdf,
        "pdf_url": pdf_url,
        "page_urls": page_urls,
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/export/continuity")
def export_continuity(
    request: Request,
    slug: str,
) -> dict[str, Any]:
    store = request.app.state.project_store

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts_ms = int(time.time() * 1000)
    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        pdir = store.project_dir(clean_slug)
        total_slots, rendered_count = _count_rendered_slots(project, pdir)
        if total_slots == 0 or rendered_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No rendered panels available to build continuity progression sheet",
            )

        out_path = pdir / "exports" / "continuity_progression_sheet.png"
        try:
            build_continuity_progression_sheet(
                project.pages,
                project.title,
                pdir / "panels",
                out_path,
                project_dir=pdir,
                dialogue_font=project.dialogue_font,
                title_font=project.title_font,
            )
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Corrupt or unreadable panel image during continuity export: {exc}",
            ) from exc
        rel_sheet = f"exports/{out_path.name}"
        project.continuity_sheet_path = rel_sheet
        saved = store.save_project(project)

    sheet_url = _file_url(clean_slug, rel_sheet, ts_ms)
    return {
        "ok": True,
        "slug": clean_slug,
        "panel_count": total_slots,
        "rendered_panel_count": rendered_count,
        "continuity_sheet_path": rel_sheet,
        "continuity_sheet_url": sheet_url,
        "project": saved.model_dump(mode="json"),
    }


@router.post("/api/projects/{slug}/slots/{slot_id}/active-render")
def set_slot_active_render(
    request: Request,
    slug: str,
    slot_id: str,
    body: ActiveRenderBody,
) -> dict[str, Any]:
    store = request.app.state.project_store
    sse_bus = request.app.state.sse_bus

    try:
        clean_slug = validate_slug(slug)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    target_render_id = body.render_id.strip()
    if not target_render_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="render_id is required"
        )

    ts_ms = int(time.time() * 1000)
    recomposited = False
    composite_url: str | None = None
    with store.get_lock(clean_slug):
        try:
            project = store.get_project(clean_slug)
            page, slot = store.resolve_slot(
                project, slot_id, page_number=body.page_number
            )
        except ProjectNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except SlotNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        except AmbiguousSlotError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=validation_error_detail(exc),
            ) from exc

        if (slot.locked or slot.approval_state == "approved") and not body.override_locked:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Slot {slot.panel_id or slot.slot_id} is locked/approved; "
                    "pass override_locked=true to switch takes."
                ),
            )

        target_render = next(
            (r for r in slot.renders if r.render_id == target_render_id),
            None,
        )
        if target_render is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Render {target_render_id!r} not found in slot {slot.panel_id or slot.slot_id}",
            )

        slot.active_render_id = target_render.render_id
        pdir = store.project_dir(clean_slug)
        if page.composite_path:
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            try:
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
                )
                rel_comp = f"pages/{page_out.name}"
                page.composite_path = rel_comp
                recomposited = True
                composite_url = _file_url(clean_slug, rel_comp, ts_ms)
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Corrupt or unreadable panel image during take recomposite: {exc}",
                ) from exc

        saved = store.save_project(project)
        saved_page = saved.pages[page.page_number - 1]
        saved_slot = saved_page.slots[slot.slot_id]

    if recomposited and composite_url:
        sse_bus.publish(
            clean_slug,
            "page.composited",
            {
                "page_number": saved_page.page_number,
                "composite_url": composite_url,
                "updated_at": saved.updated_at,
            },
        )

    log_studio_event(
        "slot.active_render_switched",
        projects_dir=store.projects_dir,
        enabled=bool(saved.telemetry_enabled),
        slug=clean_slug,
        page_number=saved_page.page_number,
        slot_id=saved_slot.slot_id,
        render_id=target_render.render_id,
        model=target_render.model,
        seed=target_render.seed,
        recomposited=recomposited,
    )

    return {
        "ok": True,
        "page_number": saved_page.page_number,
        "slot": saved_slot.model_dump(mode="json"),
        "render": target_render.model_dump(mode="json"),
        "recomposited": recomposited,
        "composite_url": composite_url,
        "project": saved.model_dump(mode="json"),
    }

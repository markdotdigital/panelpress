"""Self-contained projects/<slug>/ persistence, locking, traversal guards, and slot resolution."""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from panelpress.models import (
    ActionPlan,
    ActionPlanStatus,
    AutonomyLevel,
    ChatThread,
    ChatTurn,
    CoverMeta,
    Page,
    PagePatchRequest,
    PageSnapshot,
    PlannedAction,
    ProjectPatchRequest,
    ProjectState,
    Slot,
    utc_now_iso,
)
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

SUBDIRS = ("panels", "crops", "masks", "cast", "pages", "exports", "audio")
_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")


class AmbiguousSlotError(ValueError):
    """Raised when a per-page slot_id matches multiple pages without page_number."""


class SlotNotFoundError(KeyError):
    """Raised when a slot_id/panel_id or page_number does not exist."""


class ProjectNotFoundError(FileNotFoundError):
    """Raised when a project directory or project.json does not exist."""


class ProjectExistsError(FileExistsError):
    """Raised when attempting to create a project whose slug already exists."""


class ActionPlanNotFoundError(KeyError):
    """Raised when an action plan_id does not exist on the project."""


class ActionPlanStateError(RuntimeError):
    """Raised when an ActionPlan transition is invalid for its current status."""


class ChatThreadNotFoundError(KeyError):
    """Raised when a chat thread_id does not exist on the project."""


class PendingPlansConflictError(RuntimeError):
    """Raised when clearing/deleting chat turns would orphan pending ActionPlans."""

    def __init__(self, message: str, *, pending_plan_ids: list[str] | None = None) -> None:
        super().__init__(message)
        self.pending_plan_ids = list(pending_plan_ids or ())


def validate_slug(raw_slug: str) -> str:
    """Strictly validate a project slug, rejecting path traversal or illegal chars."""
    if not isinstance(raw_slug, str):
        raise ValueError("Invalid project slug")
    stripped = raw_slug.strip()
    if (
        not stripped
        or stripped in {".", ".."}
        or "/" in stripped
        or "\\" in stripped
        or not _SLUG_RE.fullmatch(stripped)
    ):
        raise ValueError(f"Invalid project slug: {raw_slug!r}")
    return stripped.lower()


def derive_slug(title: str) -> str:
    """Derive a valid lowercase slug from a project title."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", (title or "").strip().lower()).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"comic-{cleaned}" if cleaned else "untitled-comic"
    return validate_slug(cleaned[:80])


def resolve_safe_repo_path(raw_path: str | Path, root: Path) -> Path | None:
    """Resolve `raw_path` strictly inside `root`, rejecting escapes and symlinks out of root."""
    if not raw_path:
        return None
    root_resolved = root.resolve()
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = root_resolved / cand
    try:
        resolved = cand.resolve()
    except Exception:
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


_resolve_safe_repo_path = resolve_safe_repo_path


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write JSON using tempfile in target dir + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _slot_has_art_or_lock(slot: Slot) -> bool:
    return bool(
        slot.renders
        or slot.active_render_id
        or slot.locked
        or slot.approval_state == "approved"
    )


def _build_default_page(
    page_number: int,
    template_id: str,
    scene_header: str = "",
    cover_meta: CoverMeta | None = None,
    project_title: str = "UNTITLED COMIC",
    issue_badge: str = "ISSUE #01",
    existing_panel_ids: set[str] | None = None,
) -> Page:
    canonical_tpl = resolve_template_id(template_id)
    tpl_meta = KOMA_TEMPLATES[canonical_tpl]
    used_ids = set(existing_panel_ids or ())
    slots: dict[str, Slot] = {}
    for sid in tpl_meta["slot_ids"]:
        candidate = f"p{page_number}_{sid}"
        while candidate in used_ids:
            candidate = f"p{page_number}_{sid}_{uuid4().hex[:4]}"
        used_ids.add(candidate)
        slots[sid] = Slot(slot_id=sid, panel_id=candidate)

    resolved_cover_meta = cover_meta
    if tpl_meta.get("is_cover") and resolved_cover_meta is None:
        resolved_cover_meta = CoverMeta(
            cover_title=project_title,
            issue_badge=issue_badge,
        )

    return Page(
        page_number=page_number,
        template_id=canonical_tpl,  # type: ignore[arg-type]
        scene_header=scene_header,
        cover_meta=resolved_cover_meta,
        slots=slots,
    )


class ProjectStore:
    """Thread-safe self-contained file store rooted at `projects_dir`."""

    def __init__(self, projects_dir: str | Path) -> None:
        self.projects_dir = Path(projects_dir)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    def get_lock(self, slug: str) -> threading.RLock:
        clean_slug = validate_slug(slug)
        with self._locks_guard:
            lock = self._locks.get(clean_slug)
            if lock is None:
                lock = threading.RLock()
                self._locks[clean_slug] = lock
            return lock

    def project_dir(self, slug: str) -> Path:
        clean_slug = validate_slug(slug)
        resolved = resolve_safe_repo_path(clean_slug, self.projects_dir)
        if resolved is None:
            raise ValueError(f"Invalid project path for slug: {slug!r}")
        return resolved

    def _project_json_path(self, slug: str) -> Path:
        return self.project_dir(slug) / "project.json"

    def _ensure_subdirs(self, pdir: Path) -> None:
        pdir.mkdir(parents=True, exist_ok=True)
        for sub in SUBDIRS:
            (pdir / sub).mkdir(parents=True, exist_ok=True)

    def _load_unlocked(self, slug: str) -> ProjectState:
        json_path = self._project_json_path(slug)
        if not json_path.exists():
            raise ProjectNotFoundError(f"Project {slug!r} not found")
        with json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return ProjectState.model_validate(raw)

    def _save_unlocked(self, project: ProjectState) -> ProjectState:
        pdir = self.project_dir(project.slug)
        self._ensure_subdirs(pdir)
        project.updated_at = utc_now_iso()
        atomic_write_json(pdir / "project.json", project.model_dump(mode="json"))
        return project

    def list_projects(self) -> list[dict[str, Any]]:
        if not self.projects_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for child in self.projects_dir.iterdir():
            if not child.is_dir():
                continue
            pjson = child / "project.json"
            if not pjson.is_file():
                continue
            try:
                with pjson.open("r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                state = ProjectState.model_validate(raw)
                entries.append(
                    {
                        "slug": state.slug,
                        "title": state.title,
                        "subtitle": state.subtitle,
                        "issue_badge": state.issue_badge,
                        "page_count": len(state.pages),
                        "autonomy_level": state.autonomy_level,
                        "updated_at": state.updated_at,
                        "created_at": state.created_at,
                    }
                )
            except Exception:
                continue
        entries.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return entries

    def create_project(
        self,
        *,
        slug: str | None = None,
        title: str = "UNTITLED COMIC",
        subtitle: str = "",
        issue_badge: str = "ISSUE #01",
        synopsis: str = "",
        autonomy_level: int = 2,
        default_image_engine_id: str | None = "blueprint-local",
        default_writer_engine_id: str | None = None,
        initial_template: str = "escalation_hero_insets",
        page_count: int = 1,
        include_covers: bool = False,
        render_mode: str = "color",
        reading_direction: str = "ltr",
        narrator_voice_description: str = "",
        telemetry_enabled: bool = True,
        dialogue_font: str = "comic_neue",
        sfx_font: str = "luckiest_guy",
        title_font: str = "bangers",
    ) -> ProjectState:
        resolved_image_engine = (
            default_image_engine_id.strip()
            if isinstance(default_image_engine_id, str) and default_image_engine_id.strip()
            else "blueprint-local"
        )
        clean_slug = validate_slug(slug) if slug is not None else derive_slug(title)
        with self.get_lock(clean_slug):
            pdir = self.project_dir(clean_slug)
            if (pdir / "project.json").exists():
                raise ProjectExistsError(f"Project {clean_slug!r} already exists")

            pages: list[Page] = []
            page_num = 1
            if include_covers:
                pages.append(
                    _build_default_page(
                        page_number=page_num,
                        template_id="front_cover_hero",
                        scene_header="FRONT COVER",
                        project_title=title,
                        issue_badge=issue_badge,
                    )
                )
                page_num += 1

            for idx in range(page_count):
                pages.append(
                    _build_default_page(
                        page_number=page_num,
                        template_id=initial_template,
                        scene_header=f"PAGE {idx + 1}",
                        project_title=title,
                        issue_badge=issue_badge,
                    )
                )
                page_num += 1

            if include_covers:
                pages.append(
                    _build_default_page(
                        page_number=page_num,
                        template_id="back_cover_dossier",
                        scene_header="BACK COVER",
                        project_title=title,
                        issue_badge=issue_badge,
                    )
                )

            now = utc_now_iso()
            state = ProjectState(
                slug=clean_slug,
                title=title,
                subtitle=subtitle,
                issue_badge=issue_badge,
                synopsis=synopsis,
                autonomy_level=autonomy_level,  # type: ignore[arg-type]
                default_image_engine_id=resolved_image_engine,
                default_writer_engine_id=default_writer_engine_id,
                render_mode=render_mode,  # type: ignore[arg-type]
                reading_direction=reading_direction,  # type: ignore[arg-type]
                narrator_voice_description=narrator_voice_description,
                telemetry_enabled=telemetry_enabled,
                dialogue_font=dialogue_font,
                sfx_font=sfx_font,
                title_font=title_font,
                pages=pages,
                created_at=now,
                updated_at=now,
            )
            self._ensure_subdirs(pdir)
            return self._save_unlocked(state)

    def get_project(self, slug: str) -> ProjectState:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            return self._load_unlocked(clean_slug)

    def save_project(self, project: ProjectState) -> ProjectState:
        clean_slug = validate_slug(project.slug)
        with self.get_lock(clean_slug):
            return self._save_unlocked(project)

    def patch_project(
        self,
        slug: str,
        patch: ProjectPatchRequest | dict[str, Any],
    ) -> ProjectState:
        clean_slug = validate_slug(slug)
        non_nullable_fields = {
            "title",
            "subtitle",
            "issue_badge",
            "synopsis",
            "autonomy_level",
            "cast",
            "render_mode",
            "reading_direction",
            "narrator_voice_description",
            "telemetry_enabled",
            "dialogue_font",
            "sfx_font",
            "title_font",
        }
        patch_data = (
            patch.model_dump(exclude_unset=True)
            if isinstance(patch, ProjectPatchRequest)
            else dict(patch)
        )
        for field in non_nullable_fields:
            if field in patch_data and patch_data[field] is None:
                raise ValueError(f"Field {field!r} cannot be null")
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            data = project.model_dump(mode="python")
            for field in (
                "title",
                "subtitle",
                "issue_badge",
                "synopsis",
                "autonomy_level",
                "default_image_engine_id",
                "default_writer_engine_id",
                "cast",
                "director_notes",
                "render_mode",
                "reading_direction",
                "narrator_voice_description",
                "telemetry_enabled",
                "dialogue_font",
                "sfx_font",
                "title_font",
            ):
                if field in patch_data:
                    data[field] = patch_data[field]
            if "active_thread_id" in patch_data and patch_data["active_thread_id"] is not None:
                target_tid = str(patch_data["active_thread_id"]).strip()
                threads = data.get("chat_threads") or []
                match_t = next((t for t in threads if t.get("thread_id") == target_tid), None)
                if match_t is None:
                    raise ChatThreadNotFoundError(f"Chat thread {target_tid!r} not found")
                data["active_thread_id"] = target_tid
                data["chat_history"] = list(match_t.get("messages") or [])[-60:]
            updated = ProjectState.model_validate(data)
            return self._save_unlocked(updated)

    def _renumber_pages(self, project: ProjectState) -> None:
        used_panel_ids: set[str] = set()
        # First pass: reserve every panel_id that will NOT be reassigned
        for page in project.pages:
            for sid, slot in page.slots.items():
                if slot.panel_id and (
                    _slot_has_art_or_lock(slot) or slot.panel_id != f"p{page.page_number}_{sid}"
                ):
                    used_panel_ids.add(slot.panel_id)

        for new_idx, page in enumerate(project.pages, start=1):
            old_num = page.page_number
            page.page_number = new_idx
            if old_num != new_idx:
                page.composite_path = None
            for sid, slot in page.slots.items():
                if _slot_has_art_or_lock(slot) and slot.panel_id:
                    continue
                if not slot.panel_id or slot.panel_id == f"p{old_num}_{sid}":
                    candidate = f"p{new_idx}_{sid}"
                    while candidate in used_panel_ids:
                        candidate = f"p{new_idx}_{sid}_{uuid4().hex[:4]}"
                    slot.panel_id = candidate
                    used_panel_ids.add(candidate)
                else:
                    used_panel_ids.add(slot.panel_id)

    def _cleanup_orphaned_page_composites(self, pdir: Path, project: ProjectState) -> None:
        pages_dir = pdir / "pages"
        if not pages_dir.is_dir():
            return
        referenced = {
            rp
            for p in project.pages
            if p.composite_path
            for rp in [resolve_safe_repo_path(p.composite_path, pdir)]
            if rp is not None
        }
        for png in pages_dir.glob("page_*.png"):
            try:
                if png.resolve() not in referenced:
                    png.unlink()
            except OSError:
                pass

    def add_page(
        self,
        slug: str,
        *,
        template_id: str = "escalation_hero_insets",
        scene_header: str = "",
        insert_at: int | None = None,
        cover_meta: CoverMeta | None = None,
    ) -> tuple[Page, ProjectState]:
        clean_slug = validate_slug(slug)
        canonical_tpl = resolve_template_id(template_id)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            used_ids = {
                slot.panel_id
                for p in project.pages
                for slot in p.slots.values()
                if slot.panel_id
            }
            if insert_at is None:
                idx = len(project.pages)
            else:
                idx = max(0, min(insert_at - 1, len(project.pages)))

            new_page = _build_default_page(
                page_number=idx + 1,
                template_id=canonical_tpl,
                scene_header=scene_header,
                cover_meta=cover_meta,
                project_title=project.title,
                issue_badge=project.issue_badge,
                existing_panel_ids=used_ids,
            )
            project.pages.insert(idx, new_page)
            self._renumber_pages(project)
            saved = self._save_unlocked(project)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved.pages[idx], saved

    def clone_page(
        self,
        slug: str,
        page_number: int,
        *,
        insert_at: int | None = None,
        scene_header: str | None = None,
    ) -> tuple[Page, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            if page_number < 1 or page_number > len(project.pages):
                raise ValueError(
                    f"page_number {page_number} out of range (1..{len(project.pages)})"
                )
            source = project.pages[page_number - 1]
            cloned = copy.deepcopy(source)
            cloned.composite_path = None
            cloned.snapshots = []
            if scene_header is not None:
                cloned.scene_header = scene_header
            for slot in cloned.slots.values():
                slot.renders = []
                slot.active_render_id = None
                slot.locked = False
                slot.approval_state = "draft"
                slot.panel_id = ""

            if insert_at is None:
                idx = page_number
            else:
                idx = max(0, min(insert_at - 1, len(project.pages)))

            project.pages.insert(idx, cloned)
            self._renumber_pages(project)
            saved = self._save_unlocked(project)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved.pages[idx], saved

    def _apply_reorder_unlocked(
        self,
        project: ProjectState,
        *,
        new_order: list[int] | None = None,
        page_number: int | None = None,
        insert_at: int | None = None,
    ) -> None:
        n = len(project.pages)
        if new_order is not None:
            if len(new_order) != n or set(new_order) != set(range(1, n + 1)):
                raise ValueError(
                    f"new_order must be a permutation of 1..{n}, got {new_order}"
                )
            project.pages = [project.pages[pos - 1] for pos in new_order]
        elif page_number is not None and insert_at is not None:
            if page_number < 1 or page_number > n:
                raise ValueError(f"page_number {page_number} out of range (1..{n})")
            if insert_at < 1:
                raise ValueError(f"insert_at must be >= 1, got {insert_at}")
            target_idx = max(0, min(insert_at - 1, n - 1))
            moved = project.pages.pop(page_number - 1)
            project.pages.insert(target_idx, moved)
        else:
            raise ValueError("Provide either new_order or (page_number, insert_at)")

        self._renumber_pages(project)

    def reorder_pages(
        self,
        slug: str,
        *,
        new_order: list[int] | None = None,
        page_number: int | None = None,
        insert_at: int | None = None,
    ) -> ProjectState:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            self._apply_reorder_unlocked(
                project,
                new_order=new_order,
                page_number=page_number,
                insert_at=insert_at,
            )
            saved = self._save_unlocked(project)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved

    def delete_page(self, slug: str, page_number: int | None) -> ProjectState:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            if len(project.pages) <= 1:
                raise ValueError("Cannot delete the last remaining page")
            if page_number is None or page_number < 1 or page_number > len(project.pages):
                raise ValueError(
                    f"Explicit in-range page_number (1..{len(project.pages)}) is required, got {page_number!r}"
                )
            project.pages.pop(page_number - 1)
            self._renumber_pages(project)
            saved = self._save_unlocked(project)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved

    def _record_page_snapshot_unlocked(
        self,
        project: ProjectState,
        page_number: int,
        *,
        reason: Literal[
            "template_switch", "manual", "slot_batch_edit", "showrunner_apply"
        ] = "showrunner_apply",
    ) -> PageSnapshot:
        if page_number < 1 or page_number > len(project.pages):
            raise SlotNotFoundError(f"Page {page_number} not found")
        page = project.pages[page_number - 1]
        snap = PageSnapshot(
            reason=reason,
            template_id=page.template_id,
            scene_header=page.scene_header,
            cover_meta=copy.deepcopy(page.cover_meta),
            slots=copy.deepcopy(page.slots),
        )
        page.snapshots = (page.snapshots + [snap])[-20:]
        return snap

    def record_page_snapshot(
        self,
        slug: str,
        page_number: int,
        *,
        reason: Literal[
            "template_switch", "manual", "slot_batch_edit", "showrunner_apply"
        ] = "showrunner_apply",
    ) -> tuple[PageSnapshot, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            snap = self._record_page_snapshot_unlocked(
                project, page_number, reason=reason
            )
            saved = self._save_unlocked(project)
            return snap, saved

    def _apply_template_switch_unlocked(
        self,
        project: ProjectState,
        page_number: int,
        new_tpl: str,
    ) -> Page:
        if page_number < 1 or page_number > len(project.pages):
            raise ValueError(
                f"page_number {page_number} out of range (1..{len(project.pages)})"
            )
        page = project.pages[page_number - 1]

        # Record pre-mutation snapshot
        self._record_page_snapshot_unlocked(
            project, page_number, reason="template_switch"
        )

        used_ids = {
            slot.panel_id
            for p in project.pages
            for slot in p.slots.values()
            if slot.panel_id
        }

        tpl_meta = KOMA_TEMPLATES[new_tpl]
        new_slots: dict[str, Slot] = {}
        for sid in tpl_meta["slot_ids"]:
            if sid in page.slots:
                new_slots[sid] = page.slots[sid]
            else:
                candidate = f"p{page.page_number}_{sid}"
                while candidate in used_ids:
                    candidate = f"p{page.page_number}_{sid}_{uuid4().hex[:4]}"
                used_ids.add(candidate)
                new_slots[sid] = Slot(slot_id=sid, panel_id=candidate)

        page.template_id = new_tpl  # type: ignore[assignment]
        page.slots = new_slots
        page.composite_path = None
        if tpl_meta.get("is_cover") and page.cover_meta is None:
            page.cover_meta = CoverMeta(
                cover_title=project.title,
                issue_badge=project.issue_badge,
            )
        return page

    def switch_page_template(
        self,
        slug: str,
        page_number: int,
        template_id: str,
    ) -> tuple[Page, ProjectState]:
        clean_slug = validate_slug(slug)
        new_tpl = resolve_template_id(template_id)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            self._apply_template_switch_unlocked(project, page_number, new_tpl)
            saved = self._save_unlocked(project)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved.pages[page_number - 1], saved

    def patch_page(
        self,
        slug: str,
        page_number: int,
        patch: PagePatchRequest | dict[str, Any],
    ) -> tuple[Page, ProjectState]:
        clean_slug = validate_slug(slug)
        patch_data = (
            patch.model_dump(exclude_none=True)
            if isinstance(patch, PagePatchRequest)
            else {k: v for k, v in patch.items() if v is not None}
        )
        with self.get_lock(clean_slug):
            original = self._load_unlocked(clean_slug)
            if page_number < 1 or page_number > len(original.pages):
                raise SlotNotFoundError(f"Page {page_number} not found")

            working = original.model_copy(deep=True)
            target_page = working.pages[page_number - 1]

            if "template_id" in patch_data:
                new_tpl = resolve_template_id(str(patch_data["template_id"]))
                self._apply_template_switch_unlocked(working, page_number, new_tpl)
                target_page = working.pages[page_number - 1]

            if "scene_header" in patch_data:
                target_page.scene_header = str(patch_data["scene_header"])

            if "cover_meta" in patch_data:
                raw_cm = patch_data["cover_meta"]
                base_cm = (
                    target_page.cover_meta.model_dump()
                    if target_page.cover_meta
                    else CoverMeta().model_dump()
                )
                if isinstance(raw_cm, CoverMeta):
                    raw_cm = raw_cm.model_dump()
                elif not isinstance(raw_cm, dict):
                    raise ValueError("cover_meta must be an object")
                base_cm.update(raw_cm)
                target_page.cover_meta = CoverMeta.model_validate(base_cm)

            if "slots" in patch_data:
                if not isinstance(patch_data["slots"], dict):
                    raise ValueError("slots must be a mapping of slot_id -> patch dict")
                for sid, slot_patch in patch_data["slots"].items():
                    if sid not in target_page.slots:
                        raise SlotNotFoundError(f"Slot {sid!r} not found on page {page_number}")
                    if not isinstance(slot_patch, dict):
                        raise ValueError(f"Slot patch for {sid!r} must be an object")
                    cur = target_page.slots[sid].model_dump(mode="python")
                    for k, v in slot_patch.items():
                        if k in {"slot_id", "panel_id"}:
                            continue
                        cur[k] = v
                    target_page.slots[sid] = Slot.model_validate(cur)

            if "new_order" in patch_data and "move_to" in patch_data:
                raise ValueError("Provide either new_order or move_to, not both")

            if "new_order" in patch_data:
                self._apply_reorder_unlocked(working, new_order=patch_data["new_order"])
            elif "move_to" in patch_data:
                move_to = int(patch_data["move_to"])
                self._apply_reorder_unlocked(
                    working, page_number=page_number, insert_at=move_to
                )

            target_idx = next(i for i, p in enumerate(working.pages) if p is target_page)
            validated = ProjectState.model_validate(working.model_dump(mode="python"))
            saved = self._save_unlocked(validated)
            self._cleanup_orphaned_page_composites(self.project_dir(clean_slug), saved)
            return saved.pages[target_idx], saved

    def resolve_slot(
        self,
        project_or_slug: ProjectState | str,
        slot_id_or_panel_id: str,
        page_number: int | None = None,
    ) -> tuple[Page, Slot]:
        project = (
            project_or_slug
            if isinstance(project_or_slug, ProjectState)
            else self.get_project(project_or_slug)
        )
        if page_number is not None:
            page = next((p for p in project.pages if p.page_number == page_number), None)
            if page is None:
                raise SlotNotFoundError(f"Page {page_number} not found")
            slot = page.slots.get(slot_id_or_panel_id)
            if slot is None:
                slot = next(
                    (s for s in page.slots.values() if s.panel_id == slot_id_or_panel_id),
                    None,
                )
            if slot is None:
                raise SlotNotFoundError(
                    f"Slot {slot_id_or_panel_id!r} not found on page {page_number}"
                )
            return page, slot

        # Pass 1: globally unique panel_id lookup
        for page in project.pages:
            for slot in page.slots.values():
                if slot.panel_id == slot_id_or_panel_id:
                    return page, slot

        # Pass 2: slot_id lookup across all pages
        matches = [
            (page, page.slots[slot_id_or_panel_id])
            for page in project.pages
            if slot_id_or_panel_id in page.slots
        ]
        if not matches:
            raise SlotNotFoundError(f"Slot {slot_id_or_panel_id!r} not found")
        if len(matches) > 1:
            raise AmbiguousSlotError(
                f"Slot {slot_id_or_panel_id!r} is ambiguous across {len(matches)} pages; "
                "pass 'page_number' or use unique 'panel_id'."
            )
        return matches[0]

    def toggle_slot_lock(
        self,
        slug: str,
        slot_id_or_panel_id: str,
        *,
        page_number: int | None = None,
        locked: bool | None = None,
        approval_state: str | None = None,
    ) -> tuple[Page, Slot, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            page, slot = self.resolve_slot(
                project, slot_id_or_panel_id, page_number=page_number
            )
            if locked is not None:
                slot.locked = locked
                if approval_state is None:
                    slot.approval_state = "approved" if locked else "draft"
            if approval_state is not None:
                slot.approval_state = approval_state  # type: ignore[assignment]
                if locked is None:
                    slot.locked = approval_state == "approved"
            if locked is None and approval_state is None:
                new_locked = not slot.locked
                slot.locked = new_locked
                slot.approval_state = "approved" if new_locked else "draft"

            saved = self._save_unlocked(project)
            updated_page = next(p for p in saved.pages if p.page_number == page.page_number)
            updated_slot = updated_page.slots[slot.slot_id]
            return updated_page, updated_slot, saved

    # ------------------------------------------------------------------
    # ActionPlan Persistence Helpers
    # ------------------------------------------------------------------

    def list_action_plans(self, slug: str) -> list[ActionPlan]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            return list(project.action_plans)

    def get_action_plan(self, slug: str, plan_id: str) -> ActionPlan:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            for plan in project.action_plans:
                if plan.plan_id == plan_id:
                    return plan
            raise ActionPlanNotFoundError(f"ActionPlan {plan_id!r} not found")

    def save_action_plan(
        self, slug: str, plan: ActionPlan | dict[str, Any]
    ) -> tuple[ActionPlan, ProjectState]:
        clean_slug = validate_slug(slug)
        validated = ActionPlan.model_validate(plan)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            replaced = False
            next_plans: list[ActionPlan] = []
            for existing in project.action_plans:
                if existing.plan_id == validated.plan_id:
                    next_plans.append(validated)
                    replaced = True
                else:
                    next_plans.append(existing)
            if not replaced:
                next_plans.append(validated)
            project.action_plans = next_plans[-40:]
            saved = self._save_unlocked(project)
            stored = next(
                (p for p in saved.action_plans if p.plan_id == validated.plan_id),
                validated,
            )
            return stored, saved

    def update_action_plan_status(
        self,
        slug: str,
        plan_id: str,
        status: ActionPlanStatus,
        *,
        allowed_from: Collection[ActionPlanStatus] | None = None,
        actions: list[PlannedAction] | None = None,
        summary: str | None = None,
        requires_approval: bool | None = None,
        approval_reasons: list[str] | None = None,
    ) -> tuple[ActionPlan, ProjectState]:
        clean_slug = validate_slug(slug)
        allowed_set = set(allowed_from) if allowed_from is not None else None
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            target_idx = next(
                (i for i, p in enumerate(project.action_plans) if p.plan_id == plan_id),
                None,
            )
            if target_idx is None:
                raise ActionPlanNotFoundError(f"ActionPlan {plan_id!r} not found")
            current = project.action_plans[target_idx]
            if allowed_set is not None and current.status not in allowed_set:
                raise ActionPlanStateError(
                    f"ActionPlan {plan_id!r} is in status {current.status!r}, "
                    f"expected one of {sorted(allowed_set)}"
                )
            patch: dict[str, Any] = {"status": status}
            if actions is not None:
                patch["actions"] = actions
            if summary is not None:
                patch["summary"] = summary
            if requires_approval is not None:
                patch["requires_approval"] = requires_approval
            if approval_reasons is not None:
                patch["approval_reasons"] = approval_reasons
            updated = current.model_copy(update=patch)
            validated = ActionPlan.model_validate(updated.model_dump(mode="python"))
            project.action_plans[target_idx] = validated
            saved = self._save_unlocked(project)
            stored = next(
                (p for p in saved.action_plans if p.plan_id == validated.plan_id),
                validated,
            )
            return stored, saved

    # ------------------------------------------------------------------
    # Director Chat Thread & History Management Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_pending_plan_ids_for_turns(
        project: ProjectState,
        turns: list[ChatTurn],
        *,
        include_unlinked_if_last_thread: bool = False,
    ) -> list[str]:
        turn_plan_ids = {t.plan_id for t in turns if t.plan_id}
        pending_ids: list[str] = []
        for plan in project.action_plans:
            if plan.status not in {"proposed", "approved"}:
                continue
            if plan.plan_id in turn_plan_ids or (
                include_unlinked_if_last_thread and len(project.chat_threads) <= 1
            ):
                pending_ids.append(plan.plan_id)
        return pending_ids

    def create_chat_thread(
        self,
        slug: str,
        *,
        title: str = "New Thread",
        switch: bool = True,
    ) -> tuple[ChatThread, ProjectState]:
        clean_slug = validate_slug(slug)
        new_thread = ChatThread(title=title)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            threads = list(project.chat_threads)
            threads.append(new_thread)
            if len(threads) > 30:
                threads = threads[-30:]
                if not any(t.thread_id == new_thread.thread_id for t in threads):
                    threads[-1] = new_thread
            project.chat_threads = threads
            if switch:
                project.active_thread_id = new_thread.thread_id
                project.chat_history = []
            saved = self._save_unlocked(project)
            stored = next(
                (t for t in saved.chat_threads if t.thread_id == new_thread.thread_id),
                new_thread,
            )
            return stored, saved

    def update_chat_thread(
        self,
        slug: str,
        thread_id: str,
        *,
        title: str | None = None,
        activate: bool | None = None,
    ) -> tuple[ChatThread, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            target = next((t for t in project.chat_threads if t.thread_id == thread_id), None)
            if target is None:
                raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
            if title is not None:
                cleaned = title.strip()
                if not cleaned:
                    raise ValueError("Thread title cannot be empty")
                target.title = cleaned[:120]
                target.updated_at = utc_now_iso()
            if activate:
                project.active_thread_id = target.thread_id
                project.chat_history = list(target.messages)[-60:]
            saved = self._save_unlocked(project)
            stored = next(
                (t for t in saved.chat_threads if t.thread_id == thread_id),
                target,
            )
            return stored, saved

    def delete_chat_thread(
        self,
        slug: str,
        thread_id: str,
        *,
        expire_pending_plans: bool = True,
    ) -> ProjectState:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            idx = next(
                (i for i, t in enumerate(project.chat_threads) if t.thread_id == thread_id),
                None,
            )
            if idx is None:
                raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
            target = project.chat_threads[idx]
            pending_ids = self._find_pending_plan_ids_for_turns(
                project,
                target.messages,
                include_unlinked_if_last_thread=(len(project.chat_threads) <= 1),
            )
            if pending_ids and not expire_pending_plans:
                raise PendingPlansConflictError(
                    f"Thread {thread_id!r} has {len(pending_ids)} pending ActionPlan(s)",
                    pending_plan_ids=pending_ids,
                )
            for plan in project.action_plans:
                if plan.plan_id in pending_ids:
                    plan.status = "expired"
            remaining = [t for t in project.chat_threads if t.thread_id != thread_id]
            if not remaining:
                fresh_main = ChatThread(thread_id="thr_main", title="Main", messages=[])
                remaining = [fresh_main]
            project.chat_threads = remaining
            if project.active_thread_id == thread_id or not any(
                t.thread_id == project.active_thread_id for t in remaining
            ):
                project.active_thread_id = remaining[0].thread_id
            active = next(
                (t for t in remaining if t.thread_id == project.active_thread_id),
                remaining[0],
            )
            project.chat_history = list(active.messages)[-60:]
            return self._save_unlocked(project)

    def clear_chat_thread(
        self,
        slug: str,
        *,
        thread_id: str | None = None,
        turn_id: str | None = None,
        expire_pending_plans: bool = True,
    ) -> tuple[dict[str, Any], ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            target_id = thread_id or project.active_thread_id
            target = next(
                (t for t in project.chat_threads if t.thread_id == target_id),
                None,
            )
            if target is None:
                raise ChatThreadNotFoundError(f"Chat thread {target_id!r} not found")

            if turn_id is not None:
                turn_idx = next(
                    (i for i, m in enumerate(target.messages) if m.turn_id == turn_id),
                    None,
                )
                if turn_idx is None:
                    raise KeyError(f"Chat turn {turn_id!r} not found in thread {target.thread_id!r}")
                removed_turns = list(target.messages[turn_idx:])
                kept_turns = list(target.messages[:turn_idx])
                pending_ids = self._find_pending_plan_ids_for_turns(
                    project, removed_turns, include_unlinked_if_last_thread=False
                )
            else:
                removed_turns = list(target.messages)
                kept_turns = []
                pending_ids = self._find_pending_plan_ids_for_turns(
                    project,
                    removed_turns,
                    include_unlinked_if_last_thread=(target.thread_id == project.active_thread_id),
                )

            if pending_ids and not expire_pending_plans:
                raise PendingPlansConflictError(
                    f"Clearing thread {target.thread_id!r} would orphan {len(pending_ids)} pending ActionPlan(s)",
                    pending_plan_ids=pending_ids,
                )

            for plan in project.action_plans:
                if plan.plan_id in pending_ids:
                    plan.status = "expired"

            target.messages = kept_turns
            target.updated_at = utc_now_iso()
            if target.thread_id == project.active_thread_id:
                project.chat_history = list(kept_turns)[-60:]
            saved = self._save_unlocked(project)
            return (
                {
                    "ok": True,
                    "thread_id": target.thread_id,
                    "cleared_turns": len(removed_turns),
                    "expired_plan_ids": pending_ids,
                    "remaining_turns": len(kept_turns),
                },
                saved,
            )

    def append_chat_turns(
        self,
        slug: str,
        turns: list[ChatTurn],
        *,
        thread_id: str | None = None,
        autonomy_level: AutonomyLevel | None = None,
        action_plan: ActionPlan | None = None,
    ) -> ProjectState:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            if autonomy_level is not None:
                project.autonomy_level = autonomy_level
            target_id = thread_id or project.active_thread_id
            target = next(
                (t for t in project.chat_threads if t.thread_id == target_id),
                None,
            )
            if target is None:
                if thread_id is not None:
                    raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
                target = project.chat_threads[0]
            target.messages = (list(target.messages) + list(turns))[-60:]
            target.updated_at = utc_now_iso()
            if target.thread_id == project.active_thread_id:
                project.chat_history = list(target.messages)[-60:]
            if action_plan is not None:
                project.action_plans = (list(project.action_plans) + [action_plan])[-40:]
            return self._save_unlocked(project)

"""Self-contained projects/<slug>/ persistence, locking, traversal guards, and slot resolution."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from panelpress.models import (
    _ENGINE_ID_RE,
    ActionPlan,
    ActionPlanStatus,
    AuthorsNoteConfig,
    AutonomyLevel,
    CastMember,
    CastMemberUpsertRequest,
    ChatThread,
    ChatTurn,
    ChatTurnSwipe,
    CloneNextChapterRequest,
    ContinuityState,
    CoverMeta,
    LocationProfile,
    Page,
    PageChromeConfig,
    PagePatchRequest,
    PageSnapshot,
    PlannedAction,
    ProjectPatchRequest,
    ProjectState,
    Slot,
    WritingPacingMode,
    utc_now_iso,
)
from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

SUBDIRS = ("panels", "crops", "masks", "cast", "locations", "pages", "exports", "audio")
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


class SwipeNotAllowedError(ValueError):
    """Raised when swiping/rerolling a chat turn is rejected (e.g. not latest or plan already applied)."""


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
    cover_accent_color: str | None = None,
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
        cover_kwargs: dict[str, Any] = {
            "cover_title": project_title,
            "issue_badge": issue_badge,
        }
        if cover_accent_color:
            cover_kwargs["accent_color"] = cover_accent_color
        resolved_cover_meta = CoverMeta(**cover_kwargs)

    return Page(
        page_number=page_number,
        template_id=canonical_tpl,  # type: ignore[arg-type]
        scene_header=scene_header,
        cover_meta=resolved_cover_meta,
        slots=slots,
    )


def _extract_page_chrome_patch(raw_pc: PageChromeConfig | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_pc, PageChromeConfig):
        return raw_pc.model_dump(exclude_unset=True)
    if isinstance(raw_pc, dict):
        return dict(raw_pc)
    raise ValueError("page_chrome must be an object")


def _build_fresh_pages(
    *,
    page_count: int,
    include_covers: bool,
    initial_template: str,
    project_title: str,
    issue_badge: str,
    cover_accent_color: str | None = None,
) -> list[Page]:
    pages: list[Page] = []
    page_num = 1
    if include_covers:
        pages.append(
            _build_default_page(
                page_number=page_num,
                template_id="front_cover_hero",
                scene_header="FRONT COVER",
                project_title=project_title,
                issue_badge=issue_badge,
                cover_accent_color=cover_accent_color,
            )
        )
        page_num += 1

    for idx in range(page_count):
        pages.append(
            _build_default_page(
                page_number=page_num,
                template_id=initial_template,
                scene_header=f"PAGE {idx + 1}",
                project_title=project_title,
                issue_badge=issue_badge,
                cover_accent_color=cover_accent_color,
            )
        )
        page_num += 1

    if include_covers:
        pages.append(
            _build_default_page(
                page_number=page_num,
                template_id="back_cover_dossier",
                scene_header="BACK COVER",
                project_title=project_title,
                issue_badge=issue_badge,
                cover_accent_color=cover_accent_color,
            )
        )
    return pages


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
        writing_pacing: WritingPacingMode = "co_write",
        default_image_engine_id: str | None = "blueprint-local",
        default_writer_engine_id: str | None = None,
        default_tts_engine_id: str | None = None,
        cast_sheet_engine_id: str | None = None,
        cast_sheet_model: str | None = None,
        initial_template: str = "escalation_hero_insets",
        page_count: int = 1,
        include_covers: bool = False,
        render_mode: str | None = None,
        reading_direction: str | None = None,
        narrator_voice_description: str = "",
        telemetry_enabled: bool = True,
        dialogue_font: str | None = None,
        sfx_font: str | None = None,
        title_font: str | None = None,
        style_preset: str | None = None,
        page_chrome: PageChromeConfig | dict[str, Any] | None = None,
        tone_harmonization: bool = True,
        explicit_fields: Collection[str] | None = None,
    ) -> ProjectState:
        resolved_image_engine = (
            default_image_engine_id.strip()
            if isinstance(default_image_engine_id, str) and default_image_engine_id.strip()
            else "blueprint-local"
        )
        explicit_set = set(explicit_fields) if explicit_fields is not None else None
        from panelpress.style_presets import resolve_style_preset

        preset = resolve_style_preset(style_preset)
        if preset is not None:
            resolved_style_preset: str | None = str(preset["id"])
        elif isinstance(style_preset, str) and style_preset.strip():
            resolved_style_preset = style_preset.strip()
        else:
            resolved_style_preset = None

        def _pick_preset_field(
            name: str, val: str | None, factory_default: str
        ) -> str:
            is_explicit = (
                (val is not None)
                if explicit_set is None
                else (name in explicit_set and val is not None)
            )
            if is_explicit and val is not None:
                return val
            if preset is not None and preset.get(name):
                return str(preset[name])
            return factory_default

        resolved_render_mode = _pick_preset_field("render_mode", render_mode, "color")
        resolved_reading_direction = _pick_preset_field(
            "reading_direction", reading_direction, "ltr"
        )
        resolved_dialogue_font = _pick_preset_field(
            "dialogue_font", dialogue_font, "comic_neue"
        )
        resolved_sfx_font = _pick_preset_field("sfx_font", sfx_font, "luckiest_guy")
        resolved_title_font = _pick_preset_field("title_font", title_font, "bangers")

        base_chrome = (
            dict(preset["page_chrome"])
            if preset is not None and isinstance(preset.get("page_chrome"), dict)
            else PageChromeConfig().model_dump()
        )
        if page_chrome is not None and (
            explicit_set is None or "page_chrome" in explicit_set
        ):
            base_chrome.update(_extract_page_chrome_patch(page_chrome))
        resolved_page_chrome = PageChromeConfig.model_validate(base_chrome)

        clean_slug = validate_slug(slug) if slug is not None else derive_slug(title)
        with self.get_lock(clean_slug):
            pdir = self.project_dir(clean_slug)
            if (pdir / "project.json").exists():
                raise ProjectExistsError(f"Project {clean_slug!r} already exists")

            pages = _build_fresh_pages(
                page_count=page_count,
                include_covers=include_covers,
                initial_template=initial_template,
                project_title=title,
                issue_badge=issue_badge,
                cover_accent_color=resolved_page_chrome.header_accent_color,
            )

            now = utc_now_iso()
            resolved_cast_sheet_engine = (
                cast_sheet_engine_id.strip()
                if isinstance(cast_sheet_engine_id, str) and cast_sheet_engine_id.strip()
                else None
            )
            resolved_cast_sheet_model = (
                cast_sheet_model.strip()
                if isinstance(cast_sheet_model, str) and cast_sheet_model.strip()
                else None
            )
            state = ProjectState(
                slug=clean_slug,
                title=title,
                subtitle=subtitle,
                issue_badge=issue_badge,
                synopsis=synopsis,
                autonomy_level=autonomy_level,  # type: ignore[arg-type]
                writing_pacing=writing_pacing or "co_write",
                default_image_engine_id=resolved_image_engine,
                default_writer_engine_id=default_writer_engine_id,
                default_tts_engine_id=default_tts_engine_id,
                cast_sheet_engine_id=resolved_cast_sheet_engine,
                cast_sheet_model=resolved_cast_sheet_model,
                render_mode=resolved_render_mode,  # type: ignore[arg-type]
                reading_direction=resolved_reading_direction,  # type: ignore[arg-type]
                narrator_voice_description=narrator_voice_description,
                telemetry_enabled=telemetry_enabled,
                dialogue_font=resolved_dialogue_font,
                sfx_font=resolved_sfx_font,
                title_font=resolved_title_font,
                style_preset=resolved_style_preset,
                page_chrome=resolved_page_chrome,
                tone_harmonization=bool(tone_harmonization),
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

    def delete_project(self, slug: str) -> str:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            pdir = self.project_dir(clean_slug)
            if not (pdir / "project.json").is_file():
                raise ProjectNotFoundError(f"Project {clean_slug!r} not found")
            shutil.rmtree(pdir)
        return clean_slug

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
            "writing_pacing",
            "cast",
            "worldbook",
            "worldbook_max_chars",
            "authors_note",
            "suggest_story_options",
            "render_mode",
            "reading_direction",
            "narrator_voice_description",
            "telemetry_enabled",
            "dialogue_font",
            "sfx_font",
            "title_font",
            "page_chrome",
            "tone_harmonization",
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

            preset: dict[str, Any] | None = None
            if "style_preset" in patch_data:
                raw_preset = patch_data["style_preset"]
                if raw_preset is None or (isinstance(raw_preset, str) and not raw_preset.strip()):
                    data["style_preset"] = None
                else:
                    from panelpress.style_presets import resolve_style_preset

                    preset = resolve_style_preset(str(raw_preset))
                    if preset is not None:
                        data["style_preset"] = str(preset["id"])
                        for preset_field in (
                            "dialogue_font",
                            "sfx_font",
                            "title_font",
                            "render_mode",
                            "reading_direction",
                        ):
                            if preset_field not in patch_data and preset.get(preset_field):
                                data[preset_field] = preset[preset_field]
                    else:
                        data["style_preset"] = str(raw_preset).strip()

            for field in (
                "title",
                "subtitle",
                "issue_badge",
                "synopsis",
                "autonomy_level",
                "writing_pacing",
                "default_image_engine_id",
                "default_writer_engine_id",
                "default_tts_engine_id",
                "default_music_theme",
                "cast_sheet_engine_id",
                "cast_sheet_model",
                "cast",
                "director_notes",
                "worldbook",
                "worldbook_max_chars",
                "suggest_story_options",
                "render_mode",
                "reading_direction",
                "narrator_voice_description",
                "telemetry_enabled",
                "dialogue_font",
                "sfx_font",
                "title_font",
                "tone_harmonization",
            ):
                if field in patch_data:
                    data[field] = patch_data[field]

            if "authors_note" in patch_data:
                data["authors_note"] = AuthorsNoteConfig.model_validate(
                    patch_data["authors_note"]
                ).model_dump()

            if preset is not None or "page_chrome" in patch_data:
                if preset is not None and isinstance(preset.get("page_chrome"), dict):
                    base_chrome = dict(preset["page_chrome"])
                else:
                    raw_existing = data.get("page_chrome")
                    base_chrome = (
                        dict(raw_existing)
                        if isinstance(raw_existing, dict)
                        else PageChromeConfig().model_dump()
                    )
                if "page_chrome" in patch_data:
                    base_chrome.update(_extract_page_chrome_patch(patch_data["page_chrome"]))
                data["page_chrome"] = PageChromeConfig.model_validate(base_chrome).model_dump()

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

    def upsert_cast_member(
        self,
        slug: str,
        profile_id: str,
        patch: CastMemberUpsertRequest | dict[str, Any],
    ) -> tuple[CastMember, ProjectState]:
        clean_slug = validate_slug(slug)
        if not isinstance(profile_id, str) or not _ENGINE_ID_RE.fullmatch(profile_id):
            raise ValueError(f"Invalid cast id {profile_id!r}")

        nullable_fields = frozenset(
            {
                "lora_name",
                "voice_ref_audio_path",
                "voice_engine_id",
                "sheet_engine_id",
                "sheet_model",
            }
        )
        non_nullable_fields = frozenset(
            {
                "name",
                "canonical_hair_lock",
                "palette_locks",
                "negative_hair_bans",
                "default_wardrobe",
                "accessories",
                "voice_description",
                "voice_id",
                "voice_speed",
                "voice_exaggeration",
                "voice_cfg_weight",
                "voice_ref_text",
                "archetype",
                "personality",
                "speech_style",
                "cadence",
                "subtext_avoidance",
                "verbal_habits",
                "never_says",
                "sample_lines",
                "relationships",
                "lora_strength",
                "art_style",
                "sheet_layout",
                "sheet_pose",
                "sheet_notes",
                "wardrobe_states",
            }
        )
        allowed_fields = nullable_fields | non_nullable_fields

        if isinstance(patch, CastMemberUpsertRequest):
            patch_data = patch.model_dump(exclude_unset=True)
        elif isinstance(patch, dict):
            patch_data = dict(patch)
        else:
            raise ValueError("Cast member payload must be an object")

        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            existing = project.cast.get(profile_id)

            for field in non_nullable_fields:
                if field in patch_data and patch_data[field] is None:
                    raise ValueError(f"Field {field!r} cannot be null")

            if existing is None:
                raw_name = patch_data.get("name")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    raise ValueError("name is required when creating a cast member")
                base: dict[str, Any] = {"id": profile_id}
            else:
                if "name" in patch_data and (
                    not isinstance(patch_data["name"], str) or not patch_data["name"].strip()
                ):
                    raise ValueError("Field 'name' cannot be empty")
                base = existing.model_dump(mode="python")
                base["id"] = profile_id

            for field in allowed_fields:
                if field in patch_data:
                    base[field] = patch_data[field]

            member = CastMember.model_validate(base)
            project.cast[profile_id] = member
            saved = self._save_unlocked(project)
            return saved.cast[profile_id], saved

    def _auto_next_chapter_slug(
        self, source_slug: str, start_chapter: int
    ) -> str:
        base = re.sub(r"-ch\d+$", "", source_slug).strip("-_") or source_slug
        chapter_num = max(2, start_chapter)
        while True:
            suffix = f"-ch{chapter_num}"
            max_base_len = max(1, 80 - len(suffix))
            trimmed_base = base[:max_base_len].rstrip("-_") or base[:max_base_len]
            candidate = validate_slug(f"{trimmed_base}{suffix}")
            if not (self.project_dir(candidate) / "project.json").exists():
                return candidate
            chapter_num += 1

    @staticmethod
    def _copy_safe_asset(
        raw_path: str,
        *,
        src_dir: Path,
        dst_dir: Path,
        target_subdir: Literal["cast", "locations"],
        copied_by_src: dict[Path, str],
    ) -> str | None:
        raw = str(raw_path or "").strip()
        if not raw:
            return None
        resolved_src = resolve_safe_repo_path(raw, src_dir)
        if resolved_src is None or not resolved_src.is_file():
            return None
        if resolved_src in copied_by_src:
            return copied_by_src[resolved_src]

        src_root = src_dir.resolve()
        rel_src = resolved_src.relative_to(src_root)
        if rel_src.parts and rel_src.parts[0] == target_subdir:
            rel_dst = Path(*rel_src.parts)
        else:
            rel_dst = Path(target_subdir) / resolved_src.name

        dst_candidate = resolve_safe_repo_path(rel_dst, dst_dir)
        if dst_candidate is None:
            return None
        if dst_candidate.exists():
            stem = dst_candidate.stem
            suffix = dst_candidate.suffix
            idx = 2
            while dst_candidate.exists():
                alt_rel = rel_dst.with_name(f"{stem}_{idx}{suffix}")
                alt_resolved = resolve_safe_repo_path(alt_rel, dst_dir)
                if alt_resolved is None:
                    return None
                dst_candidate = alt_resolved
                rel_dst = alt_rel
                idx += 1

        dst_candidate.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved_src, dst_candidate)
        rebased = rel_dst.as_posix()
        copied_by_src[resolved_src] = rebased
        return rebased

    def clone_next_chapter(
        self,
        source_slug: str,
        req: CloneNextChapterRequest | dict[str, Any] | None = None,
    ) -> ProjectState:
        clean_source_slug = validate_slug(source_slug)
        if req is None:
            parsed_req = CloneNextChapterRequest()
        elif isinstance(req, CloneNextChapterRequest):
            parsed_req = req
        else:
            parsed_req = CloneNextChapterRequest.model_validate(req)

        explicit_slug_raw = (parsed_req.new_slug or "").strip()
        explicit_target_slug = (
            validate_slug(explicit_slug_raw) if explicit_slug_raw else None
        )

        with self.get_lock(clean_source_slug):
            source_preview = self._load_unlocked(clean_source_slug)
            next_chapter_preview = source_preview.series_chapter_number + 1

        while True:
            target_slug = (
                explicit_target_slug
                if explicit_target_slug is not None
                else self._auto_next_chapter_slug(
                    clean_source_slug, next_chapter_preview
                )
            )
            if target_slug == clean_source_slug:
                raise ProjectExistsError(f"Project {target_slug!r} already exists")

            lock_order = sorted({clean_source_slug, target_slug})
            with self.get_lock(lock_order[0]), self.get_lock(lock_order[1]):
                source = self._load_unlocked(clean_source_slug)
                src_dir = self.project_dir(clean_source_slug)
                dst_dir = self.project_dir(target_slug)
                if (dst_dir / "project.json").exists():
                    if explicit_target_slug is not None:
                        raise ProjectExistsError(
                            f"Project {target_slug!r} already exists"
                        )
                    next_chapter_preview = source.series_chapter_number + 1
                    continue

                dst_existed_before = dst_dir.exists()
                next_chapter_num = source.series_chapter_number + 1
                new_title = (
                    parsed_req.title.strip()
                    if parsed_req.title is not None and parsed_req.title.strip()
                    else source.title
                )
                new_issue_badge = (
                    parsed_req.issue_badge.strip()
                    if parsed_req.issue_badge is not None
                    and parsed_req.issue_badge.strip()
                    else f"ISSUE #{next_chapter_num:02d}"
                )

                try:
                    self._ensure_subdirs(dst_dir)
                    copied_by_src: dict[Path, str] = {}

                    cloned_cast: dict[str, CastMember] = {}
                    for cid, member in source.cast.items():
                        cloned_member = member.model_copy(deep=True)

                        rebased_sheets: list[str] = []
                        for sp in member.sheet_paths:
                            rebased = self._copy_safe_asset(
                                sp,
                                src_dir=src_dir,
                                dst_dir=dst_dir,
                                target_subdir="cast",
                                copied_by_src=copied_by_src,
                            )
                            if rebased is not None and rebased not in rebased_sheets:
                                rebased_sheets.append(rebased)
                        cloned_member.sheet_paths = rebased_sheets

                        rebased_variants: dict[str, list[str]] = {}
                        for variant_key, vpaths in member.variant_sheets.items():
                            copied_vpaths: list[str] = []
                            for sp in vpaths:
                                rebased = self._copy_safe_asset(
                                    sp,
                                    src_dir=src_dir,
                                    dst_dir=dst_dir,
                                    target_subdir="cast",
                                    copied_by_src=copied_by_src,
                                )
                                if rebased is not None and rebased not in copied_vpaths:
                                    copied_vpaths.append(rebased)
                            if copied_vpaths:
                                rebased_variants[variant_key] = copied_vpaths
                        cloned_member.variant_sheets = rebased_variants

                        if member.latest_sheet_qa is not None:
                            qa_copy = member.latest_sheet_qa.model_copy(deep=True)
                            if qa_copy.sheet_path:
                                rebased_qa_path = self._copy_safe_asset(
                                    qa_copy.sheet_path,
                                    src_dir=src_dir,
                                    dst_dir=dst_dir,
                                    target_subdir="cast",
                                    copied_by_src=copied_by_src,
                                )
                                if rebased_qa_path is not None:
                                    qa_copy.sheet_path = rebased_qa_path
                                    cloned_member.latest_sheet_qa = qa_copy
                                else:
                                    cloned_member.latest_sheet_qa = None
                            else:
                                cloned_member.latest_sheet_qa = qa_copy

                        for wstate in cloned_member.wardrobe_states.values():
                            rebased_w_sheets: list[str] = []
                            for sp in wstate.sheet_paths:
                                rebased = self._copy_safe_asset(
                                    sp,
                                    src_dir=src_dir,
                                    dst_dir=dst_dir,
                                    target_subdir="cast",
                                    copied_by_src=copied_by_src,
                                )
                                if rebased is not None and rebased not in rebased_w_sheets:
                                    rebased_w_sheets.append(rebased)
                            wstate.sheet_paths = rebased_w_sheets
                            if wstate.latest_sheet_qa is not None:
                                wqa_copy = wstate.latest_sheet_qa.model_copy(deep=True)
                                if wqa_copy.sheet_path:
                                    rebased_wqa_path = self._copy_safe_asset(
                                        wqa_copy.sheet_path,
                                        src_dir=src_dir,
                                        dst_dir=dst_dir,
                                        target_subdir="cast",
                                        copied_by_src=copied_by_src,
                                    )
                                    if rebased_wqa_path is not None:
                                        wqa_copy.sheet_path = rebased_wqa_path
                                        wstate.latest_sheet_qa = wqa_copy
                                    else:
                                        wstate.latest_sheet_qa = None
                                else:
                                    wstate.latest_sheet_qa = wqa_copy

                        if parsed_req.carry_character_states:
                            wardrobe_override = str(
                                parsed_req.wardrobe_updates.get(cid) or ""
                            ).strip()
                            if wardrobe_override:
                                cloned_member.default_wardrobe = wardrobe_override

                            char_state = str(
                                source.continuity.character_states.get(cid) or ""
                            ).strip()
                            if char_state:
                                state_note = (
                                    f"Ch{source.series_chapter_number} carryover: {char_state}"
                                )
                                existing_notes = cloned_member.sheet_notes.strip()
                                if char_state not in existing_notes:
                                    cloned_member.sheet_notes = (
                                        f"{existing_notes}\n{state_note}"
                                        if existing_notes
                                        else state_note
                                    )

                        if member.voice_ref_audio_path:
                            rebased_vref = self._copy_safe_asset(
                                member.voice_ref_audio_path,
                                src_dir=src_dir,
                                dst_dir=dst_dir,
                                target_subdir="audio/voice_refs",
                                copied_by_src=copied_by_src,
                            )
                            cloned_member.voice_ref_audio_path = rebased_vref
                            if rebased_vref is None:
                                cloned_member.voice_ref_text = ""

                        cloned_cast[cid] = cloned_member

                    cloned_locations: dict[str, LocationProfile] = {}
                    for lid, loc in source.locations.items():
                        cloned_loc = loc.model_copy(deep=True)
                        rebased_loc_sheets: list[str] = []
                        for sp in loc.sheet_paths:
                            rebased = self._copy_safe_asset(
                                sp,
                                src_dir=src_dir,
                                dst_dir=dst_dir,
                                target_subdir="locations",
                                copied_by_src=copied_by_src,
                            )
                            if (
                                rebased is not None
                                and rebased not in rebased_loc_sheets
                            ):
                                rebased_loc_sheets.append(rebased)
                        cloned_loc.sheet_paths = rebased_loc_sheets
                        cloned_locations[lid] = cloned_loc

                    cloned_continuity = ContinuityState(
                        current_time_of_day=source.continuity.current_time_of_day,
                        weather=source.continuity.weather,
                        active_location_id=source.continuity.active_location_id,
                        character_states=(
                            dict(source.continuity.character_states)
                            if parsed_req.carry_character_states
                            else {}
                        ),
                        plot_facts=list(source.continuity.plot_facts),
                        last_updated_page=1,
                    )

                    fresh_pages = _build_fresh_pages(
                        page_count=parsed_req.page_count,
                        include_covers=parsed_req.include_covers,
                        initial_template=parsed_req.initial_template,
                        project_title=new_title,
                        issue_badge=new_issue_badge,
                        cover_accent_color=source.page_chrome.header_accent_color,
                    )

                    now = utc_now_iso()
                    cloned_state = ProjectState(
                        slug=target_slug,
                        title=new_title,
                        subtitle=parsed_req.subtitle,
                        issue_badge=new_issue_badge,
                        synopsis=parsed_req.synopsis,
                        autonomy_level=source.autonomy_level,
                        writing_pacing=source.writing_pacing,
                        default_image_engine_id=source.default_image_engine_id,
                        default_writer_engine_id=source.default_writer_engine_id,
                        default_tts_engine_id=source.default_tts_engine_id,
                        default_music_theme=source.default_music_theme,
                        cast_sheet_engine_id=source.cast_sheet_engine_id,
                        cast_sheet_model=source.cast_sheet_model,
                        cast=cloned_cast,
                        locations=cloned_locations,
                        chapter_outline=[],
                        continuity=cloned_continuity,
                        pages=fresh_pages,
                        director_notes=source.director_notes,
                        worldbook=[e.model_copy(deep=True) for e in source.worldbook],
                        worldbook_max_chars=source.worldbook_max_chars,
                        authors_note=source.authors_note.model_copy(deep=True),
                        suggest_story_options=source.suggest_story_options,
                        render_mode=source.render_mode,
                        reading_direction=source.reading_direction,
                        narrator_voice_description=source.narrator_voice_description,
                        telemetry_enabled=source.telemetry_enabled,
                        dialogue_font=source.dialogue_font,
                        sfx_font=source.sfx_font,
                        title_font=source.title_font,
                        style_preset=source.style_preset,
                        page_chrome=source.page_chrome.model_copy(deep=True),
                        tone_harmonization=source.tone_harmonization,
                        parent_project_slug=source.slug,
                        series_chapter_number=next_chapter_num,
                        chat_history=[],
                        chat_threads=[],
                        action_plans=[],
                        pdf_path=None,
                        continuity_sheet_path=None,
                        created_at=now,
                        updated_at=now,
                    )
                    return self._save_unlocked(cloned_state)
                except Exception:
                    if not dst_existed_before and dst_dir.exists():
                        shutil.rmtree(dst_dir, ignore_errors=True)
                    raise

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
        music_theme: str | None = None,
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
            if music_theme is not None:
                from panelpress.score_synth import normalize_music_theme

                clean_mt = str(music_theme).strip()
                new_page.music_theme = (
                    None
                    if (not clean_mt or clean_mt.lower() == "auto")
                    else (normalize_music_theme(clean_mt) or clean_mt)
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
        music_theme_explicit = (
            "music_theme" in patch.model_fields_set
            if isinstance(patch, PagePatchRequest)
            else ("music_theme" in patch)
        )
        raw_music_theme = (
            patch.music_theme
            if isinstance(patch, PagePatchRequest)
            else patch.get("music_theme")
        )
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

            if music_theme_explicit:
                from panelpress.score_synth import normalize_music_theme

                clean_mt = str(raw_music_theme or "").strip()
                target_page.music_theme = (
                    None
                    if (not clean_mt or clean_mt.lower() == "auto")
                    else (normalize_music_theme(clean_mt) or clean_mt)
                )

            if "dynamic_gutter_crossing" in patch_data:
                target_page.dynamic_gutter_crossing = bool(patch_data["dynamic_gutter_crossing"])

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
                f"Panel {slot_id_or_panel_id!r} appears on {len(matches)} pages; "
                "specify 'page_number' or use its unique 'panel_id'."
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
                    f"Thread {thread_id!r} has {len(pending_ids)} pending edit plan(s) waiting for review",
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
                    f"Clearing thread {target.thread_id!r} would leave {len(pending_ids)} pending edit plan(s) unattached",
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

    @staticmethod
    def _apply_swipe_to_turn(turn: ChatTurn, swipe: ChatTurnSwipe) -> None:
        turn.content = swipe.content
        turn.reasoning = swipe.reasoning
        turn.model = swipe.model
        turn.engine_id = swipe.engine_id
        turn.mode = swipe.mode
        turn.elapsed_sec = swipe.elapsed_sec
        turn.plan_id = swipe.plan_id
        turn.tool_trace = list(swipe.tool_trace)[-20:]
        turn.story_options = list(swipe.story_options)
        turn.triggered_worldbook_ids = list(swipe.triggered_worldbook_ids)
        turn.unverified_mutation_warning = swipe.unverified_mutation_warning

    @staticmethod
    def _snapshot_turn_as_swipe(turn: ChatTurn) -> ChatTurnSwipe:
        return ChatTurnSwipe(
            content=turn.content,
            reasoning=turn.reasoning,
            model=turn.model,
            engine_id=turn.engine_id,
            mode=turn.mode,
            elapsed_sec=turn.elapsed_sec,
            plan_id=turn.plan_id,
            tool_trace=list(turn.tool_trace)[-20:],
            story_options=list(turn.story_options),
            triggered_worldbook_ids=list(turn.triggered_worldbook_ids),
            unverified_mutation_warning=turn.unverified_mutation_warning,
            created_at=turn.created_at,
        )

    def select_chat_turn_swipe(
        self,
        slug: str,
        *,
        thread_id: str,
        turn_id: str,
        swipe_index: int,
    ) -> tuple[ChatTurn, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            target_thread = next(
                (t for t in project.chat_threads if t.thread_id == thread_id),
                None,
            )
            if target_thread is None:
                raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
            target_turn = next(
                (m for m in target_thread.messages if m.turn_id == turn_id),
                None,
            )
            if target_turn is None:
                raise KeyError(f"Chat turn {turn_id!r} not found in thread {thread_id!r}")
            if not target_turn.swipes:
                if swipe_index != 0:
                    raise ValueError(f"Swipe index {swipe_index} out of range (only 1 variant)")
                return target_turn, project
            if swipe_index < 0 or swipe_index >= len(target_turn.swipes):
                raise ValueError(
                    f"Swipe index {swipe_index} out of range (0..{len(target_turn.swipes) - 1})"
                )
            chosen = target_turn.swipes[swipe_index]
            target_turn.active_swipe_index = swipe_index
            self._apply_swipe_to_turn(target_turn, chosen)
            target_thread.updated_at = utc_now_iso()
            if target_thread.thread_id == project.active_thread_id:
                project.chat_history = list(target_thread.messages)[-60:]
            saved = self._save_unlocked(project)
            saved_thread = next(t for t in saved.chat_threads if t.thread_id == thread_id)
            saved_turn = next(m for m in saved_thread.messages if m.turn_id == turn_id)
            return saved_turn, saved

    def append_chat_turn_swipe(
        self,
        slug: str,
        *,
        thread_id: str,
        turn_id: str,
        swipe: ChatTurnSwipe,
        new_plan: ActionPlan | None = None,
        expire_plan_id: str | None = None,
    ) -> tuple[ChatTurn, ProjectState]:
        clean_slug = validate_slug(slug)
        with self.get_lock(clean_slug):
            project = self._load_unlocked(clean_slug)
            target_thread = next(
                (t for t in project.chat_threads if t.thread_id == thread_id),
                None,
            )
            if target_thread is None:
                raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
            target_turn = next(
                (m for m in target_thread.messages if m.turn_id == turn_id),
                None,
            )
            if target_turn is None:
                raise KeyError(f"Chat turn {turn_id!r} not found in thread {thread_id!r}")
            if not target_turn.swipes:
                target_turn.swipes = [self._snapshot_turn_as_swipe(target_turn)]
            updated_swipes = list(target_turn.swipes) + [swipe]
            if len(updated_swipes) > 5:
                # Preserve original take at index 0 and drop oldest alternate take
                updated_swipes = [updated_swipes[0], *updated_swipes[-4:]]
            target_turn.swipes = updated_swipes
            target_turn.active_swipe_index = len(updated_swipes) - 1
            self._apply_swipe_to_turn(target_turn, swipe)
            if expire_plan_id:
                for p in project.action_plans:
                    if p.plan_id == expire_plan_id and p.status == "proposed":
                        p.status = "expired"
            if new_plan is not None:
                project.action_plans = (list(project.action_plans) + [new_plan])[-40:]
            target_thread.updated_at = utc_now_iso()
            if target_thread.thread_id == project.active_thread_id:
                project.chat_history = list(target_thread.messages)[-60:]
            saved = self._save_unlocked(project)
            saved_thread = next(t for t in saved.chat_threads if t.thread_id == thread_id)
            saved_turn = next(m for m in saved_thread.messages if m.turn_id == turn_id)
            return saved_turn, saved

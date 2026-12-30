"""Showrunner Plan-Then-Apply autonomous tool loop, Autonomy L1-L5 gate, & ActionPlan execution."""

from __future__ import annotations

import contextlib
import copy
import inspect
import io
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from panelpress.adapters.base import EngineConfig
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import TiinyBusyError, is_tiiny_art_mode_active
from panelpress.adapters.writer import VLM_HEURISTIC_TOKENS, strip_llm_thinking
from panelpress.approval_gate import ApprovalRequiredError, HeadroomIneligibleError
from panelpress.charsheet_kit import upsert_character_profile
from panelpress.compositor.export import (
    build_continuity_progression_sheet,
    export_project_pdf,
    extract_512_audit_crop,
)
from panelpress.compositor.fonts import (
    DEFAULT_DIALOGUE_FONT,
    DEFAULT_SFX_FONT,
    DEFAULT_TITLE_FONT,
    normalize_font_id,
)
from panelpress.compositor.koma import render_koma_page
from panelpress.compositor.lettering import normalize_sfx_text
from panelpress.config import ConfigManager
from panelpress.craft_library import format_craft_guide_for_prompt
from panelpress.json_utils import sanitize_for_json
from panelpress.model_manager import (
    download_engine_model,
    list_engine_models,
    load_engine_model,
    summarize_installed_style_capabilities,
    unload_engine_model,
    validate_model_filename,
)
from panelpress.model_registry import recommend_models
from panelpress.models import (
    UNIVERSAL_NEGATIVE,
    ActionKind,
    ActionPlan,
    AuthorsNoteConfig,
    AutonomyLevel,
    Balloon,
    Caption,
    CastMember,
    CastWardrobeState,
    ChapterSceneBeat,
    ChatTurn,
    ChatTurnSwipe,
    ContinuityState,
    CoverMeta,
    EngineModelDownloadRequest,
    EngineModelLoadRequest,
    EngineModelUnloadRequest,
    InpaintRequest,
    LocationProfile,
    Page,
    PageCausalBeat,
    PageChromeConfig,
    PlannedAction,
    ProjectState,
    RenderRequest,
    ScriptLintIssue,
    ScriptLintReport,
    SfxItem,
    ShowrunnerTurnRequest,
    Slot,
    SlotQaRequest,
    StorySpine,
    ToolTraceEntry,
    WorldbookEntry,
    WritingPacingMode,
    utc_now_iso,
)
from panelpress.page_critic import audit_composited_page
from panelpress.project_store import (
    ActionPlanStateError,
    ChatThreadNotFoundError,
    ProjectStore,
    SlotNotFoundError,
    SwipeNotAllowedError,
    _build_default_page,
    _slot_has_art_or_lock,
    resolve_safe_repo_path,
    validate_slug,
)
from panelpress.qa_service import run_slot_qa
from panelpress.render_service import (
    EngineUnavailableError,
    MaskValidationError,
    RenderCancelledError,
    RenderService,
    SlotLockedError,
    UnknownEngineError,
    _cast_sheet_path,
    is_video_model_name,
    prepare_inpaint_mask_image,
    resolve_slot_cast_members,
)
from panelpress.script_lint import lint_project_script
from panelpress.sse import SSEBus
from panelpress.style_presets import (
    GENRE_STYLE_PRESETS,
    infer_style_preset_from_text,
    resolve_style_preset,
)
from panelpress.telemetry import log_studio_event
from panelpress.templates_meta import (
    KOMA_TEMPLATES,
    format_template_catalog_for_prompt,
    recommend_template_for_beat,
    resolve_template_id,
)
from panelpress.writers_room import (
    WritersRoomSpine,
    call_writers_room_adapter_chat,
    deterministic_line_editor,
    is_local_writer_engine,
    plan_story_spine_and_beats_with_llm,
    rewrite_project_dialogue_with_llm,
    run_cold_reader_audit,
)

# ---------------------------------------------------------------------------
# Exceptions & Policy Constants
# ---------------------------------------------------------------------------


class EmptyPromptError(ValueError):
    """Raised when a Showrunner turn receives neither prompt nor user message."""


AUTO_KINDS_BY_LEVEL: dict[int, frozenset[ActionKind]] = {
    1: frozenset(),
    2: frozenset({"edit_metadata", "edit_cast", "edit_text_prompt"}),
    3: frozenset(
        {
            "edit_metadata",
            "edit_cast",
            "edit_text_prompt",
            "edit_layout",
            "render_empty_or_draft",
        }
    ),
    4: frozenset(
        {
            "edit_metadata",
            "edit_cast",
            "edit_text_prompt",
            "edit_layout",
            "render_empty_or_draft",
            "reroll_render",
            "batch_multi_page",
            "manage_engine_model",
        }
    ),
    5: frozenset(
        {
            "edit_metadata",
            "edit_cast",
            "edit_text_prompt",
            "edit_layout",
            "render_empty_or_draft",
            "reroll_render",
            "batch_multi_page",
            "vlm_auto_reroll",
            "manage_engine_model",
        }
    ),
}

_RENDER_ACTION_KINDS: frozenset[str] = frozenset(
    {"render_empty_or_draft", "reroll_render", "batch_multi_page", "vlm_auto_reroll"}
)

_CHAR_SUBJECT_RE = re.compile(
    r"\b(?:1girl|1boy|solo|2girls|2boys|multiple\s+girls|multiple\s+boys)\b",
    re.IGNORECASE,
)
_NO_HUMANS_NEG_RE = re.compile(r"\bno\s+humans?\b", re.IGNORECASE)
_EXPLICIT_NO_SUBJECT_RE = re.compile(
    r"\b(?:no\s+(?:humans?|characters?|people|figures?)|zero\s+characters?)\b",
    re.IGNORECASE,
)
_EXPLICIT_EMPTY_ENV_RE = re.compile(
    r"\b(?:no\s+(?:humans?|characters?|people|figures?)|zero\s+characters?|empty|unoccupied|deserted|scenery\s+only|landscape\s+only)\b",
    re.IGNORECASE,
)
_CHAR_ACTION_OR_FIGURE_RE = re.compile(
    r"\b(?:"
    r"standing|running|walking|sitting|sleeping|eating|tasting|peeking|peering|"
    r"pointing|hugging|smiling|crying|frowning|gasping|shouting|talking|speaking|"
    r"laughing|weeping|fleeing|chasing|climbing|jumping|kneeling|crouching|"
    r"leaning|waving|holding|carrying|entering|leaving|staring|glaring|"
    r"tiptoeing|approaching|retreating|gesturing|nodding|knocking"
    r")\b"
    r"|"
    r"\b(?:"
    r"girl|boy|child|children|woman|man|women|men|person|people|"
    r"character|characters|figure|figures|silhouette|silhouettes|"
    r"bear|bears|wolf|wolves|papa|mama|baby|mother|father|"
    r"grandmother|grandma|protagonist|hero|heroine|villain"
    r")(?!['’])\b",
    re.IGNORECASE,
)

_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>\s*([\s\S]*?)\s*</tool_call>",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Clean-Room Showrunner Tool Catalog & Aliases
# ---------------------------------------------------------------------------

SHOWRUNNER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_studio_state",
            "description": (
                "Inspect the current project state, cast profiles, pages, panel slots, "
                "render/QA status, and configured engines (read-only)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "minimum": 1},
                    "include_panel_prompts": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_project_metadata",
            "description": (
                "Update project-level title, subtitle, issue badge, synopsis, style preset / genre, "
                "typography fonts, page chrome, or autonomy level, optionally syncing cover pages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "subtitle": {"type": "string"},
                    "issue_badge": {"type": "string"},
                    "synopsis": {"type": "string"},
                    "autonomy_level": {"type": "integer", "minimum": 1, "maximum": 5},
                    "render_mode": {"type": "string", "enum": ["color", "bw_manga"]},
                    "reading_direction": {"type": "string", "enum": ["ltr", "rtl"]},
                    "narrator_voice_description": {"type": "string"},
                    "style_preset": {
                        "type": "string",
                        "description": (
                            "Genre style preset ID or alias (e.g. 'color_shonen', 'bw_noir_manga', "
                            "'cyberpunk_hyperreal', 'vice_sunset_gta', 'horror_occult', "
                            "'whimsical_fantasy', 'slice_of_life_indie')."
                        ),
                    },
                    "genre": {
                        "type": "string",
                        "description": "Genre cue used to resolve matching typography, header accent colors, and border chrome.",
                    },
                    "dialogue_font": {"type": "string"},
                    "sfx_font": {"type": "string"},
                    "title_font": {"type": "string"},
                    "page_chrome": {
                        "type": "object",
                        "description": "Optional page chrome styling (header_accent_color, header_bg_color, border_color, gutter_color, border_width, border_style).",
                    },
                    "tone_harmonization": {"type": "boolean"},
                    "sync_covers": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_character_profile",
            "description": (
                "Create, update, delete, or apply a character cast profile (hair locks, "
                "wardrobe, accessories, negative bans, optional LoRA) or manage per-character "
                "wardrobe/look states (upsert_state, delete_state)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upsert", "delete", "apply", "upsert_state", "delete_state"],
                        "default": "upsert",
                    },
                    "profile_id": {"type": "string"},
                    "id": {"type": "string"},
                    "state_id": {
                        "type": "string",
                        "description": "Wardrobe/look state ID for upsert_state or delete_state (e.g. 'tactical', 'formal_gala').",
                    },
                    "label": {
                        "type": "string",
                        "description": "Display label for a wardrobe/look state (e.g. 'Tactical Suit').",
                    },
                    "wardrobe": {
                        "type": "string",
                        "description": "Outfit description for a wardrobe/look state.",
                    },
                    "wardrobe_states": {
                        "type": "object",
                        "description": "Optional map of state_id -> {id, label, wardrobe, accessories, sheet_notes, sheet_paths}.",
                    },
                    "sheet_engine_id": {
                        "type": "string",
                        "description": "Optional preferred image engine ID for generating this character's cast sheets.",
                    },
                    "sheet_model": {
                        "type": "string",
                        "description": "Optional preferred image checkpoint model for generating this character's cast sheets.",
                    },
                    "name": {"type": "string"},
                    "canonical_hair_lock": {"type": "string"},
                    "palette_locks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Canonical color/palette lock tokens (auto-extracted from hair/wardrobe/accessories when omitted).",
                    },
                    "require_hair_lock": {"type": "boolean", "default": False},
                    "require_palette_locks": {"type": "boolean", "default": False},
                    "negative_hair_bans": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "default_wardrobe": {
                        "type": "string",
                        "description": (
                            "Signature clothing only. Keep removable handheld MacGuffins (data drives, keycards, weapons, phones) "
                            "and movable eyewear (loupes/glasses that shift between forehead and eyes) OUT of default_wardrobe "
                            "and into panel chunks instead so reference sheets never clone them across shots."
                        ),
                    },
                    "accessories": {
                        "type": "string",
                        "description": (
                            "Permanent worn jewelry/details only (e.g. gold hoops, tattoos). Keep removable handheld props "
                            "or movable eyewear out of accessories so they do not get cloned onto the character's chest or head."
                        ),
                    },
                    "voice_description": {
                        "type": "string",
                        "description": "Free-form natural-language voice description for Qwen3-VoiceDesign (e.g. 'Raspy middle-aged noir detective, gravelly baritone, measured cynical drawl').",
                    },
                    "archetype": {
                        "type": "string",
                        "description": "Narrative role/archetype used ONLY by Director Chat writing (never sent to image generators).",
                    },
                    "personality": {
                        "type": "string",
                        "description": "Goals, flaws, secrets, and behavioral traits used ONLY by Director Chat writing.",
                    },
                    "speech_style": {
                        "type": "string",
                        "description": "Dialogue cadence, verbal tics, and formality used ONLY by Director Chat writing.",
                    },
                    "cadence": {
                        "type": "string",
                        "description": "Voice Fingerprint: sentence length & rhythm (e.g. 'clipped 3-6 word fragments, interrupts when nervous').",
                    },
                    "subtext_avoidance": {
                        "type": "string",
                        "description": "Voice Fingerprint: what this character talks around and never admits out loud.",
                    },
                    "verbal_habits": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Voice Fingerprint: specific phrasing, domain metaphors, or recurring speech habits.",
                    },
                    "never_says": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Voice Fingerprint: banned clichés or registers this character would never utter.",
                    },
                    "sample_lines": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Voice Fingerprint: 2-3 short gold-standard dialogue lines calibrating exact character voice.",
                    },
                    "relationships": {
                        "type": "string",
                        "description": "Dynamics with other cast members used ONLY by Director Chat writing.",
                    },
                    "art_style": {
                        "type": "string",
                        "description": "Consistent visual art style for this character's sheets and panels (e.g. 'vibrant modern graphic novel illustration, clean ink linework, warm cel shading').",
                    },
                    "sheet_layout": {
                        "type": "string",
                        "enum": ["auto", "portrait", "square", "turnaround"],
                        "description": "Preferred cast sheet layout: 'portrait' (1-view Hero Front, great before build_turnaround) or 'turnaround' (3-view Front/Side/Back).",
                    },
                    "sheet_pose": {
                        "type": "string",
                        "enum": ["a_pose", "relaxed_standing", "dynamic"],
                        "description": "Default 'relaxed_standing' for natural editorial portrait sheets; use 'a_pose' only for 3-view turnaround sheets.",
                    },
                    "sheet_notes": {"type": "string"},
                    "lora_name": {
                        "type": "string",
                        "description": (
                            "Optional installed LoRA weight filename (e.g. .ckpt/.safetensors) "
                            "present on the render engine; omit or pass null if no matching LoRA "
                            "is installed. Never invent LoRA names."
                        ),
                    },
                    "lora_strength": {"type": "number"},
                    "sheet_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional EXISTING project-relative image paths on disk to pin as reference "
                            "(NEVER invent non-existent filenames when creating a new character; omit and "
                            "call render_and_composite(action='render_cast_sheet') instead)."
                        ),
                    },
                    "target_pages": {"type": "array", "items": {"type": "integer"}},
                    "target_slots": {"type": "array", "items": {"type": "string"}},
                    "replace_chunks": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "If false (default), merge canonical cast traits into existing "
                            "panel chunks and preserve other characters/action; if true, overwrite chunks 1-3."
                        ),
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_issue_pages",
            "description": (
                "Replace or append a multi-page Koma-Wari issue layout (template_id and "
                "scene_header for all pages in one lightweight call). Write panel prompts "
                "afterward page-by-page via write_page_panels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "replace_existing": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "True (default) replaces all pages with the full pages array — "
                            "pass ALL planned pages in one call, or set false to append."
                        ),
                    },
                    "pages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "template_id": {
                                    "type": "string",
                                    "enum": [*list(KOMA_TEMPLATES.keys()), "auto"],
                                    "description": (
                                        "Choose the Koma-Wari layout matching this page's dramatic beat "
                                        "(or pass 'auto' to auto-select from scene_header and arc position). "
                                        "Vary layouts across pages rather than repeating one template."
                                    ),
                                },
                                "scene_header": {"type": "string"},
                                "cover_meta": {"type": "object"},
                            },
                        },
                    },
                },
                "required": ["pages"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_chapter_outline",
            "description": (
                "Create or update the structured Act/Scene decompression outline for a multi-page chapter "
                "(5-20 pages), letting major dramatic moments breathe across 1-2 full pages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "replace": {"type": "boolean", "default": True},
                    "scenes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "scene_id": {"type": "string"},
                                "act": {"type": "integer", "minimum": 1, "maximum": 5},
                                "title": {"type": "string"},
                                "page_start": {"type": "integer", "minimum": 1},
                                "page_end": {"type": "integer", "minimum": 1},
                                "location_id": {"type": "string"},
                                "character_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "dramatic_goal": {"type": "string"},
                                "pacing_mode": {
                                    "type": "string",
                                    "enum": [
                                        "decompressed",
                                        "dialogue",
                                        "action",
                                        "montage",
                                        "splash",
                                    ],
                                },
                                "beat_summary": {"type": "string"},
                            },
                            "required": ["title", "page_start", "page_end"],
                        },
                    },
                },
                "required": ["scenes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_location_bible",
            "description": (
                "Create, update, delete, or bind canonical recurring Location / Environment Bible profiles "
                "for architectural and lighting continuity across long chapters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upsert", "delete", "bind"],
                        "default": "upsert",
                    },
                    "location_id": {"type": "string"},
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "visual_description": {"type": "string"},
                    "lighting_mood": {"type": "string"},
                    "ambient_mood": {"type": "string"},
                    "art_style": {"type": "string"},
                    "notes": {"type": "string"},
                    "page_number": {"type": "integer", "minimum": 1},
                    "slot_id": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_continuity_ledger",
            "description": (
                "Update the rolling chapter continuity ledger after scripting each scene: time of day, "
                "weather, active location, character physical/wardrobe/prop states, and canonical plot facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "current_time_of_day": {"type": "string"},
                    "weather": {"type": "string"},
                    "active_location_id": {"type": "string"},
                    "character_states": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "add_plot_facts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "replace_plot_facts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "last_updated_page": {"type": "integer", "minimum": 1},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_worldbook",
            "description": (
                "Create, update, toggle, or delete keyword-triggered or always-on Worldbook lore/rule entries "
                "for consistent storytelling."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upsert", "delete", "toggle"],
                        "default": "upsert",
                    },
                    "entry_id": {"type": "string"},
                    "title": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["world_rule", "faction", "location", "relationship", "prop", "tone"],
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "always_on": {"type": "boolean"},
                    "enabled": {"type": "boolean"},
                    "priority": {"type": "integer", "minimum": 0, "maximum": 100},
                    "content": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_page",
            "description": (
                "Add, clone, delete, reorder, update, or switch_template on comic pages "
                "while preserving existing panel IDs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "add",
                            "update",
                            "clone",
                            "delete",
                            "reorder",
                            "switch_template",
                        ],
                    },
                    "page_number": {"type": "integer", "minimum": 1},
                    "insert_at": {"type": "integer", "minimum": 1},
                    "clone_from_page": {"type": "integer", "minimum": 1},
                    "new_order": {"type": "array", "items": {"type": "integer"}},
                    "move_to": {"type": "integer", "minimum": 1},
                    "template_id": {
                        "type": "string",
                        "enum": [*list(KOMA_TEMPLATES.keys()), "auto"],
                        "description": (
                            "Koma-Wari layout matching this page's dramatic beat "
                            "(or 'auto' to auto-select from scene_header)."
                        ),
                    },
                    "scene_header": {"type": "string"},
                    "cover_meta": {"type": "object"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_page_panels",
            "description": (
                "Write or batch-update panel prompts, dialogue balloons, captions, SFX, "
                "shot scales, and scene header for a page. When a panel has 2+ character_profile_ids "
                "(shared multi-character scene), chunks[0] MUST explicitly describe ALL listed characters "
                "and their spatial placement in frame."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "minimum": 1},
                    "template_id": {"type": "string"},
                    "scene_header": {"type": "string"},
                    "music_theme": {
                        "type": "string",
                        "description": "Optional per-page musical score theme override (e.g. 'noir_detective', 'tense_thriller', 'shonen_heroic', 'quiet_melancholy', or 'auto' to follow dramatic-arc progression).",
                    },
                    "cover_meta": {"type": "object"},
                    "dynamic_gutter_crossing": {
                        "type": "boolean",
                        "description": "Allow key balloons/captions/SFX on this page to step cleanly across panel frame borders and gutters.",
                    },
                    "panels": {
                        "type": "object",
                        "description": (
                            "Map of slot_id (e.g. s1..s4) to patch object with REQUIRED 4-chunk visual prompts "
                            "and comic lettering. Example: "
                            "{\"s1\": {\"chunks\": [\"subject\", \"wardrobe\", \"action\", \"environment\"], "
                            "\"character_profile_ids\": [\"hero\"], \"balloons\": [{\"speaker\": \"Hero\", \"text\": \"Line\"}]}}."
                        ),
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "panel_type": {
                                    "type": "string",
                                    "enum": ["character", "environment"],
                                },
                                "shot_scale": {
                                    "type": "string",
                                    "enum": [
                                        "wide_shot",
                                        "medium_shot",
                                        "medium_close_up",
                                        "close_up",
                                        "extreme_close_up",
                                    ],
                                },
                                "chunks": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "4 strings: identity/subject, wardrobe, action/accessories, environment/lighting.",
                                },
                                "character_profile_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "character_states": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": "Optional map of character profile_id -> wardrobe state_id for this panel.",
                                },
                                "location_id": {"type": "string"},
                                "negative_prompt": {
                                    "type": "string",
                                    "description": "Optional defect exclusions (leave omitted to use studio defaults).",
                                },
                                "balloons": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "speaker": {"type": "string"},
                                            "text": {"type": "string"},
                                            "style": {
                                                "type": "string",
                                                "enum": ["speech", "thought", "shout", "whisper"],
                                            },
                                            "position": {"type": "string"},
                                            "cross_gutter": {"type": "boolean"},
                                        },
                                        "required": ["speaker", "text"],
                                    },
                                },
                                "captions": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "text": {"type": "string"},
                                            "position": {"type": "string"},
                                            "cross_gutter": {"type": "boolean"},
                                        },
                                        "required": ["text"],
                                    },
                                },
                                "sfx": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "text": {
                                                "type": "string",
                                                "description": "True sound-effect onomatopoeia only (e.g. 'WHOOSH', 'CRACK', 'CREAK'); never emit moods/emotions/nouns like 'WARMTH' or 'BIRDS', and never append parenthetical qualifiers.",
                                            },
                                            "position": {"type": "string"},
                                            "color": {
                                                "type": "string",
                                                "description": "Palette-matched hex fill color (e.g. '#F4C542' gold, '#2EE59D' emerald, '#E84A5F' crimson, '#38BDF8' cerulean).",
                                            },
                                            "cross_gutter": {"type": "boolean"},
                                        },
                                        "required": ["text"],
                                    },
                                },
                                "breakout_edges": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": ["top", "bottom", "left", "right"]},
                                    "description": "Optional panel edges where foreground figures/smoke break past the ink border into the gutter.",
                                },
                                "breakout_strength": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                            },
                            "required": ["chunks"],
                        },
                    },
                },
                "required": ["page_number", "panels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_panel_slot",
            "description": (
                "Patch a single panel slot's 4-chunk CLIP prompt, panel_type, shot_scale, "
                "lettering (balloons/captions/sfx), LoRA, or render overrides without "
                "clobbering untouched fields."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "minimum": 1, "default": 1},
                    "slot_id": {"type": "string"},
                    "panel_type": {"type": "string", "enum": ["character", "environment"]},
                    "shot_scale": {"type": "string"},
                    "chunks": {"type": "array", "items": {"type": "string"}},
                    "chunk1_identity": {"type": "string"},
                    "chunk2_wardrobe": {"type": "string"},
                    "chunk3_accessories": {"type": "string"},
                    "chunk3_action": {"type": "string"},
                    "chunk4_environment": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "append_negative": {"type": "string"},
                    "lora_name": {
                        "type": "string",
                        "description": (
                            "Optional installed LoRA weight filename present on the render engine; "
                            "omit or pass null if none installed."
                        ),
                    },
                    "lora_strength": {"type": "number"},
                    "character_profile_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "character_states": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Optional map of character profile_id -> wardrobe state_id for this panel.",
                    },
                    "location_id": {"type": "string"},
                    "reference_images": {"type": "array", "items": {"type": "string"}},
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                    "seed": {"type": "integer"},
                    "crop_center": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Normalized [x, y] focal point in [0.0, 1.0] (exactly 2 numbers).",
                    },
                    "balloons": {"type": "array", "items": {"type": "object"}},
                    "captions": {"type": "array", "items": {"type": "object"}},
                    "sfx": {"type": "array", "items": {"type": "object"}},
                    "clear_dialogue": {"type": "boolean"},
                    "recomposite": {"type": "boolean"},
                },
                "required": ["slot_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_cover_typography",
            "description": (
                "Update front or back cover typography, issue badge, synopsis, dossier fields, "
                "colophon, barcode, or accent color."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "minimum": 1},
                    "cover_role": {"type": "string", "enum": ["front", "back"]},
                    "scene_header": {"type": "string"},
                    "cover_title": {"type": "string"},
                    "cover_subtitle": {"type": "string"},
                    "issue_badge": {"type": "string"},
                    "tagline": {"type": "string"},
                    "credits": {"type": "string"},
                    "synopsis": {"type": "string"},
                    "dossier_subject": {"type": "string"},
                    "dossier_fields": {"type": "array"},
                    "colophon": {"type": "string"},
                    "barcode_code": {"type": "string"},
                    "accent_color": {"type": "string"},
                    "hide_inset": {"type": "boolean"},
                    "recomposite": {"type": "boolean"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_and_composite",
            "description": (
                "Stage or run character sheet generation (render_cast_sheet — run before "
                "panel renders whenever cast members lack sheets), panel rendering, B5 Koma-Wari "
                "page composition, 300 DPI Tankobon PDF export, or continuity sheet export."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "render_slot",
                            "render_cast_sheet",
                            "build_turnaround",
                            "render_location_sheet",
                            "composite_page",
                            "export_pdf",
                            "export_continuity",
                        ],
                    },
                    "page_number": {"type": "integer", "minimum": 1},
                    "slot_id": {"type": "string"},
                    "profile_id": {"type": "string"},
                    "state_id": {
                        "type": "string",
                        "description": "Optional wardrobe/look state ID when action='render_cast_sheet'.",
                    },
                    "location_id": {"type": "string"},
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                    "sheet_layout": {
                        "type": "string",
                        "enum": ["auto", "portrait", "square", "turnaround"],
                    },
                    "pose_preset": {
                        "type": "string",
                        "enum": ["a_pose", "relaxed_standing", "dynamic"],
                    },
                    "art_style": {"type": "string"},
                    "sheet_notes": {"type": "string"},
                    "hero_image_path": {"type": "string"},
                    "seed": {"type": "integer"},
                    "steps": {"type": "integer"},
                    "cfg_scale": {"type": "number"},
                    "sampler": {"type": "string"},
                    "run_qa": {"type": "boolean", "default": False},
                    "all_pages": {"type": "boolean", "default": False},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_panel_qa",
            "description": (
                "Run deterministic + optional VLM panel QA inspection (read-only when "
                "reroll_on_defect=false), or stage bounded auto-reroll on defect."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "page_number": {"type": "integer", "minimum": 1, "default": 1},
                    "slot_id": {"type": "string"},
                    "use_vlm": {"type": "boolean", "default": True},
                    "vlm_model": {"type": "string"},
                    "engine_id": {"type": "string"},
                    "reroll_on_defect": {"type": "boolean", "default": False},
                    "force_reroll": {"type": "boolean", "default": False},
                    "auto_reroll": {"type": "boolean", "default": False},
                    "max_rerolls": {"type": "integer", "minimum": 0, "maximum": 3},
                    "seed_bump": {"type": "integer", "minimum": 1},
                    "override_locked": {"type": "boolean", "default": False},
                },
                "required": ["slot_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "configure_engines_and_inpaint",
            "description": (
                "Inspect engine health, configure project/slot engine settings, recenter "
                "512x512 audit crop, clear wedged engine flags, or inpaint a panel region."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "inspect",
                            "configure",
                            "set_default_engines",
                            "inpaint_slot",
                            "reset_wedged",
                            "recenter_crop",
                        ],
                    },
                    "engine_id": {"type": "string"},
                    "default_image_engine_id": {"type": "string"},
                    "default_writer_engine_id": {"type": "string"},
                    "scope": {"type": "string", "enum": ["project", "slot"]},
                    "page_number": {"type": "integer", "minimum": 1},
                    "slot_id": {"type": "string"},
                    "model": {"type": "string"},
                    "steps": {"type": "integer"},
                    "cfg_scale": {"type": "number"},
                    "sampler": {"type": "string"},
                    "crop_center": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Normalized [x, y] focal point in [0.0, 1.0] (exactly 2 numbers).",
                    },
                    "region": {},
                    "mask_b64": {"type": "string"},
                    "mask_path": {"type": "string"},
                    "auto_align": {"type": "boolean", "default": False},
                    "prompt": {"type": "string"},
                    "negative_prompt": {"type": "string"},
                    "strength": {"type": "number"},
                    "seed": {"type": "integer"},
                    "override_locked": {"type": "boolean", "default": False},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swap_models",
            "description": (
                "Browse installed + catalog models, load/unload checkpoints on an engine, "
                "download a new checkpoint (always requires approval), set/clear project or "
                "slot render checkpoints (video checkpoints rejected), or swap the writer LLM."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list",
                            "browse",
                            "set_render_model",
                            "clear_render_model",
                            "swap_llm",
                            "load_model",
                            "unload_model",
                            "download_model",
                        ],
                        "default": "list",
                    },
                    "scope": {"type": "string", "enum": ["slot", "page", "project"]},
                    "page_number": {"type": "integer", "minimum": 1},
                    "slot_id": {"type": "string"},
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                    "download_url": {"type": "string"},
                    "sha256": {"type": "string"},
                    "include_catalog": {"type": "boolean", "default": True},
                    "persist_default": {"type": "boolean", "default": True},
                    "set_as_default": {"type": "boolean", "default": False},
                    "steps": {"type": "integer"},
                    "cfg_scale": {"type": "number"},
                    "sampler": {"type": "string"},
                    "shift": {"type": "number"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_story_spine",
            "description": (
                "Pass 1 + Pass 2 Director Harness tool: lock or LLM-synthesize the issue's concrete "
                "StorySpine (stakes, human conflict, antagonist plan, climax mechanism, setup/payoff) "
                "and per-page Causal Beat Sheet before writing or polishing dialogue."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spine": {
                        "type": "object",
                        "description": (
                            "Optional explicit StorySpine ({premise, concrete_stakes, human_conflict, "
                            "protagonist_goal, protagonist_flaw, antagonist_logic, antagonist_plan, "
                            "irreversible_turn, climax_mechanism, ending_resonance, setup_payoff_chain})."
                        ),
                    },
                    "page_beats": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional explicit list of PageCausalBeat objects.",
                    },
                    "generate_with_llm": {
                        "type": "boolean",
                        "default": True,
                        "description": "Synthesize missing spine/page_beats via the active writer LLM.",
                    },
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_story_coherence",
            "description": (
                "Read-only Director Harness audit: runs deterministic Anti-Slop + Story Coherence checks "
                "and an optional blind Cold-Reader Table Read scoring both clarity_score (0-100) and "
                "naturalness_score (0-100) without showing the synopsis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "use_llm": {
                        "type": "boolean",
                        "default": True,
                        "description": "Run the Blind Cold-Reader Table Read via the active writer LLM.",
                    },
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_writers_room_polish",
            "description": (
                "Run the decoupled 4-Pass Writers' Room (Spine -> Causal Beats -> Subtext Dialogue -> "
                "Table-Read Editor + Cold-Reader Gate) to upgrade dialogue clarity, spoken naturalness, "
                "voice contrast, and dynamic breakouts while preserving 100% of existing rendered panel artwork."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pipeline_mode": {
                        "type": "string",
                        "enum": ["auto", "standard", "full_4pass"],
                        "default": "full_4pass",
                    },
                    "run_cold_reader": {"type": "boolean", "default": True},
                    "max_editor_passes": {"type": "integer", "minimum": 0, "maximum": 3, "default": 2},
                    "fast_local": {
                        "type": "boolean",
                        "description": "Fast local/NPU mode: caps thinking tokens and limits Pass 4 to 1 surgical edit pass.",
                    },
                    "deterministic_only": {"type": "boolean", "default": False},
                    "engine_id": {"type": "string"},
                    "model": {"type": "string"},
                    "spine": {"type": "object"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_workspace",
            "description": (
                "Reset the project workspace back to a clean slate of fresh pages "
                "and empty panel renders (requires confirm=true)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "subtitle": {"type": "string"},
                    "issue_badge": {"type": "string"},
                    "synopsis": {"type": "string"},
                    "template_id": {"type": "string"},
                    "page_count": {"type": "integer", "minimum": 1, "maximum": 32},
                    "include_covers": {"type": "boolean", "default": False},
                    "confirm": {"type": "boolean", "default": True},
                },
                "required": [],
            },
        },
    },
]

TOOL_NAME_ALIASES: dict[str, str] = {
    "inspect_state": "inspect_studio_state",
    "get_studio_state": "inspect_studio_state",
    "edit_panel_slot": "update_panel_slot",
    "update_slot": "update_panel_slot",
    "update_cover": "update_cover_typography",
    "audit_panel_image": "audit_panel_qa",
    "audit_panel": "audit_panel_qa",
    "configure_engines": "configure_engines_and_inpaint",
    "engine_inventory": "configure_engines_and_inpaint",
    "inpaint_panel": "configure_engines_and_inpaint",
    "inpaint_slot": "configure_engines_and_inpaint",
    "reset_wedged": "configure_engines_and_inpaint",
    "recenter_crop": "configure_engines_and_inpaint",
    "set_default_engines": "configure_engines_and_inpaint",
    "swap_model": "swap_models",
    "switch_model": "swap_models",
    "swap_render_model": "swap_models",
    "set_render_model": "swap_models",
    "change_model": "swap_models",
    "switch_llm": "swap_models",
    "swap_llm": "swap_models",
    "list_engine_models": "swap_models",
    "browse_models": "swap_models",
    "load_model": "swap_models",
    "select_model": "swap_models",
    "unload_model": "swap_models",
    "download_model": "swap_models",
    "new_project": "reset_workspace",
    "clear_workspace": "reset_workspace",
    "blank_slate": "reset_workspace",
    "start_new_comic": "reset_workspace",
    "start_fresh": "reset_workspace",
    "story_spine": "plan_story_spine",
    "lock_story_spine": "plan_story_spine",
    "story_audit": "audit_story_coherence",
    "cold_reader_audit": "audit_story_coherence",
    "rewrite_dialogue_writers_room": "run_writers_room_polish",
    "writers_room_polish": "run_writers_room_polish",
    "polish_dialogue": "run_writers_room_polish",
}

ALIAS_DEFAULT_ACTIONS: dict[str, str] = {
    "recenter_crop": "recenter_crop",
    "inpaint_panel": "inpaint_slot",
    "inpaint_slot": "inpaint_slot",
    "reset_wedged": "reset_wedged",
    "set_default_engines": "set_default_engines",
    "engine_inventory": "inspect",
    "swap_llm": "swap_llm",
    "switch_llm": "swap_llm",
    "swap_model": "set_render_model",
    "switch_model": "set_render_model",
    "swap_render_model": "set_render_model",
    "set_render_model": "set_render_model",
    "change_model": "set_render_model",
    "list_engine_models": "browse",
    "browse_models": "browse",
    "load_model": "load_model",
    "select_model": "load_model",
    "unload_model": "unload_model",
    "download_model": "download_model",
}

_CANONICAL_TOOL_NAMES: frozenset[str] = frozenset(
    t["function"]["name"] for t in SHOWRUNNER_TOOLS
)


# ---------------------------------------------------------------------------
# Hygiene, Parsing, Compaction & Serialization Helpers
# ---------------------------------------------------------------------------


def _is_video_model(model_name: str | None) -> bool:
    return is_video_model_name(model_name)


def _dedupe_prompt_phrases(text: str) -> str:
    if not text:
        return ""
    seen: set[str] = set()
    out: list[str] = []
    for part in str(text).split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return ", ".join(out)


def _strip_tool_call_tags(text: str) -> str:
    if not text:
        return ""
    return _TOOL_CALL_TAG_RE.sub("", text).strip()


def _parse_inline_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Extract valid `<tool_call>...</tool_call>` JSON calls; ignore malformed JSON safely."""
    if not raw_text:
        return []
    calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(raw_text), start=1):
        inner = (match.group(1) or "").strip()
        if not inner:
            continue
        try:
            parsed = json.loads(inner)
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        name = parsed.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        args_val = parsed.get("arguments", {})
        if isinstance(args_val, str):
            try:
                args_obj = json.loads(args_val)
            except Exception:
                continue
        elif isinstance(args_val, dict):
            args_obj = args_val
        elif args_val is None:
            args_obj = {}
        else:
            continue
        if not isinstance(args_obj, dict):
            continue
        safe_args = sanitize_for_json(args_obj)
        calls.append(
            {
                "id": f"call_xml_{idx}_{uuid4().hex[:6]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": json.dumps(safe_args, ensure_ascii=False, allow_nan=False),
                },
            }
        )
    return calls


def _compact_value(
    val: Any,
    *,
    max_str: int,
    max_list: int,
    drop_keys: frozenset[str],
) -> Any:
    if isinstance(val, float):
        return str(val) if not math.isfinite(val) else val
    if isinstance(val, str):
        if len(val) > max_str:
            return val[: max(16, max_str - 3)] + "..."
        return val
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if k in drop_keys:
                continue
            out[k] = _compact_value(v, max_str=max_str, max_list=max_list, drop_keys=drop_keys)
        return out
    if isinstance(val, (list, tuple)):
        items = list(val)
        compacted = [
            _compact_value(x, max_str=max_str, max_list=max_list, drop_keys=drop_keys)
            for x in items[:max_list]
        ]
        if len(items) > max_list:
            compacted.append({"_truncated_items": len(items) - max_list})
        return compacted
    return val


def _serialize_tool_result_for_llm(result: Any, max_chars: int = 4800) -> str:
    """4-tier JSON compaction ensuring every tool message stays <= max_chars."""
    safe = sanitize_for_json(result)

    # Tier 1: Direct compact JSON
    t1 = json.dumps(safe, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(t1) <= max_chars:
        return t1

    # Tier 2: Drop bulky history/renders and truncate strings/lists moderately
    t2_obj = _compact_value(
        safe,
        max_str=240,
        max_list=8,
        drop_keys=frozenset({"snapshots", "renders", "chat_history", "action_plans"}),
    )
    t2 = json.dumps(t2_obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(t2) <= max_chars:
        return t2

    # Tier 3: Aggressive compaction (short strings, small lists, drop verbose prompt chunks)
    t3_obj = _compact_value(
        safe,
        max_str=96,
        max_list=4,
        drop_keys=frozenset(
            {
                "snapshots",
                "renders",
                "chat_history",
                "action_plans",
                "chunks",
                "negative_prompt",
                "balloons",
                "captions",
                "sfx",
                "diff_preview",
            }
        ),
    )
    t3 = json.dumps(t3_obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(t3) <= max_chars:
        return t3

    # Tier 4: Minimal hard-capped summary
    ok_flag = bool(safe.get("ok", True)) if isinstance(safe, dict) else True
    err_msg = str(safe.get("error") or "") if isinstance(safe, dict) else ""
    summary = str(safe.get("summary") or safe.get("message") or "") if isinstance(safe, dict) else str(safe)
    budget = max(80, max_chars - 160)
    fallback = {
        "ok": ok_flag,
        "truncated": True,
        "error": err_msg[:120] if err_msg else None,
        "summary": (summary or t3)[:budget],
    }
    encoded = json.dumps(fallback, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(encoded) > max_chars:
        return json.dumps(
            {"ok": ok_flag, "truncated": True},
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return encoded


_INTERNAL_TOOL_GUIDANCE_RE = re.compile(
    r"(?:\s*(?:"
    r"ACTION\s+REQUIRED:[^.]*\.?"
    r"|WARNING:[^.]*\.?"
    r"|Next:\s*script\s+page\b[^.]*\.?"
    r"|All\s+pages\s+are\s+scripted\.?(?:\s*If\s+the\s+user\s+asked[^.]*\.?)?"
    r"|If\s+the\s+user\s+asked\s+to\s+render\s+panels[^.]*\.?"
    r"|Stage\s+render_and_composite\([^)]*\)[^.]*\.?"
    r"|Call\s+write_page_panels\b[^.]*\.?"
    r"|Stop\s+calling\s+tools\b[^.]*\.?"
    r"|\(remaining_unscripted_pages=[^)]*\)"
    r"|\(project\s+total:\s*\d+\s+slots?\)"
    r"|\bReached\s+step\s+limit\s*\([^)]*\)"
    r"))",
    re.IGNORECASE,
)


def _sanitize_staged_summary_for_chat(text: str) -> str:
    cleaned = _FORGED_SYSTEM_RECEIPT_RE.sub("", str(text or ""))
    cleaned = _INTERNAL_TOOL_GUIDANCE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .;:-")
    return cleaned


def _resolve_tool_name(raw_name: str, raw_args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    clean = raw_name.strip()
    canon = TOOL_NAME_ALIASES.get(clean, clean)
    args = dict(raw_args)
    if clean in ALIAS_DEFAULT_ACTIONS and not args.get("action"):
        args["action"] = ALIAS_DEFAULT_ACTIONS[clean]
    return canon, args


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return sanitize_for_json(dict(raw_args))
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments JSON must be an object")
        return sanitize_for_json(parsed)
    raise ValueError(f"Unsupported tool arguments type: {type(raw_args).__name__}")


def _canonical_ro_signature(tool_name: str, args: dict[str, Any]) -> str:
    return f"{tool_name}|{json.dumps(sanitize_for_json(args), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)}"


def _normalize_ollama_history_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure assistant tool_calls[*].function.arguments are dicts for OllamaAdapter."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        m = copy.deepcopy(msg)
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            fixed_tcs: list[dict[str, Any]] = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tc_copy = copy.deepcopy(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    args_val = fn.get("arguments")
                    if isinstance(args_val, str):
                        try:
                            parsed = json.loads(args_val) if args_val.strip() else {}
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                        except Exception:
                            fn["arguments"] = {}
                    elif args_val is None:
                        fn["arguments"] = {}
                fixed_tcs.append(tc_copy)
            m["tool_calls"] = fixed_tcs
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# Shared Slot/Page Mutation Helpers (used during staging AND apply)
# ---------------------------------------------------------------------------


def _sync_cover_pages_metadata(
    project: ProjectState,
    *,
    update_title: bool = False,
    update_subtitle: bool = False,
    update_badge: bool = False,
    update_synopsis: bool = False,
    update_accent_color: bool = False,
) -> None:
    for page in project.pages:
        tpl_meta = KOMA_TEMPLATES.get(page.template_id, {})
        if not tpl_meta.get("is_cover"):
            continue
        if page.cover_meta is None:
            page.cover_meta = CoverMeta(
                cover_title=project.title,
                cover_subtitle=project.subtitle,
                issue_badge=project.issue_badge,
                synopsis=project.synopsis or CoverMeta().synopsis,
                accent_color=project.page_chrome.header_accent_color,
            )
            continue
        if update_title:
            page.cover_meta.cover_title = project.title
        if update_subtitle:
            page.cover_meta.cover_subtitle = project.subtitle
        if update_badge:
            page.cover_meta.issue_badge = project.issue_badge
        if update_synopsis and project.synopsis:
            page.cover_meta.synopsis = project.synopsis
        if update_accent_color:
            page.cover_meta.accent_color = project.page_chrome.header_accent_color


def _match_style_preset_with_keywords(text: str) -> dict[str, Any] | None:
    lowered = str(text or "").strip().lower()
    if not lowered:
        return None
    has_keyword = any(
        re.search(rf"\b{re.escape(kw)}\b", lowered)
        for preset in GENRE_STYLE_PRESETS.values()
        for kw in preset["keywords"]
    )
    if not has_keyword:
        return None
    return infer_style_preset_from_text(lowered)


def _apply_style_preset_to_project(
    project: ProjectState,
    preset: dict[str, Any],
    *,
    args: dict[str, Any],
    changed: dict[str, Any],
) -> None:
    project.style_preset = str(preset["id"])
    changed["style_preset"] = project.style_preset

    for field in (
        "dialogue_font",
        "sfx_font",
        "title_font",
        "render_mode",
        "reading_direction",
    ):
        if args.get(field) is None and preset.get(field):
            setattr(project, field, preset[field])
            changed[field] = preset[field]

    if isinstance(preset.get("page_chrome"), dict):
        merged_chrome = dict(preset["page_chrome"])
        if isinstance(args.get("page_chrome"), dict):
            merged_chrome.update(args["page_chrome"])
        project.page_chrome = PageChromeConfig.model_validate(merged_chrome)
        changed["page_chrome"] = project.page_chrome.model_dump()


def _coerce_balloons(raw: Any) -> list[Balloon]:
    if not isinstance(raw, list):
        raise ValueError("balloons/dialogue must be a list")
    out: list[Balloon] = []
    for item in raw:
        if isinstance(item, Balloon):
            out.append(item)
        elif isinstance(item, dict):
            out.append(Balloon.model_validate(item))
        elif isinstance(item, str) and item.strip():
            out.append(Balloon(text=item.strip()))
        else:
            raise ValueError(f"Invalid balloon entry: {item!r}")
    return out


def _coerce_captions(raw: Any) -> list[Caption]:
    if not isinstance(raw, list):
        raise ValueError("captions must be a list")
    out: list[Caption] = []
    for item in raw:
        if isinstance(item, Caption):
            out.append(item)
        elif isinstance(item, dict):
            out.append(Caption.model_validate(item))
        elif isinstance(item, str) and item.strip():
            out.append(Caption(text=item.strip()))
        else:
            raise ValueError(f"Invalid caption entry: {item!r}")
    return out


def _coerce_sfx(raw: Any) -> list[SfxItem]:
    if not isinstance(raw, list):
        raise ValueError("sfx must be a list")
    out: list[SfxItem] = []
    for item in raw:
        if isinstance(item, SfxItem):
            cleaned = normalize_sfx_text(item.text)
            if cleaned:
                out.append(item.model_copy(update={"text": cleaned}))
        elif isinstance(item, dict):
            raw_txt = item.get("text")
            if raw_txt is None or not str(raw_txt).strip():
                out.append(SfxItem.model_validate(item))
            else:
                cleaned = normalize_sfx_text(str(raw_txt))
                if cleaned:
                    out.append(SfxItem.model_validate({**item, "text": cleaned}))
        elif isinstance(item, str) and item.strip():
            cleaned = normalize_sfx_text(item)
            if cleaned:
                out.append(SfxItem(text=cleaned))
        else:
            raise ValueError(f"Invalid sfx entry: {item!r}")
    return out


def _sanitize_environment_slot(slot_data: dict[str, Any]) -> None:
    slot_data["lora_name"] = None
    slot_data["lora_strength"] = 0.0
    slot_data["character_profile_ids"] = []
    slot_data["character_states"] = {}
    chunks = list(slot_data.get("chunks") or ["", "", "", ""])
    while len(chunks) < 4:
        chunks.append("")
    c0_clean = _CHAR_SUBJECT_RE.sub("", str(chunks[0] or ""))
    c0_clean = _dedupe_prompt_phrases(c0_clean)
    combined = (" ".join(str(c) for c in [c0_clean, chunks[1], chunks[2], chunks[3]])).lower()
    if "no humans" not in combined:
        chunks[0] = f"no humans, {c0_clean}" if c0_clean else "no humans"
    else:
        chunks[0] = c0_clean
    slot_data["chunks"] = chunks[:4]


def _strip_no_humans_from_negative(negative_prompt: str) -> str:
    """Remove stray 'no humans' tokens from character-panel negative prompts."""
    cleaned = _NO_HUMANS_NEG_RE.sub("", str(negative_prompt or ""))
    return _dedupe_prompt_phrases(cleaned)


def _merge_cast_chunk(existing: str, canonical: str, *, replace: bool) -> str:
    """Merge canonical cast traits into a panel chunk without clobbering scene action."""
    canon_clean = _dedupe_prompt_phrases(canonical)
    if replace or not str(existing or "").strip():
        return canon_clean
    if not canon_clean:
        return _dedupe_prompt_phrases(existing)
    if canon_clean.lower() in existing.lower():
        return _dedupe_prompt_phrases(existing)
    return _dedupe_prompt_phrases(f"{existing}, {canon_clean}")


_STAGE_DIRECTION_BALLOON_RE = re.compile(
    r"^\s*(?:\(([^()]{1,120})\)|\[([^\[\]]{1,120})\])\s*$"
)

_GAZE_TARGET_RE = re.compile(
    r"\b(?:looking\s+at|staring\s+at|glancing\s+at|watching|thinking\s+(?:of|about)|hearing|listening\s+to|eyes\s+on|facing)\s+[a-z0-9_-]+\b"
)


_GROUP_CAST_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "old",
        "new",
        "big",
        "small",
        "little",
        "young",
        "baby",
        "mama",
        "papa",
        "mother",
        "father",
        "first",
        "second",
        "third",
        "one",
        "two",
        "three",
        "mr",
        "mrs",
        "ms",
        "dr",
        "sir",
        "lady",
        "king",
        "queen",
        "boy",
        "girl",
        "man",
        "woman",
    }
)


def _plural_group_forms(token: str) -> list[str]:
    low = token.strip().lower()
    if not low:
        return []
    forms: list[str] = []
    if low.endswith(("s", "x", "z", "ch", "sh")):
        forms.append(f"{low}es")
    elif len(low) >= 2 and low.endswith("y") and low[-2] not in "aeiou":
        forms.append(f"{low[:-1]}ies")
    else:
        forms.append(f"{low}s")
        forms.append(f"{low}es")
    return forms


def _infer_cast_ids_for_slot(
    slot: Slot,
    project: Any,
    *,
    allow_environment: bool = False,
) -> list[str]:
    """Infer matching CastMember IDs from chunks[:3] and spoken dialogue when cast binding was omitted."""
    if slot.panel_type == "environment" and not allow_environment:
        return []
    cast_map = getattr(project, "cast", None) or {}
    if not cast_map:
        return []
    speakers = [
        str(b.speaker or "").strip().lower()
        for b in slot.balloons
        if str(b.speaker or "").strip()
        and str(b.speaker or "").strip().lower() not in {"caption", "narrator", "system"}
    ]
    chunk_text = " ".join(str(c or "") for c in slot.chunks[:3]).lower()
    cleaned_chunks = _GAZE_TARGET_RE.sub(" ", chunk_text)
    inferred: list[str] = []
    group_members: dict[str, list[str]] = {}

    for member in cast_map.values():
        mid = str(getattr(member, "id", "") or "").strip()
        mname = str(getattr(member, "name", "") or "").strip()
        if not mid:
            continue
        candidates = {mid.lower(), mid.lower().replace("_", " "), mid.lower().replace("-", " ")}
        token_sources = [mid.lower()]
        if mname:
            name_low = mname.lower()
            candidates.add(name_low)
            paren_clean = re.sub(r"\([^)]*\)", " ", name_low).strip()
            if paren_clean:
                candidates.add(paren_clean)
                token_sources.append(paren_clean)
        member_tokens: set[str] = set()
        for src in token_sources:
            for tok in re.split(r"[^a-z0-9]+", src):
                if len(tok) >= 3 and not tok.isdigit() and tok not in _GROUP_CAST_STOPWORDS:
                    member_tokens.add(tok)
        for tok in sorted(member_tokens):
            mids = group_members.setdefault(tok, [])
            if mid not in mids:
                mids.append(mid)

        matched = False
        for cand in candidates:
            cand = cand.strip()
            if len(cand) < 2:
                continue
            if any(cand == sp or cand in sp for sp in speakers):
                matched = True
                break
            if re.search(rf"\b{re.escape(cand)}\b", cleaned_chunks):
                matched = True
                break
        if matched and mid not in inferred:
            inferred.append(mid)

    if not _EXPLICIT_NO_SUBJECT_RE.search(chunk_text) and not _EXPLICIT_EMPTY_ENV_RE.search(
        chunk_text
    ):
        for tok, mids in group_members.items():
            if len(mids) < 2:
                continue
            for plural in _plural_group_forms(tok):
                non_possessive_chunks = re.sub(
                    rf"\b{re.escape(plural)}['’](?:s\b)?", " ", cleaned_chunks
                )
                in_chunks = bool(
                    re.search(rf"\b{re.escape(plural)}\b", non_possessive_chunks)
                )
                in_speakers = any(
                    re.search(
                        rf"\b{re.escape(plural)}\b",
                        re.sub(rf"\b{re.escape(plural)}['’](?:s\b)?", " ", sp),
                    )
                    for sp in speakers
                )
                if in_chunks or in_speakers:
                    for mid in mids:
                        if mid not in inferred:
                            inferred.append(mid)
                    break

    return inferred


def _should_promote_environment_slot(
    cur: dict[str, Any],
    project: Any | None,
) -> tuple[bool, list[str]]:
    """Return `(True, inferred_cast)` when an 'environment' slot actually depicts characters."""
    chunks = [str(c or "") for c in (cur.get("chunks") or ["", "", "", ""])[:4]]
    joined_all = " ".join(chunks)
    if _EXPLICIT_NO_SUBJECT_RE.search(joined_all):
        return False, []

    inferred_cast: list[str] = []
    if project is not None:
        temp_slot = Slot.model_validate(cur)
        inferred_cast = _infer_cast_ids_for_slot(temp_slot, project, allow_environment=True)
    if inferred_cast:
        return True, inferred_cast

    if not _EXPLICIT_EMPTY_ENV_RE.search(joined_all):
        c0_to_c2 = _CHAR_SUBJECT_RE.sub("", " ".join(chunks[:3]))
        if _CHAR_ACTION_OR_FIGURE_RE.search(c0_to_c2):
            return True, []

    return False, []


def _apply_slot_patch_to_slot(
    slot: Slot,
    patch: dict[str, Any],
    project: Any | None = None,
) -> tuple[Slot, dict[str, Any]]:
    if patch.get("model") is not None and _is_video_model(str(patch["model"])):
        raise ValueError(f"Video model {patch['model']!r} is rejected for still panel rendering")

    cur = slot.model_dump(mode="python")
    changed: dict[str, Any] = {}

    if "panel_type" in patch and patch["panel_type"] is not None:
        cur["panel_type"] = str(patch["panel_type"])
        changed["panel_type"] = cur["panel_type"]

    if "shot_scale" in patch and patch["shot_scale"] is not None:
        raw_scale = patch["shot_scale"]
        norm_scale = (
            raw_scale.strip().lower().replace("-", "_").replace(" ", "_")
            if isinstance(raw_scale, str)
            else raw_scale
        )
        cur["shot_scale"] = norm_scale
        changed["shot_scale"] = norm_scale

    # Chunks: support full `chunks` / `positive_chunks` OR partial `chunk1..chunk4`
    chunks = list(cur.get("chunks") or ["", "", "", ""])
    while len(chunks) < 4:
        chunks.append("")
    full_chunks = patch.get("chunks") if "chunks" in patch else patch.get("positive_chunks")
    if full_chunks is not None:
        if isinstance(full_chunks, str):
            norm_chunks = [full_chunks, "", "", ""]
        elif isinstance(full_chunks, (list, tuple)) and len(full_chunks) >= 1:
            raw_list = [str(x or "") for x in full_chunks]
            if len(raw_list) <= 4:
                norm_chunks = raw_list + [""] * (4 - len(raw_list))
            else:
                tail = ", ".join(p.strip() for p in raw_list[3:] if p.strip())
                norm_chunks = [raw_list[0], raw_list[1], raw_list[2], tail]
        else:
            raise ValueError("chunks must be a 4-element list")
        chunks = [_dedupe_prompt_phrases(x) for x in norm_chunks]
        changed["chunks"] = list(chunks)

    chunk_map = (
        (0, ("chunk1_identity",)),
        (1, ("chunk2_wardrobe",)),
        (2, ("chunk3_accessories", "chunk3_action")),
        (3, ("chunk4_environment",)),
    )
    for idx, keys in chunk_map:
        for k in keys:
            if k in patch and patch[k] is not None:
                chunks[idx] = _dedupe_prompt_phrases(str(patch[k]))
                changed[f"chunk{idx + 1}"] = chunks[idx]
                break
    cur["chunks"] = chunks

    if "negative_prompt" in patch and patch["negative_prompt"] is not None:
        cur["negative_prompt"] = _dedupe_prompt_phrases(str(patch["negative_prompt"]))
        changed["negative_prompt"] = cur["negative_prompt"]
    if "append_negative" in patch and patch["append_negative"]:
        cur["negative_prompt"] = _dedupe_prompt_phrases(
            f"{cur.get('negative_prompt') or UNIVERSAL_NEGATIVE}, {patch['append_negative']}"
        )
        changed["negative_prompt"] = cur["negative_prompt"]

    if "lora_name" in patch:
        raw_lora = patch["lora_name"]
        cur["lora_name"] = str(raw_lora).strip() or None if raw_lora is not None else None
        changed["lora_name"] = cur["lora_name"]
    if "lora_strength" in patch and patch["lora_strength"] is not None:
        cur["lora_strength"] = _coerce_strict_float(
            patch["lora_strength"], field_name="lora_strength"
        )
        changed["lora_strength"] = cur["lora_strength"]

    if "character_profile_ids" in patch and patch["character_profile_ids"] is not None:
        if not isinstance(patch["character_profile_ids"], (list, tuple, set)):
            raise ValueError("character_profile_ids must be a list of strings")
        cur["character_profile_ids"] = [str(x) for x in patch["character_profile_ids"]]
        changed["character_profile_ids"] = cur["character_profile_ids"]
    elif "character_profile_id" in patch and patch["character_profile_id"] is not None:
        cid = str(patch["character_profile_id"]).strip()
        cur["character_profile_ids"] = [cid] if cid else []
        changed["character_profile_ids"] = cur["character_profile_ids"]

    if "character_states" in patch and patch["character_states"] is not None:
        raw_cs = patch["character_states"]
        if not isinstance(raw_cs, dict):
            raise ValueError("character_states must be an object mapping profile_id -> state_id")
        cleaned_cs: dict[str, str] = {}
        for k, v in raw_cs.items():
            ck = str(k or "").strip()
            cv = str(v or "").strip() if v is not None else ""
            if ck and cv:
                cleaned_cs[ck] = cv
        cur["character_states"] = cleaned_cs
        changed["character_states"] = dict(cleaned_cs)

    if "reference_images" in patch and patch["reference_images"] is not None:
        if not isinstance(patch["reference_images"], (list, tuple, set)):
            raise ValueError("reference_images must be a list of strings")
        cur["reference_images"] = [str(x) for x in patch["reference_images"]]
        changed["reference_images"] = cur["reference_images"]
    elif "append_reference_images" in patch and patch["append_reference_images"]:
        if not isinstance(patch["append_reference_images"], (list, tuple, set)):
            raise ValueError("append_reference_images must be a list of strings")
        existing_refs = list(cur.get("reference_images") or [])
        for r in patch["append_reference_images"]:
            rs = str(r)
            if rs not in existing_refs:
                existing_refs.append(rs)
        cur["reference_images"] = existing_refs
        changed["reference_images"] = existing_refs

    for scalar_key in ("engine_id", "model", "sampler", "location_id"):
        if scalar_key in patch:
            val = patch[scalar_key]
            cur[scalar_key] = str(val).strip() or None if val is not None else None
            changed[scalar_key] = cur[scalar_key]

    for num_key in ("seed", "steps", "cfg_scale", "clip_skip", "shift"):
        if num_key in patch:
            cur[num_key] = patch[num_key]
            changed[num_key] = patch[num_key]

    if "crop_center" in patch and patch["crop_center"] is not None:
        raw_cc = patch["crop_center"]
        if isinstance(raw_cc, (list, tuple)) and len(raw_cc) >= 2:
            raw_cc = [raw_cc[0], raw_cc[1]]
        cur["crop_center"] = raw_cc
        changed["crop_center"] = raw_cc

    stage_captions: list[dict[str, Any]] = []
    if patch.get("clear_dialogue"):
        cur["balloons"] = []
        changed["balloons"] = []
    else:
        raw_bal = patch.get("balloons") if "balloons" in patch else patch.get("dialogue")
        if raw_bal is not None:
            cur["balloons"] = [b.model_dump(mode="python") for b in _coerce_balloons(raw_bal)]
            changed["balloons"] = len(cur["balloons"])
        if patch.get("append_dialogue"):
            cur["balloons"] = list(cur.get("balloons") or []) + [
                b.model_dump(mode="python") for b in _coerce_balloons(patch["append_dialogue"])
            ]
            changed["balloons"] = len(cur["balloons"])
        if raw_bal is not None or patch.get("append_dialogue"):
            kept_balloons: list[dict[str, Any]] = []
            for bdict in cur.get("balloons") or []:
                btext = str(bdict.get("text") or "").strip()
                bspeaker = str(bdict.get("speaker") or "").strip().lower()
                if bspeaker in {"caption", "narrator", "narration", "voiceover", "voice-over"}:
                    if btext:
                        pos = str(bdict.get("position") or "top-left")
                        stage_captions.append(
                            Caption(text=btext, style="narration", position=pos).model_dump(mode="python")
                        )
                    continue
                match = _STAGE_DIRECTION_BALLOON_RE.match(btext)
                if match:
                    inner = (match.group(1) or match.group(2) or "").strip()
                    if inner:
                        pos = str(bdict.get("position") or "top-left")
                        stage_captions.append(
                            Caption(text=inner, style="narration", position=pos).model_dump(mode="python")
                        )
                    continue
                kept_balloons.append(bdict)
            if len(kept_balloons) != len(cur.get("balloons") or []):
                cur["balloons"] = kept_balloons
                changed["balloons"] = len(kept_balloons)

    if "captions" in patch and patch["captions"] is not None:
        cur["captions"] = [c.model_dump(mode="python") for c in _coerce_captions(patch["captions"])]
        changed["captions"] = len(cur["captions"])
    if stage_captions:
        existing_caps = list(cur.get("captions") or [])
        seen_cap_texts = {str(c.get("text") or "").strip().lower() for c in existing_caps}
        for sc in stage_captions:
            sc_key = str(sc.get("text") or "").strip().lower()
            if sc_key and sc_key not in seen_cap_texts:
                existing_caps.append(sc)
                seen_cap_texts.add(sc_key)
        cur["captions"] = existing_caps
        changed["captions"] = len(existing_caps)

    if "sfx" in patch and patch["sfx"] is not None:
        cur["sfx"] = [s.model_dump(mode="python") for s in _coerce_sfx(patch["sfx"])]
        changed["sfx"] = len(cur["sfx"])

    if "breakout_edges" in patch and patch["breakout_edges"] is not None:
        raw_edges = patch["breakout_edges"]
        if isinstance(raw_edges, (list, tuple)):
            clean_edges = [
                str(e).strip().lower()
                for e in raw_edges
                if str(e).strip().lower() in {"top", "bottom", "left", "right"}
            ]
            cur["breakout_edges"] = clean_edges
            changed["breakout_edges"] = clean_edges
            if clean_edges and float(cur.get("breakout_strength") or 0.0) <= 0.01 and "breakout_strength" not in patch:
                cur["breakout_strength"] = 0.72
                changed["breakout_strength"] = 0.72
            elif not clean_edges and "breakout_strength" not in patch:
                cur["breakout_strength"] = 0.0
    if "breakout_strength" in patch and patch["breakout_strength"] is not None:
        bs = max(0.0, min(1.0, _coerce_strict_float(patch["breakout_strength"], field_name="breakout_strength")))
        cur["breakout_strength"] = bs
        changed["breakout_strength"] = bs
    if "breakout_mask_path" in patch:
        raw_bm = patch["breakout_mask_path"]
        cur["breakout_mask_path"] = str(raw_bm).strip() or None if raw_bm is not None else None
        changed["breakout_mask_path"] = cur["breakout_mask_path"]

    patch_sets_subject_or_dialogue = any(
        k in patch and patch[k] is not None
        for k in (
            "chunks",
            "positive_chunks",
            "chunk1_identity",
            "chunk2_wardrobe",
            "chunk3_accessories",
            "chunk3_action",
            "balloons",
            "dialogue",
            "append_dialogue",
        )
    )
    if cur.get("panel_type") == "environment":
        should_promote, inferred_cast = (
            _should_promote_environment_slot(cur, project)
            if patch_sets_subject_or_dialogue
            else (False, [])
        )
        if should_promote:
            cur["panel_type"] = "character"
            changed["panel_type"] = "character"
            if inferred_cast and not cur.get("character_profile_ids"):
                cur["character_profile_ids"] = list(inferred_cast)
                changed["character_profile_ids"] = list(inferred_cast)
            if cur.get("negative_prompt"):
                cur["negative_prompt"] = _strip_no_humans_from_negative(str(cur["negative_prompt"]))
                if "negative_prompt" in changed:
                    changed["negative_prompt"] = cur["negative_prompt"]
        else:
            _sanitize_environment_slot(cur)
    elif cur.get("negative_prompt"):
        cur["negative_prompt"] = _strip_no_humans_from_negative(str(cur["negative_prompt"]))
        if "negative_prompt" in changed:
            changed["negative_prompt"] = cur["negative_prompt"]

    if (
        cur.get("panel_type") != "environment"
        and project is not None
        and patch_sets_subject_or_dialogue
        and "character_profile_ids" not in patch
        and "character_profile_id" not in patch
    ):
        inferred_group = _infer_cast_ids_for_slot(Slot.model_validate(cur), project)
        if inferred_group:
            merged_ids = list(cur.get("character_profile_ids") or [])
            added = False
            for mid in inferred_group:
                if mid not in merged_ids:
                    merged_ids.append(mid)
                    added = True
            if added:
                cur["character_profile_ids"] = merged_ids
                changed["character_profile_ids"] = merged_ids

    validated = Slot.model_validate(cur)
    return validated, changed


def _collect_used_panel_ids(project: ProjectState) -> set[str]:
    return {
        slot.panel_id
        for p in project.pages
        for slot in p.slots.values()
        if slot.panel_id
    }


def _renumber_preserving_all_panel_ids(project: ProjectState) -> None:
    for idx, page in enumerate(project.pages, start=1):
        if page.page_number != idx:
            page.composite_path = None
            page.page_number = idx


def _renumber_after_delete(project: ProjectState) -> None:
    used_ids: set[str] = set()
    for page in project.pages:
        for sid, slot in page.slots.items():
            if slot.panel_id and (
                _slot_has_art_or_lock(slot) or slot.panel_id != f"p{page.page_number}_{sid}"
            ):
                used_ids.add(slot.panel_id)

    for new_idx, page in enumerate(project.pages, start=1):
        old_num = page.page_number
        page.page_number = new_idx
        if old_num != new_idx:
            page.composite_path = None
        for sid, slot in page.slots.items():
            if _slot_has_art_or_lock(slot) and slot.panel_id:
                continue
            if not slot.panel_id or slot.panel_id == f"p{old_num}_{sid}":
                cand = f"p{new_idx}_{sid}"
                while cand in used_ids:
                    cand = f"p{new_idx}_{sid}_{uuid4().hex[:4]}"
                slot.panel_id = cand
                used_ids.add(cand)
            else:
                used_ids.add(slot.panel_id)


def _apply_cover_meta_patch(page: Page, raw_cm: Any, project: ProjectState) -> None:
    if isinstance(raw_cm, CoverMeta):
        patch_dict = raw_cm.model_dump(mode="python")
    elif isinstance(raw_cm, dict):
        patch_dict = dict(raw_cm)
    else:
        raise ValueError("cover_meta must be an object")

    base = (
        page.cover_meta.model_dump(mode="python")
        if page.cover_meta is not None
        else CoverMeta(
            cover_title=project.title,
            cover_subtitle=project.subtitle,
            issue_badge=project.issue_badge,
            synopsis=project.synopsis or CoverMeta().synopsis,
        ).model_dump(mode="python")
    )
    base.update(patch_dict)
    page.cover_meta = CoverMeta.model_validate(base)


def _coerce_strict_int(
    raw_val: Any,
    *,
    field_name: str,
    default: int | None = None,
    min_value: int | None = None,
    max_value: int | None = None,
    allow_whole_float: bool = False,
) -> int:
    """Convert raw value to int, rejecting bool/non-integer types with ValueError."""
    if raw_val is None:
        if default is None:
            raise ValueError(f"{field_name} is required")
        val = default
    elif isinstance(raw_val, bool):
        raise ValueError(f"{field_name} must be an integer, not boolean")
    elif isinstance(raw_val, int):
        val = raw_val
    elif isinstance(raw_val, float):
        if not allow_whole_float or not math.isfinite(raw_val) or not raw_val.is_integer():
            raise ValueError(f"Invalid {field_name}: {raw_val!r}")
        val = int(raw_val)
    elif isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            raise ValueError(f"{field_name} cannot be empty")
        try:
            val = int(text)
        except ValueError as exc:
            raise ValueError(f"Invalid {field_name}: {raw_val!r}") from exc
    else:
        raise ValueError(
            f"{field_name} must be an integer, got {type(raw_val).__name__}"
        )
    if min_value is not None and val < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}, got {val}")
    return val


def _coerce_strict_float(
    raw_val: Any,
    *,
    field_name: str,
    default: float | None = None,
) -> float:
    """Convert raw value to finite float, rejecting bool and containers with ValueError."""
    if raw_val is None:
        if default is None:
            raise ValueError(f"{field_name} is required")
        val = default
    elif isinstance(raw_val, bool):
        raise ValueError(f"{field_name} must be a number, not boolean")
    elif isinstance(raw_val, (int, float)):
        val = float(raw_val)
    elif isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            raise ValueError(f"{field_name} cannot be empty")
        try:
            val = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid {field_name}: {raw_val!r}") from exc
    else:
        raise ValueError(
            f"{field_name} must be a number, got {type(raw_val).__name__}"
        )
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {raw_val!r}")
    return val


def _coerce_page_number(
    raw_pnum: Any,
    *,
    default: int = 1,
    min_value: int | None = None,
) -> int:
    """Convert raw page_number to int, rejecting bool/non-integer containers with ValueError."""
    return _coerce_strict_int(
        raw_pnum,
        field_name="page_number",
        default=default,
        min_value=min_value,
        allow_whole_float=True,
    )


def _apply_template_switch_in_place(
    project: ProjectState,
    page_number: int,
    new_tpl_raw: str,
) -> Page:
    new_tpl = resolve_template_id(new_tpl_raw)
    if page_number < 1 or page_number > len(project.pages):
        raise SlotNotFoundError(f"Page {page_number} not found")
    page = project.pages[page_number - 1]
    used_ids = _collect_used_panel_ids(project)
    tpl_meta = KOMA_TEMPLATES[new_tpl]
    new_slots: dict[str, Slot] = {}
    for sid in tpl_meta["slot_ids"]:
        if sid in page.slots:
            new_slots[sid] = page.slots[sid]
        else:
            cand = f"p{page.page_number}_{sid}"
            while cand in used_ids:
                cand = f"p{page.page_number}_{sid}_{uuid4().hex[:4]}"
            used_ids.add(cand)
            new_slots[sid] = Slot(slot_id=sid, panel_id=cand)
    page.template_id = new_tpl  # type: ignore[assignment]
    page.slots = new_slots
    page.composite_path = None
    if tpl_meta.get("is_cover") and page.cover_meta is None:
        page.cover_meta = CoverMeta(
            cover_title=project.title,
            cover_subtitle=project.subtitle,
            issue_badge=project.issue_badge,
            synopsis=project.synopsis or CoverMeta().synopsis,
        )
    return page


# ---------------------------------------------------------------------------
# In-Memory State Mutator (shared by staging on working_project & apply)
# ---------------------------------------------------------------------------


_VALID_LORA_EXTS: tuple[str, ...] = (".ckpt", ".safetensors", ".pt", ".bin", ".gguf")


def _get_installed_lora_names(
    config_manager: ConfigManager | None,
    engine_registry: EngineRegistry | None,
    project: ProjectState | None = None,
) -> list[str] | None:
    """Return installed image LoRA filenames from cached engine inventory, or None if unavailable."""
    if config_manager is None or engine_registry is None:
        return None
    try:
        cfg = config_manager.load()
    except Exception:
        return None
    ordered_engines: list[EngineConfig] = []
    pref_eid = str(project.default_image_engine_id or "").strip() if project is not None else ""
    if pref_eid:
        pref = next((e for e in cfg.engines if e.id == pref_eid and e.enabled), None)
        if pref is not None:
            ordered_engines.append(pref)
    for eng in cfg.engines:
        if eng.enabled and eng.role in {"image", "both"} and eng not in ordered_engines:
            ordered_engines.append(eng)

    for eng in ordered_engines:
        probe = engine_registry.cached_probe(eng)
        inv = probe.inventory if isinstance(probe.inventory, dict) else None
        if not inv or not isinstance(inv.get("loras"), list):
            continue
        names: list[str] = []
        for item in inv["loras"]:
            if isinstance(item, dict):
                fname = str(item.get("file") or item.get("name") or "").strip()
            else:
                fname = str(item or "").strip()
            if fname and fname not in names:
                names.append(fname)
        return names
    return None


def _resolve_beat_template(
    raw_template: Any,
    *,
    scene_header: str = "",
    page_index: int = 0,
    total_pages: int = 1,
    panel_count: int | None = None,
    prev_template: str | None = None,
) -> str:
    cleaned = str(raw_template).strip() if raw_template is not None else ""
    if not cleaned or cleaned.lower() == "auto":
        return recommend_template_for_beat(
            scene_header=scene_header,
            page_index=page_index,
            total_pages=total_pages,
            panel_count=panel_count,
            prev_template=prev_template,
        )
    return resolve_template_id(cleaned)


def _apply_state_mutation_in_place(
    project: ProjectState,
    tool_name: str,
    args: dict[str, Any],
    *,
    config_manager: ConfigManager | None = None,
    installed_loras: list[str] | None = None,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Mutate `project` in place for non-GPU state-mutation tools. Returns result dict."""
    if tool_name == "update_project_metadata":
        changed: dict[str, Any] = {}
        default_chrome = PageChromeConfig()
        was_factory_defaults = (
            project.style_preset is None
            and project.dialogue_font == DEFAULT_DIALOGUE_FONT
            and project.sfx_font == DEFAULT_SFX_FONT
            and project.title_font == DEFAULT_TITLE_FONT
            and project.render_mode == "color"
            and project.page_chrome == default_chrome
        )

        upd_title = "title" in args and args["title"] is not None
        upd_sub = "subtitle" in args and args["subtitle"] is not None
        upd_badge = "issue_badge" in args and args["issue_badge"] is not None
        upd_syn = "synopsis" in args and args["synopsis"] is not None

        if upd_title:
            title_str = str(args["title"]).strip()
            if not title_str:
                raise ValueError("Project title cannot be empty")
            project.title = title_str
            changed["title"] = title_str
        if upd_sub:
            project.subtitle = str(args["subtitle"])
            changed["subtitle"] = project.subtitle
        if upd_badge:
            project.issue_badge = str(args["issue_badge"]).strip() or project.issue_badge
            changed["issue_badge"] = project.issue_badge
        if upd_syn:
            project.synopsis = str(args["synopsis"])
            changed["synopsis"] = project.synopsis
        if "autonomy_level" in args and args["autonomy_level"] is not None:
            lvl = _coerce_strict_int(
                args["autonomy_level"],
                field_name="autonomy_level",
                min_value=1,
                max_value=5,
            )
            project.autonomy_level = lvl  # type: ignore[assignment]
            changed["autonomy_level"] = lvl
        if "render_mode" in args and args["render_mode"] is not None:
            rmode = str(args["render_mode"]).strip().lower()
            if rmode not in {"color", "bw_manga"}:
                raise ValueError("render_mode must be 'color' or 'bw_manga'")
            project.render_mode = rmode  # type: ignore[assignment]
            changed["render_mode"] = rmode
        if "reading_direction" in args and args["reading_direction"] is not None:
            rdir = str(args["reading_direction"]).strip().lower()
            if rdir not in {"ltr", "rtl"}:
                raise ValueError("reading_direction must be 'ltr' or 'rtl'")
            project.reading_direction = rdir  # type: ignore[assignment]
            changed["reading_direction"] = rdir
        if "narrator_voice_description" in args and args["narrator_voice_description"] is not None:
            project.narrator_voice_description = str(args["narrator_voice_description"]).strip()
            changed["narrator_voice_description"] = project.narrator_voice_description

        font_defaults = {
            "dialogue_font": DEFAULT_DIALOGUE_FONT,
            "sfx_font": DEFAULT_SFX_FONT,
            "title_font": DEFAULT_TITLE_FONT,
        }
        for font_field, fallback_font in font_defaults.items():
            if font_field in args and args[font_field] is not None:
                norm_font = normalize_font_id(
                    str(args[font_field]), default=fallback_font, strict=True
                )
                setattr(project, font_field, norm_font)
                changed[font_field] = norm_font

        if "tone_harmonization" in args and args["tone_harmonization"] is not None:
            project.tone_harmonization = bool(args["tone_harmonization"])
            changed["tone_harmonization"] = project.tone_harmonization

        if "page_chrome" in args and args["page_chrome"] is not None:
            raw_pc = args["page_chrome"]
            if not isinstance(raw_pc, dict):
                raise ValueError("page_chrome must be an object")
            merged_pc = project.page_chrome.model_dump()
            merged_pc.update(raw_pc)
            project.page_chrome = PageChromeConfig.model_validate(merged_pc)
            changed["page_chrome"] = project.page_chrome.model_dump()

        preset_applied = False
        has_explicit_preset = "style_preset" in args or "genre" in args
        if has_explicit_preset:
            raw_sp = args.get("style_preset")
            raw_genre = args.get("genre")
            if "style_preset" in args and (raw_sp is None or (isinstance(raw_sp, str) and not raw_sp.strip())) and not (isinstance(raw_genre, str) and raw_genre.strip()):
                project.style_preset = None
                changed["style_preset"] = None
            else:
                preset_query = str(raw_sp if (isinstance(raw_sp, str) and raw_sp.strip()) else (raw_genre or "")).strip()
                resolved_preset = resolve_style_preset(preset_query)
                if resolved_preset is not None:
                    _apply_style_preset_to_project(
                        project, resolved_preset, args=args, changed=changed
                    )
                    preset_applied = True
                elif "style_preset" in args and preset_query:
                    project.style_preset = preset_query
                    changed["style_preset"] = preset_query
        else:
            explicit_style_override = any(
                args.get(k) is not None
                for k in ("dialogue_font", "sfx_font", "title_font", "page_chrome", "render_mode")
            )
            if was_factory_defaults and not explicit_style_override:
                infer_blob = " ".join(
                    str(p).strip()
                    for p in (
                        args.get("synopsis") if upd_syn else project.synopsis,
                        args.get("subtitle") if upd_sub else project.subtitle,
                        args.get("title") if upd_title else project.title,
                    )
                    if str(p or "").strip()
                )
                inferred = _match_style_preset_with_keywords(infer_blob)
                if inferred is not None:
                    _apply_style_preset_to_project(
                        project, inferred, args=args, changed=changed
                    )
                    preset_applied = True

        if args.get("sync_covers", True):
            _sync_cover_pages_metadata(
                project,
                update_title=upd_title,
                update_subtitle=upd_sub,
                update_badge=upd_badge,
                update_synopsis=upd_syn,
                update_accent_color=preset_applied,
            )

        return {
            "ok": True,
            "summary": f"Updated project metadata ({', '.join(changed.keys()) or 'no-op'})",
            "diff_preview": changed,
        }

    if tool_name == "manage_character_profile":
        action = str(args.get("action") or "upsert").strip().lower()
        raw_pid = args.get("profile_id") or args.get("id")
        if not raw_pid and args.get("name"):
            raw_pid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(args["name"]).strip().lower()).strip("_-")
        pid = str(raw_pid or "").strip()
        if not pid:
            raise ValueError("profile_id or name is required")

        def _validate_sheet_paths(raw_sheets: Any) -> tuple[list[str], list[str]]:
            if not isinstance(raw_sheets, (list, tuple)):
                raise ValueError("sheet_paths must be a list of project-relative paths")
            cleaned: list[str] = []
            phantom: list[str] = []
            for item in raw_sheets:
                rel = str(item or "").strip().lstrip("/")
                if not rel:
                    continue
                rel_parts = Path(rel).parts
                if Path(rel).is_absolute() or ".." in rel_parts:
                    raise ValueError(f"Invalid sheet_paths entry {item!r}: escapes project root")
                if project_dir is not None:
                    resolved_sheet = resolve_safe_repo_path(rel, project_dir)
                    if resolved_sheet is None or not resolved_sheet.is_file():
                        phantom.append(rel)
                        continue
                if rel not in cleaned:
                    cleaned.append(rel)
            return cleaned, phantom

        if action == "delete":
            if pid not in project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            del project.cast[pid]
            return {
                "ok": True,
                "summary": f"Deleted cast profile {pid}",
                "diff_preview": {"deleted_profile_id": pid},
            }

        if action == "upsert_state":
            if pid not in project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            member = project.cast[pid]
            sid = str(args.get("state_id") or "").strip()
            if not sid:
                raise ValueError("state_id is required for upsert_state")
            existing_st = member.wardrobe_states.get(sid)
            label = (
                str(
                    args.get("label")
                    if args.get("label") is not None
                    else (existing_st.label if existing_st is not None else sid)
                ).strip()
                or sid
            )
            if args.get("wardrobe") is not None:
                wardrobe_val = str(args["wardrobe"]).strip()
            elif args.get("default_wardrobe") is not None:
                wardrobe_val = str(args["default_wardrobe"]).strip()
            else:
                wardrobe_val = existing_st.wardrobe if existing_st is not None else ""
            accessories_val = (
                str(args["accessories"]).strip()
                if args.get("accessories") is not None
                else (existing_st.accessories if existing_st is not None else "")
            )
            sheet_notes_val = (
                str(args["sheet_notes"]).strip()
                if args.get("sheet_notes") is not None
                else (existing_st.sheet_notes if existing_st is not None else "")
            )
            final_state_sheets = list(existing_st.sheet_paths) if existing_st is not None else []
            phantom_state_sheets: list[str] = []
            if "sheet_paths" in args and args["sheet_paths"] is not None:
                cleaned_s, phantom_state_sheets = _validate_sheet_paths(args["sheet_paths"])
                if cleaned_s or not phantom_state_sheets:
                    final_state_sheets = cleaned_s
            st_obj = CastWardrobeState(
                id=sid,
                label=label,
                wardrobe=wardrobe_val,
                accessories=accessories_val,
                sheet_notes=sheet_notes_val,
                sheet_paths=final_state_sheets,
                latest_sheet_qa=existing_st.latest_sheet_qa if existing_st is not None else None,
            )
            member.wardrobe_states[sid] = st_obj
            diff_state: dict[str, Any] = {
                "profile_id": pid,
                "state_id": sid,
                "label": st_obj.label,
                "wardrobe": st_obj.wardrobe,
                "accessories": st_obj.accessories,
                "sheet_paths": list(st_obj.sheet_paths),
            }
            if phantom_state_sheets:
                diff_state["phantom_sheets_ignored"] = phantom_state_sheets
            out_state: dict[str, Any] = {
                "ok": True,
                "summary": f"{'Updated' if existing_st else 'Added'} wardrobe state {sid!r} ({st_obj.label}) on {member.name} ({pid})",
                "diff_preview": diff_state,
            }
            if not st_obj.sheet_paths:
                out_state["missing_cast_sheet"] = True
                out_state["next_step_hint"] = (
                    f"Stage render_and_composite(action='render_cast_sheet', profile_id={pid!r}, state_id={sid!r}) "
                    f"before rendering panels using this look."
                )
            return out_state

        if action == "delete_state":
            if pid not in project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            member = project.cast[pid]
            sid = str(args.get("state_id") or "").strip()
            if not sid:
                raise ValueError("state_id is required for delete_state")
            if sid not in member.wardrobe_states:
                raise ValueError(f"Wardrobe state {sid!r} not found on character {pid!r}")
            del member.wardrobe_states[sid]
            return {
                "ok": True,
                "summary": f"Deleted wardrobe state {sid!r} from {member.name} ({pid})",
                "diff_preview": {"profile_id": pid, "deleted_state_id": sid},
            }

        if action == "upsert":
            existing = project.cast.get(pid)
            data = existing.model_dump(mode="python") if existing else {"id": pid, "name": pid}
            data["id"] = pid
            prev_wardrobe_states = (
                copy.deepcopy(existing.wardrobe_states) if existing is not None else {}
            )
            prev_sheet_engine_id = existing.sheet_engine_id if existing is not None else None
            prev_sheet_model = existing.sheet_model if existing is not None else None
            if args.get("name") is not None:
                data["name"] = str(args["name"]).strip() or data.get("name") or pid
            if args.get("canonical_hair_lock") is not None:
                data["canonical_hair_lock"] = str(args["canonical_hair_lock"])
            elif args.get("chunk1_identity") is not None:
                data["chunk1_identity"] = str(args["chunk1_identity"])
            if "palette_locks" in args and args["palette_locks"] is not None:
                raw_pal = args["palette_locks"]
                if isinstance(raw_pal, str):
                    data["palette_locks"] = [p.strip() for p in raw_pal.split(",") if p.strip()]
                elif isinstance(raw_pal, (list, tuple, set)):
                    data["palette_locks"] = [str(x).strip() for x in raw_pal if str(x or "").strip()]
                else:
                    raise ValueError("palette_locks must be a list of strings")
            if args.get("negative_hair_bans") is not None:
                if not isinstance(args["negative_hair_bans"], (list, tuple, set)):
                    raise ValueError("negative_hair_bans must be a list of strings")
                data["negative_hair_bans"] = [str(x) for x in args["negative_hair_bans"]]
            if args.get("default_wardrobe") is not None:
                data["default_wardrobe"] = str(args["default_wardrobe"])
            elif args.get("chunk2_wardrobe") is not None:
                data["default_wardrobe"] = str(args["chunk2_wardrobe"])
            if args.get("accessories") is not None:
                data["accessories"] = str(args["accessories"])
            elif args.get("chunk3_accessories") is not None:
                data["accessories"] = str(args["chunk3_accessories"])
            if args.get("voice_description") is not None:
                data["voice_description"] = str(args["voice_description"]).strip()
            for persona_key in (
                "archetype",
                "personality",
                "speech_style",
                "cadence",
                "subtext_avoidance",
                "relationships",
            ):
                if args.get(persona_key) is not None:
                    data[persona_key] = str(args[persona_key]).strip()
            for list_persona_key in ("verbal_habits", "never_says", "sample_lines"):
                if args.get(list_persona_key) is not None:
                    raw_lst = args[list_persona_key]
                    if isinstance(raw_lst, str):
                        data[list_persona_key] = [
                            s.strip() for s in raw_lst.split(",") if s.strip()
                        ]
                    elif isinstance(raw_lst, list):
                        data[list_persona_key] = [
                            str(s).strip() for s in raw_lst if str(s or "").strip()
                        ]
            if args.get("art_style") is not None:
                data["art_style"] = str(args["art_style"]).strip()
            if args.get("sheet_layout") is not None:
                raw_sl = str(args["sheet_layout"]).strip().lower()
                if raw_sl in {"auto", "portrait", "square", "turnaround"}:
                    data["sheet_layout"] = raw_sl
            if args.get("sheet_pose") is not None:
                raw_sp = str(args["sheet_pose"]).strip().lower()
                if raw_sp in {"a_pose", "relaxed_standing", "dynamic"}:
                    data["sheet_pose"] = raw_sp
            if args.get("sheet_notes") is not None:
                data["sheet_notes"] = str(args["sheet_notes"]).strip()
            final_sheet_engine_id = (
                (str(args["sheet_engine_id"]).strip() or None)
                if "sheet_engine_id" in args
                else prev_sheet_engine_id
            )
            final_sheet_model = (
                (str(args["sheet_model"]).strip() or None)
                if "sheet_model" in args
                else prev_sheet_model
            )
            if "wardrobe_states" in args and args["wardrobe_states"] is not None:
                raw_ws = args["wardrobe_states"]
                if not isinstance(raw_ws, dict):
                    raise ValueError("wardrobe_states must be an object mapping state_id -> state")
                parsed_ws: dict[str, CastWardrobeState] = {}
                for ws_key, ws_val in raw_ws.items():
                    clean_k = str(ws_key or "").strip()
                    if not clean_k:
                        continue
                    if isinstance(ws_val, CastWardrobeState):
                        ws_dict = ws_val.model_dump(mode="python")
                    elif isinstance(ws_val, dict):
                        ws_dict = dict(ws_val)
                    else:
                        raise ValueError(f"Invalid wardrobe_states[{clean_k!r}] entry")
                    ws_dict.setdefault("id", clean_k)
                    ws_dict.setdefault("label", clean_k)
                    if ws_dict.get("sheet_paths") is not None:
                        cleaned_ws_paths, _ = _validate_sheet_paths(ws_dict["sheet_paths"])
                        ws_dict["sheet_paths"] = cleaned_ws_paths
                    parsed_ws[clean_k] = CastWardrobeState.model_validate(ws_dict)
                final_wardrobe_states = parsed_ws
            else:
                final_wardrobe_states = prev_wardrobe_states
            lora_ignored_reason: str | None = None
            if "lora_name" in args:
                raw_lora = args["lora_name"]
                clean_lora = str(raw_lora).strip() if raw_lora is not None else ""
                if clean_lora:
                    has_valid_ext = clean_lora.lower().endswith(_VALID_LORA_EXTS)
                    if not has_valid_ext:
                        lora_ignored_reason = (
                            f"Ignored invalid lora_name {clean_lora!r} (expected weight file ending in {_VALID_LORA_EXTS})"
                        )
                        clean_lora = ""
                    elif installed_loras is not None and clean_lora not in installed_loras:
                        lora_ignored_reason = (
                            f"Ignored uninstalled lora_name {clean_lora!r} (not present in engine LoRA inventory)"
                        )
                        clean_lora = ""
                data["lora_name"] = clean_lora or None
                if data["lora_name"] is None and ("lora_strength" not in args or lora_ignored_reason):
                    data["lora_strength"] = 0.0
            if args.get("lora_strength") is not None and lora_ignored_reason is None:
                data["lora_strength"] = _coerce_strict_float(
                    args["lora_strength"], field_name="lora_strength"
                )
            phantom_sheets_ignored: list[str] = []
            if "sheet_paths" in args and args["sheet_paths"] is not None:
                cleaned_sheets, phantom_sheets_ignored = _validate_sheet_paths(args["sheet_paths"])
                if cleaned_sheets or not phantom_sheets_ignored:
                    data["sheet_paths"] = cleaned_sheets
                # If all supplied sheet_paths were phantom/non-existent, preserve any existing valid sheet_paths!

            member = upsert_character_profile(
                project,
                data,
                require_hair_lock=bool(args.get("require_hair_lock", False)),
                require_palette_locks=bool(args.get("require_palette_locks", False)),
                allow_monochrome_palette=True,
            )
            member.wardrobe_states = final_wardrobe_states
            member.sheet_engine_id = final_sheet_engine_id
            member.sheet_model = final_sheet_model
            has_sheet = bool(member.sheet_paths) or any(
                bool(v) for v in (member.variant_sheets or {}).values()
            )
            diff_prev: dict[str, Any] = {
                "profile_id": pid,
                "name": member.name,
                "canonical_hair_lock": member.canonical_hair_lock,
                "palette_locks": list(member.palette_locks),
                "lora_name": member.lora_name,
                "sheet_paths": list(member.sheet_paths),
            }
            if member.wardrobe_states:
                diff_prev["wardrobe_states"] = list(member.wardrobe_states.keys())
            if member.sheet_engine_id is not None:
                diff_prev["sheet_engine_id"] = member.sheet_engine_id
            if member.sheet_model is not None:
                diff_prev["sheet_model"] = member.sheet_model
            if lora_ignored_reason:
                diff_prev["lora_ignored"] = lora_ignored_reason
            if phantom_sheets_ignored:
                diff_prev["phantom_sheets_ignored"] = phantom_sheets_ignored
            out: dict[str, Any] = {
                "ok": True,
                "summary": f"Upserted cast profile {member.name} ({pid})",
                "diff_preview": diff_prev,
            }
            if not has_sheet:
                out["missing_cast_sheet"] = True
                out["next_step_hint"] = (
                    f"Stage render_and_composite(action='render_cast_sheet', profile_id={pid!r}) "
                    f"before rendering panels featuring {member.name}."
                )
            if not str(member.canonical_hair_lock or "").strip():
                out["missing_hair_lock"] = True
                hair_tip = (
                    f" Populate canonical_hair_lock (hair color/style or species appearance) on {member.name!r} "
                    "so Script Lint and multi-panel hair consistency pass."
                )
                out["next_step_hint"] = (str(out.get("next_step_hint") or "") + hair_tip).strip()
            return out

        if action == "apply":
            if pid not in project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            member = project.cast[pid]
            replace_chunks = bool(args.get("replace_chunks", False))
            raw_target_pages = args.get("target_pages")
            if raw_target_pages is not None and not isinstance(raw_target_pages, (list, tuple, set)):
                raise ValueError("target_pages must be a list of integers")
            target_pages = (
                {_coerce_strict_int(x, field_name="target_pages") for x in raw_target_pages}
                if raw_target_pages
                else None
            )
            raw_target_slots = args.get("target_slots")
            if raw_target_slots is not None and not isinstance(raw_target_slots, (list, tuple, set)):
                raise ValueError("target_slots must be a list of slot IDs")
            target_slots = {str(x) for x in raw_target_slots} if raw_target_slots else None
            applied_to: list[str] = []
            for page in project.pages:
                if target_pages is not None and page.page_number not in target_pages:
                    continue
                for sid, slot in page.slots.items():
                    if (
                        target_slots is not None
                        and sid not in target_slots
                        and slot.panel_id not in target_slots
                    ):
                        continue
                    if slot.panel_type == "environment":
                        continue
                    existing_ids = list(slot.character_profile_ids or [])
                    merged_ids = (
                        [pid]
                        if replace_chunks
                        else existing_ids + ([pid] if pid not in existing_ids else [])
                    )
                    patch_data: dict[str, Any] = {
                        "character_profile_ids": merged_ids,
                    }
                    existing_chunks = list(slot.chunks or ["", "", "", ""])
                    while len(existing_chunks) < 4:
                        existing_chunks.append("")
                    if member.canonical_hair_lock:
                        patch_data["chunk1_identity"] = _merge_cast_chunk(
                            existing_chunks[0],
                            f"{member.name}, {member.canonical_hair_lock}",
                            replace=replace_chunks,
                        )
                    if member.default_wardrobe:
                        patch_data["chunk2_wardrobe"] = _merge_cast_chunk(
                            existing_chunks[1],
                            member.default_wardrobe,
                            replace=replace_chunks,
                        )
                    if member.accessories:
                        patch_data["chunk3_accessories"] = _merge_cast_chunk(
                            existing_chunks[2],
                            member.accessories,
                            replace=replace_chunks,
                        )
                    if member.lora_name:
                        patch_data["lora_name"] = member.lora_name
                        patch_data["lora_strength"] = member.lora_strength
                    new_slot, _ = _apply_slot_patch_to_slot(slot, patch_data, project=project)
                    page.slots[sid] = new_slot
                    applied_to.append(f"p{page.page_number}_{sid}")
            has_sheet = bool(member.sheet_paths) or any(
                bool(v) for v in (member.variant_sheets or {}).values()
            )
            out_apply: dict[str, Any] = {
                "ok": True,
                "summary": f"Applied cast profile {pid} to {len(applied_to)} slots",
                "diff_preview": {"profile_id": pid, "applied_slots": applied_to},
            }
            if not has_sheet:
                out_apply["missing_cast_sheet"] = True
                out_apply["next_step_hint"] = (
                    f"Stage render_and_composite(action='render_cast_sheet', profile_id={pid!r}) "
                    f"before rendering panels featuring {member.name}."
                )
            return out_apply

        raise ValueError(f"Unsupported manage_character_profile action: {action!r}")

    if tool_name == "plan_chapter_outline":
        raw_scenes = args.get("scenes")
        if not isinstance(raw_scenes, list) or len(raw_scenes) == 0:
            raise ValueError("plan_chapter_outline requires a non-empty 'scenes' list")
        built_scenes: list[ChapterSceneBeat] = []
        for idx, raw_sc in enumerate(raw_scenes, start=1):
            if not isinstance(raw_sc, dict):
                raise ValueError("Each scene in plan_chapter_outline must be an object")
            sc_dict = dict(raw_sc)
            if not str(sc_dict.get("scene_id") or "").strip():
                sc_dict["scene_id"] = f"sc_{idx}_{uuid4().hex[:4]}"
            built_scenes.append(ChapterSceneBeat.model_validate(sc_dict))
        replace_flag = bool(args.get("replace", True))
        if replace_flag:
            project.chapter_outline = built_scenes
        else:
            project.chapter_outline.extend(built_scenes)
        return {
            "ok": True,
            "summary": f"Planned chapter outline with {len(project.chapter_outline)} scene(s)",
            "scene_count": len(project.chapter_outline),
            "diff_preview": {
                "replace": replace_flag,
                "scene_count": len(project.chapter_outline),
                "scenes": [f"{s.title} (p{s.page_start}-p{s.page_end})" for s in built_scenes],
            },
        }

    if tool_name == "manage_location_bible":
        action = str(args.get("action") or "upsert").strip().lower()
        raw_lid = args.get("location_id") or args.get("id")
        if not raw_lid and args.get("name"):
            raw_lid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(args["name"]).strip().lower()).strip("_-")
        lid = str(raw_lid or "").strip()
        if not lid:
            raise ValueError("location_id or name is required")

        if action == "delete":
            if lid not in project.locations:
                raise ValueError(f"Location profile {lid!r} not found")
            del project.locations[lid]
            for pg in project.pages:
                for sl in pg.slots.values():
                    if sl.location_id == lid:
                        sl.location_id = None
            return {
                "ok": True,
                "summary": f"Deleted location profile {lid}",
                "diff_preview": {"deleted_location_id": lid},
            }

        if action == "upsert":
            existing = project.locations.get(lid)
            data = existing.model_dump(mode="python") if existing else {"id": lid, "name": lid}
            if args.get("name") is not None:
                data["name"] = str(args["name"]).strip() or data.get("name") or lid
            if args.get("visual_description") is not None:
                data["visual_description"] = str(args["visual_description"]).strip()
            if args.get("lighting_mood") is not None:
                data["lighting_mood"] = str(args["lighting_mood"]).strip()
            if args.get("ambient_mood") is not None:
                data["ambient_mood"] = str(args["ambient_mood"]).strip()
            if args.get("art_style") is not None:
                data["art_style"] = str(args["art_style"]).strip()
            if args.get("notes") is not None:
                data["notes"] = str(args["notes"]).strip()
            loc_obj = LocationProfile.model_validate(data)
            project.locations[lid] = loc_obj
            need_hint = (
                f" Stage render_and_composite(action='render_location_sheet', location_id={lid!r}) "
                f"if an establishing plate is needed."
                if not loc_obj.sheet_paths
                else ""
            )
            return {
                "ok": True,
                "summary": f"{'Updated' if existing else 'Created'} location {loc_obj.name} ({lid}).{need_hint}",
                "diff_preview": {"location_id": lid, "name": loc_obj.name},
            }

        if action == "bind":
            if lid not in project.locations:
                raise ValueError(f"Location profile {lid!r} not found")
            pnum = _coerce_page_number(args.get("page_number"))
            if pnum < 1 or pnum > len(project.pages):
                raise SlotNotFoundError(f"Page {pnum} not found")
            page = project.pages[pnum - 1]
            raw_sid = str(args.get("slot_id") or "all").strip()
            if raw_sid == "all":
                target_sids = list(page.slots.keys())
            else:
                if raw_sid not in page.slots:
                    m = next((s for s in page.slots.values() if s.panel_id == raw_sid), None)
                    if m is None:
                        raise SlotNotFoundError(f"Slot {raw_sid!r} not found on page {pnum}")
                    raw_sid = m.slot_id
                target_sids = [raw_sid]
            for sid in target_sids:
                page.slots[sid].location_id = lid
            return {
                "ok": True,
                "summary": f"Bound location {lid} to p{pnum} ({','.join(target_sids)})",
                "diff_preview": {"location_id": lid, "page_number": pnum, "slots": target_sids},
            }

        raise ValueError(f"Unsupported manage_location_bible action: {action!r}")

    if tool_name == "update_continuity_ledger":
        cur_cont = project.continuity.model_dump(mode="python")
        changed_keys: list[str] = []
        if args.get("current_time_of_day") is not None:
            cur_cont["current_time_of_day"] = str(args["current_time_of_day"]).strip()
            changed_keys.append("current_time_of_day")
        if args.get("weather") is not None:
            cur_cont["weather"] = str(args["weather"]).strip()
            changed_keys.append("weather")
        if "active_location_id" in args:
            raw_alid = args["active_location_id"]
            cur_cont["active_location_id"] = str(raw_alid).strip() or None if raw_alid is not None else None
            changed_keys.append("active_location_id")
        if isinstance(args.get("character_states"), dict):
            merged_cs = dict(cur_cont.get("character_states") or {})
            for k, v in args["character_states"].items():
                clean_k = str(k or "").strip()
                if clean_k:
                    merged_cs[clean_k] = str(v or "").strip()
            cur_cont["character_states"] = merged_cs
            changed_keys.append("character_states")
        if isinstance(args.get("replace_plot_facts"), list):
            cur_cont["plot_facts"] = [
                str(x).strip() for x in args["replace_plot_facts"] if str(x or "").strip()
            ]
            changed_keys.append("plot_facts")
        elif isinstance(args.get("add_plot_facts"), list):
            existing_facts = list(cur_cont.get("plot_facts") or [])
            seen_facts = {f.lower() for f in existing_facts}
            for item in args["add_plot_facts"]:
                txt = str(item or "").strip()
                if txt and txt.lower() not in seen_facts:
                    seen_facts.add(txt.lower())
                    existing_facts.append(txt)
            cur_cont["plot_facts"] = existing_facts
            changed_keys.append("plot_facts")
        if args.get("last_updated_page") is not None:
            cur_cont["last_updated_page"] = _coerce_page_number(args["last_updated_page"])
            changed_keys.append("last_updated_page")
        project.continuity = ContinuityState.model_validate(cur_cont)
        return {
            "ok": True,
            "summary": f"Updated continuity ledger ({', '.join(changed_keys) or 'no-op'})",
            "diff_preview": {"changed": changed_keys, "last_updated_page": project.continuity.last_updated_page},
        }

    if tool_name == "manage_worldbook":
        action = str(args.get("action") or "upsert").strip().lower()
        entry_id = str(args.get("entry_id") or args.get("id") or "").strip()
        raw_title = str(args.get("title") or "").strip()
        entries = list(project.worldbook or [])

        idx: int | None = None
        if entry_id:
            idx = next((i for i, e in enumerate(entries) if e.id == entry_id), None)
        elif raw_title:
            idx = next(
                (i for i, e in enumerate(entries) if e.title.strip().lower() == raw_title.lower()),
                None,
            )

        if action == "delete":
            if idx is None:
                raise ValueError(f"Worldbook entry {entry_id or raw_title!r} not found")
            removed = entries.pop(idx)
            project.worldbook = entries
            return {
                "ok": True,
                "summary": f"Deleted worldbook entry '{removed.title}'",
                "diff_preview": {"deleted_entry_id": removed.id, "title": removed.title},
            }

        if action == "toggle":
            if idx is None:
                raise ValueError(f"Worldbook entry {entry_id or raw_title!r} not found")
            target_e = entries[idx].model_copy(deep=True)
            if args.get("enabled") is not None:
                target_e.enabled = bool(args["enabled"])
            else:
                target_e.enabled = not target_e.enabled
            if args.get("always_on") is not None:
                target_e.always_on = bool(args["always_on"])
            entries[idx] = target_e
            project.worldbook = entries
            return {
                "ok": True,
                "summary": f"{'Enabled' if target_e.enabled else 'Disabled'} worldbook entry '{target_e.title}'",
                "diff_preview": {"entry_id": target_e.id, "enabled": target_e.enabled, "always_on": target_e.always_on},
            }

        if action == "upsert":
            base = entries[idx].model_dump(mode="python") if idx is not None else {}
            if entry_id:
                base["id"] = entry_id
            elif "id" not in base:
                base["id"] = f"wb_{uuid4().hex[:8]}"
            if raw_title:
                base["title"] = raw_title
            if args.get("category") is not None:
                base["category"] = str(args["category"]).strip().lower()
            if "keywords" in args and args["keywords"] is not None:
                base["keywords"] = args["keywords"]
            if args.get("always_on") is not None:
                base["always_on"] = bool(args["always_on"])
            if args.get("enabled") is not None:
                base["enabled"] = bool(args["enabled"])
            if args.get("priority") is not None:
                base["priority"] = _coerce_strict_int(args["priority"], field_name="priority")
            if args.get("content") is not None:
                base["content"] = str(args["content"])
            entry_obj = WorldbookEntry.model_validate(base)
            if idx is not None:
                entries[idx] = entry_obj
                verb = "Updated"
            else:
                entries.append(entry_obj)
                verb = "Added"
            project.worldbook = entries[:60]
            return {
                "ok": True,
                "summary": f"{verb} worldbook entry '{entry_obj.title}'",
                "diff_preview": {
                    "entry_id": entry_obj.id,
                    "title": entry_obj.title,
                    "category": entry_obj.category,
                    "always_on": entry_obj.always_on,
                    "keywords": list(entry_obj.keywords),
                },
            }

        raise ValueError(f"Unsupported manage_worldbook action: {action!r}")

    if tool_name == "plan_issue_pages":
        raw_pages = args.get("pages")
        if not isinstance(raw_pages, list) or len(raw_pages) == 0:
            raise ValueError("plan_issue_pages requires a non-empty 'pages' list")
        replace_existing = bool(args.get("replace_existing", True))
        used_ids = set() if replace_existing else _collect_used_panel_ids(project)
        start_num = 1 if replace_existing else len(project.pages) + 1
        built_pages: list[Page] = []
        total_planned = len(raw_pages)
        prev_tpl: str | None = (
            project.pages[-1].template_id if (not replace_existing and project.pages) else None
        )
        for offset, p_spec in enumerate(raw_pages):
            if not isinstance(p_spec, dict):
                raise ValueError("Each page entry in plan_issue_pages must be an object")
            pnum = start_num + offset
            scene_header = str(p_spec.get("scene_header") or f"PAGE {pnum}")
            raw_tpl = p_spec.get("template_id") if p_spec.get("template_id") is not None else p_spec.get("koma_template")
            raw_panels = p_spec.get("panels")
            panel_count = len(raw_panels) if isinstance(raw_panels, dict) and raw_panels else None
            tpl_id = _resolve_beat_template(
                raw_tpl,
                scene_header=scene_header,
                page_index=offset,
                total_pages=total_planned,
                panel_count=panel_count,
                prev_template=prev_tpl,
            )
            cm_raw = p_spec.get("cover_meta")
            cm_obj = CoverMeta.model_validate(cm_raw) if isinstance(cm_raw, dict) else None
            if cm_obj is None and KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover"):
                cm_obj = CoverMeta(
                    cover_title=project.title,
                    cover_subtitle=project.subtitle,
                    issue_badge=project.issue_badge,
                    synopsis=project.synopsis or CoverMeta().synopsis,
                )
            page = _build_default_page(
                page_number=pnum,
                template_id=tpl_id,
                scene_header=scene_header,
                cover_meta=cm_obj,
                project_title=project.title,
                issue_badge=project.issue_badge,
                existing_panel_ids=used_ids,
            )
            prev_tpl = tpl_id
            for s in page.slots.values():
                used_ids.add(s.panel_id)
            if isinstance(p_spec.get("panels"), dict):
                for sid, panel_patch in p_spec["panels"].items():
                    if sid in page.slots and isinstance(panel_patch, dict):
                        page.slots[sid], _ = _apply_slot_patch_to_slot(
                            page.slots[sid], panel_patch, project=project
                        )
            built_pages.append(page)

        if replace_existing:
            project.pages = built_pages
        else:
            project.pages.extend(built_pages)
        page_slot_counts = [len(p.slots) for p in project.pages]
        total_slots = sum(page_slot_counts)
        return {
            "ok": True,
            "summary": (
                f"Planned {len(built_pages)} issue page(s) "
                f"(total={len(project.pages)}, total_project_slots={total_slots}, slots_per_page={page_slot_counts})"
            ),
            "total_project_slots": total_slots,
            "page_slot_counts": page_slot_counts,
            "diff_preview": {
                "replace_existing": replace_existing,
                "page_count": len(project.pages),
                "templates": [p.template_id for p in built_pages],
            },
        }

    if tool_name == "manage_page":
        action = str(args.get("action") or "").strip().lower()
        if action == "add":
            insert_at = args.get("insert_at")
            if insert_at is None:
                idx = len(project.pages)
            else:
                insert_int = _coerce_strict_int(insert_at, field_name="insert_at")
                idx = max(0, min(insert_int - 1, len(project.pages)))
            scene_hdr = str(args.get("scene_header") or "")
            raw_tpl = args.get("template_id") if args.get("template_id") is not None else args.get("koma_template")
            prev_tpl = project.pages[idx - 1].template_id if (idx > 0 and idx - 1 < len(project.pages)) else None
            tpl_id = _resolve_beat_template(
                raw_tpl,
                scene_header=scene_hdr,
                page_index=idx,
                total_pages=len(project.pages) + 1,
                prev_template=prev_tpl,
            )
            used_ids = _collect_used_panel_ids(project)
            cm_raw = args.get("cover_meta")
            cm_obj = CoverMeta.model_validate(cm_raw) if isinstance(cm_raw, dict) else None
            if cm_obj is None and KOMA_TEMPLATES.get(tpl_id, {}).get("is_cover"):
                cm_obj = CoverMeta(
                    cover_title=project.title,
                    cover_subtitle=project.subtitle,
                    issue_badge=project.issue_badge,
                    synopsis=project.synopsis or CoverMeta().synopsis,
                )
            new_page = _build_default_page(
                page_number=idx + 1,
                template_id=tpl_id,
                scene_header=scene_hdr,
                cover_meta=cm_obj,
                project_title=project.title,
                issue_badge=project.issue_badge,
                existing_panel_ids=used_ids,
            )
            project.pages.insert(idx, new_page)
            _renumber_preserving_all_panel_ids(project)
            return {
                "ok": True,
                "summary": f"Added page {idx + 1} ({tpl_id})",
                "diff_preview": {"action": "add", "page_number": idx + 1, "template_id": tpl_id},
            }

        if action == "clone":
            raw_src = args.get("clone_from_page")
            if raw_src is None:
                raw_src = args.get("page_number")
            src_num = (
                _coerce_strict_int(raw_src, field_name="clone_from_page")
                if raw_src is not None
                else 0
            )
            if src_num < 1 or src_num > len(project.pages):
                raise ValueError(f"clone page_number {src_num} out of range (1..{len(project.pages)})")
            src = project.pages[src_num - 1]
            cloned = copy.deepcopy(src)
            cloned.composite_path = None
            cloned.snapshots = []
            if args.get("scene_header") is not None:
                cloned.scene_header = str(args["scene_header"])
            used_ids = _collect_used_panel_ids(project)
            insert_at = args.get("insert_at")
            if insert_at is None:
                idx = src_num
            else:
                insert_int = _coerce_strict_int(insert_at, field_name="insert_at")
                idx = max(0, min(insert_int - 1, len(project.pages)))
            for sid, slot in cloned.slots.items():
                slot.renders = []
                slot.active_render_id = None
                slot.locked = False
                slot.approval_state = "draft"
                cand = f"p{idx + 1}_{sid}"
                while cand in used_ids:
                    cand = f"p{idx + 1}_{sid}_{uuid4().hex[:4]}"
                used_ids.add(cand)
                slot.panel_id = cand
            project.pages.insert(idx, cloned)
            _renumber_preserving_all_panel_ids(project)
            return {
                "ok": True,
                "summary": f"Cloned page {src_num} to position {idx + 1}",
                "diff_preview": {"action": "clone", "from": src_num, "to": idx + 1},
            }

        if action == "delete":
            if len(project.pages) <= 1:
                raise ValueError("Cannot delete the last remaining page")
            pnum = args.get("page_number")
            if pnum is None:
                raise ValueError("page_number is required for delete")
            pnum_int = _coerce_page_number(pnum)
            if pnum_int < 1 or pnum_int > len(project.pages):
                raise ValueError(f"page_number {pnum_int} out of range (1..{len(project.pages)})")
            project.pages.pop(pnum_int - 1)
            _renumber_after_delete(project)
            return {
                "ok": True,
                "summary": f"Deleted page {pnum_int}",
                "diff_preview": {"action": "delete", "deleted_page": pnum_int},
            }

        if action == "reorder":
            n = len(project.pages)
            new_order = args.get("new_order")
            if new_order is not None:
                if not isinstance(new_order, list):
                    raise ValueError("new_order must be a list of integers")
                order_ints = [_coerce_strict_int(x, field_name="new_order") for x in new_order]
                if len(order_ints) != n or set(order_ints) != set(range(1, n + 1)):
                    raise ValueError(f"new_order must be a permutation of 1..{n}, got {new_order}")
                project.pages = [project.pages[pos - 1] for pos in order_ints]
            elif args.get("page_number") is not None and (
                args.get("insert_at") is not None or args.get("move_to") is not None
            ):
                src = _coerce_page_number(args["page_number"])
                raw_dst = args.get("insert_at") if args.get("insert_at") is not None else args["move_to"]
                dst = _coerce_strict_int(raw_dst, field_name="insert_at")
                if src < 1 or src > n:
                    raise ValueError(f"page_number {src} out of range (1..{n})")
                target_idx = max(0, min(dst - 1, n - 1))
                moved = project.pages.pop(src - 1)
                project.pages.insert(target_idx, moved)
            else:
                raise ValueError("reorder requires new_order or (page_number, insert_at/move_to)")
            _renumber_preserving_all_panel_ids(project)
            return {
                "ok": True,
                "summary": f"Reordered {n} pages",
                "diff_preview": {"action": "reorder", "new_order": new_order},
            }

        if action == "switch_template":
            pnum = _coerce_page_number(args.get("page_number"))
            tpl_raw = args.get("template_id") or args.get("koma_template")
            if not tpl_raw:
                raise ValueError("template_id is required for switch_template")
            page = _apply_template_switch_in_place(project, pnum, str(tpl_raw))
            if args.get("scene_header") is not None:
                page.scene_header = str(args["scene_header"])
            if args.get("cover_meta") is not None:
                _apply_cover_meta_patch(page, args["cover_meta"], project)
            return {
                "ok": True,
                "summary": f"Switched page {pnum} template to {page.template_id}",
                "diff_preview": {
                    "action": "switch_template",
                    "page_number": pnum,
                    "template_id": page.template_id,
                    "scene_header": page.scene_header,
                },
            }

        if action == "update":
            pnum = _coerce_page_number(args.get("page_number"))
            if pnum < 1 or pnum > len(project.pages):
                raise SlotNotFoundError(f"Page {pnum} not found")
            tpl_raw = args.get("template_id") or args.get("koma_template")
            if tpl_raw:
                _apply_template_switch_in_place(project, pnum, str(tpl_raw))
            page = project.pages[pnum - 1]
            if args.get("scene_header") is not None:
                page.scene_header = str(args["scene_header"])
            if args.get("cover_meta") is not None:
                _apply_cover_meta_patch(page, args["cover_meta"], project)
            return {
                "ok": True,
                "summary": f"Updated page {pnum}",
                "diff_preview": {"action": "update", "page_number": pnum},
            }

        raise ValueError(f"Unsupported manage_page action: {action!r}")

    if tool_name == "write_page_panels":
        pnum = _coerce_page_number(args.get("page_number"))
        if pnum < 1 or pnum > len(project.pages):
            raise SlotNotFoundError(f"Page {pnum} not found")
        tpl_raw = args.get("template_id") or args.get("koma_template")
        if tpl_raw:
            _apply_template_switch_in_place(project, pnum, str(tpl_raw))
        page = project.pages[pnum - 1]
        if args.get("scene_header") is not None:
            page.scene_header = str(args["scene_header"])
        if "music_theme" in args:
            from panelpress.score_synth import normalize_music_theme

            clean_mt = str(args.get("music_theme") or "").strip()
            page.music_theme = (
                None
                if (not clean_mt or clean_mt.lower() == "auto")
                else (normalize_music_theme(clean_mt) or clean_mt)
            )
        if args.get("dynamic_gutter_crossing") is not None:
            page.dynamic_gutter_crossing = bool(args["dynamic_gutter_crossing"])
        if args.get("cover_meta") is not None:
            _apply_cover_meta_patch(page, args["cover_meta"], project)

        raw_panels = args.get("panels")
        panel_items: list[tuple[str, dict[str, Any]]] = []
        if isinstance(raw_panels, dict):
            for sid, patch in raw_panels.items():
                if not isinstance(patch, dict):
                    raise ValueError(f"Panel patch for {sid!r} must be an object")
                panel_items.append((str(sid), patch))
        elif isinstance(raw_panels, list):
            for idx, patch in enumerate(raw_panels, start=1):
                if not isinstance(patch, dict):
                    raise ValueError("Panel list entries must be objects")
                sid = str(patch.get("slot_id") or f"s{idx}")
                panel_items.append((sid, patch))
        else:
            raise ValueError("panels must be a mapping or list of slot patches")

        updated_sids: list[str] = []
        for sid, patch in panel_items:
            if sid not in page.slots:
                raise SlotNotFoundError(f"Slot {sid!r} not found on page {pnum}")
            new_slot, _ = _apply_slot_patch_to_slot(page.slots[sid], patch, project=project)
            if (
                "character_profile_ids" not in patch
                and "character_profile_id" not in patch
                and not new_slot.character_profile_ids
            ):
                inferred = _infer_cast_ids_for_slot(new_slot, project)
                if inferred:
                    new_slot.character_profile_ids = inferred
            page.slots[sid] = new_slot
            updated_sids.append(sid)
        empty_slots = [
            s.slot_id
            for s in page.slots.values()
            if not any(str(c or "").strip() for c in s.chunks)
        ]
        updated_empty_slots = [sid for sid in updated_sids if sid in empty_slots]
        template_slot_count = len(page.slots)
        total_project_slots = sum(len(p.slots) for p in project.pages)
        lettering_count = sum(
            len(s.balloons) + len(s.captions) + len(s.sfx) for s in page.slots.values()
        )
        is_cover_page = bool(KOMA_TEMPLATES.get(page.template_id, {}).get("is_cover"))
        unscripted_pages = [
            p.page_number
            for p in project.pages
            if any(not any(str(c or "").strip() for c in s.chunks) for s in p.slots.values())
        ]
        next_unscripted_page = unscripted_pages[0] if unscripted_pages else None
        summary = (
            f"Wrote {len(updated_sids)}/{template_slot_count} panel(s) on page {pnum} "
            f"(project total: {total_project_slots} slots)"
        )
        cover_balloon_count = sum(len(s.balloons) for s in page.slots.values())
        if is_cover_page and cover_balloon_count > 0:
            summary += (
                f" WARNING: page {pnum} is a cover template ({page.template_id}) with {cover_balloon_count} "
                "speech balloon(s); cover art normally should omit dialogue balloons (balloons: []) unless specifically requested."
            )
        if updated_empty_slots:
            summary += (
                f" ACTION REQUIRED: updated slot(s) {updated_empty_slots} still have EMPTY visual prompt `chunks`! "
                "Call write_page_panels again supplying `chunks: [subject, wardrobe, action, environment]` for every empty slot before finishing or rendering."
            )
        elif empty_slots:
            summary += (
                f" WARNING: empty prompt chunks remain in {empty_slots}; "
                "fill every slot of the active template or switch template before rendering."
            )
        else:
            if lettering_count == 0 and not is_cover_page:
                summary += (
                    f" WARNING: page {pnum} has 0 lettering (no balloons, captions, or sfx); "
                    "include balloons/captions/sfx directly inside write_page_panels unless a silent page was requested."
                )
            if unscripted_pages:
                summary += (
                    f" Next: script page {next_unscripted_page} "
                    f"(remaining_unscripted_pages={unscripted_pages})."
                )
            else:
                summary += (
                    " All pages are scripted. If the user asked to render panels, stage "
                    "render_and_composite(action='render_slot', page_number=..., slot_id='all') "
                    "BEFORE composite_page; otherwise provide your final summary."
                )
        return {
            "ok": not bool(updated_empty_slots),
            "summary": summary,
            "empty_slots": empty_slots,
            "lettering_count": lettering_count,
            "template_slot_count": template_slot_count,
            "total_project_slots": total_project_slots,
            "remaining_unscripted_pages": unscripted_pages,
            "next_unscripted_page": next_unscripted_page,
            "diff_preview": {"page_number": pnum, "slots": updated_sids},
        }

    if tool_name == "update_panel_slot":
        pnum = _coerce_page_number(args.get("page_number"))
        sid = str(args.get("slot_id") or "").strip()
        if not sid:
            raise ValueError("slot_id is required")
        if pnum < 1 or pnum > len(project.pages):
            raise SlotNotFoundError(f"Page {pnum} not found")
        page = project.pages[pnum - 1]
        if sid not in page.slots:
            slot_match = next((s for s in page.slots.values() if s.panel_id == sid), None)
            if slot_match is None:
                raise SlotNotFoundError(f"Slot {sid!r} not found on page {pnum}")
            sid = slot_match.slot_id
        new_slot, changed = _apply_slot_patch_to_slot(page.slots[sid], args, project=project)
        if (
            "character_profile_ids" not in args
            and "character_profile_id" not in args
            and not new_slot.character_profile_ids
        ):
            inferred = _infer_cast_ids_for_slot(new_slot, project)
            if inferred:
                new_slot.character_profile_ids = inferred
                changed["character_profile_ids"] = list(inferred)
        page.slots[sid] = new_slot
        return {
            "ok": True,
            "summary": f"Updated p{pnum}_{sid}",
            "diff_preview": {"page_number": pnum, "slot_id": sid, **changed},
        }

    if tool_name == "update_cover_typography":
        pnum = args.get("page_number")
        cover_role = args.get("cover_role")
        target_page: Page | None = None
        if pnum is not None:
            pnum_int = _coerce_page_number(pnum)
            if pnum_int < 1 or pnum_int > len(project.pages):
                raise SlotNotFoundError(f"Page {pnum_int} not found")
            target_page = project.pages[pnum_int - 1]
        elif cover_role in ("front", "back"):
            target_page = next(
                (
                    p
                    for p in project.pages
                    if KOMA_TEMPLATES.get(p.template_id, {}).get("cover_role") == cover_role
                ),
                None,
            )
        else:
            target_page = next(
                (
                    p
                    for p in project.pages
                    if KOMA_TEMPLATES.get(p.template_id, {}).get("is_cover")
                ),
                project.pages[0] if project.pages else None,
            )
        if target_page is None:
            raise SlotNotFoundError("No cover page found")

        cm_fields = {
            k: args[k]
            for k in (
                "cover_title",
                "cover_subtitle",
                "issue_badge",
                "tagline",
                "credits",
                "synopsis",
                "dossier_subject",
                "dossier_fields",
                "colophon",
                "barcode_code",
                "accent_color",
                "hide_inset",
            )
            if k in args and args[k] is not None
        }
        _apply_cover_meta_patch(target_page, cm_fields, project)
        is_cover_page = bool(KOMA_TEMPLATES.get(target_page.template_id, {}).get("is_cover"))
        if not is_cover_page:
            new_header = str(args.get("scene_header") or args.get("cover_title") or "").strip()
            if new_header:
                target_page.scene_header = new_header
                cm_fields["scene_header"] = new_header
        return {
            "ok": True,
            "summary": f"Updated cover typography on page {target_page.page_number}",
            "diff_preview": {"page_number": target_page.page_number, **cm_fields},
        }

    if tool_name == "swap_models":
        action = str(args.get("action") or "list").strip().lower()
        if action == "swap_llm":
            eid = str(args.get("engine_id") or "").strip()
            if eid and config_manager is not None:
                eng = config_manager.get_engine(eid)
                if eng is None:
                    raise UnknownEngineError(f"Unknown writer engine: {eid!r}")
                if eng.role not in {"writer", "both"}:
                    raise ValueError(f"Engine {eid!r} is not a writer engine")
            if eid:
                project.default_writer_engine_id = eid
            return {
                "ok": True,
                "summary": f"Set default writer engine to {project.default_writer_engine_id}",
                "diff_preview": {"default_writer_engine_id": project.default_writer_engine_id},
            }

        if action == "clear_render_model":
            scope = str(args.get("scope") or "").strip().lower()
            pnum = args.get("page_number")
            sid = str(args.get("slot_id") or "").strip() or None
            if pnum is not None and scope != "project":
                p_check = _coerce_page_number(pnum)
                if p_check < 1:
                    raise SlotNotFoundError(f"Page {p_check} not found")
            if sid and scope not in {"project", "page"}:
                p_int = _coerce_page_number(pnum)
                if p_int < 1 or p_int > len(project.pages) or sid not in project.pages[p_int - 1].slots:
                    raise SlotNotFoundError(f"Slot {sid!r} not found on page {p_int}")
                project.pages[p_int - 1].slots[sid].model = None
                return {
                    "ok": True,
                    "summary": f"Cleared render model on p{p_int}_{sid}",
                    "diff_preview": {"page_number": p_int, "slot_id": sid, "model": None},
                }
            if scope == "page" or (pnum is not None and scope != "project"):
                p_int = _coerce_page_number(pnum)
                if p_int < 1 or p_int > len(project.pages):
                    raise SlotNotFoundError(f"Page {p_int} not found")
                for slot in project.pages[p_int - 1].slots.values():
                    slot.model = None
                return {
                    "ok": True,
                    "summary": f"Cleared render models on page {p_int}",
                    "diff_preview": {"page_number": p_int, "model": None},
                }
            for page in project.pages:
                for slot in page.slots.values():
                    slot.model = None
            return {
                "ok": True,
                "summary": "Cleared slot render models across project",
                "diff_preview": {"model": None},
            }

        if action == "set_render_model":
            model_name = str(args.get("model") or "").strip()
            if not model_name:
                raise ValueError("model is required for set_render_model")
            if _is_video_model(model_name):
                raise ValueError(f"Video model {model_name!r} is rejected for still panel rendering")
            scope = str(args.get("scope") or "").strip().lower()
            pnum = args.get("page_number")
            sid = str(args.get("slot_id") or "").strip() or None
            if pnum is not None and scope != "project":
                p_check = _coerce_page_number(pnum)
                if p_check < 1:
                    raise SlotNotFoundError(f"Page {p_check} not found")
            if sid and scope not in {"project", "page"}:
                p_int = _coerce_page_number(pnum)
                if p_int < 1 or p_int > len(project.pages) or sid not in project.pages[p_int - 1].slots:
                    raise SlotNotFoundError(f"Slot {sid!r} not found on page {p_int}")
                slot = project.pages[p_int - 1].slots[sid]
                slot.model = model_name
                if args.get("engine_id"):
                    slot.engine_id = str(args["engine_id"])
                return {
                    "ok": True,
                    "summary": f"Set model {model_name} on p{p_int}_{sid}",
                    "diff_preview": {"page_number": p_int, "slot_id": sid, "model": model_name},
                }
            if scope == "page" or (pnum is not None and scope != "project"):
                p_int = _coerce_page_number(pnum)
                if p_int < 1 or p_int > len(project.pages):
                    raise SlotNotFoundError(f"Page {p_int} not found")
                for slot in project.pages[p_int - 1].slots.values():
                    slot.model = model_name
                return {
                    "ok": True,
                    "summary": f"Set model {model_name} on page {p_int}",
                    "diff_preview": {"page_number": p_int, "model": model_name},
                }
            for page in project.pages:
                for slot in page.slots.values():
                    slot.model = model_name
            if args.get("engine_id"):
                project.default_image_engine_id = str(args["engine_id"])
            return {
                "ok": True,
                "summary": f"Set render model {model_name} across project",
                "diff_preview": {"model": model_name},
            }

        raise ValueError(f"Unsupported swap_models action: {action!r}")

    if tool_name == "configure_engines_and_inpaint":
        action = str(args.get("action") or "").strip().lower()
        if args.get("model") is not None and _is_video_model(str(args["model"])):
            raise ValueError(f"Video model {args['model']!r} is rejected for still panel rendering")

        if action in {"configure", "set_default_engines"}:
            sid = str(args.get("slot_id") or "").strip() or None
            scope = str(args.get("scope") or ("slot" if sid else "project")).strip().lower()
            if scope == "slot" and sid:
                p_int = _coerce_page_number(args.get("page_number"))
                if p_int < 1 or p_int > len(project.pages) or sid not in project.pages[p_int - 1].slots:
                    raise SlotNotFoundError(f"Slot {sid!r} not found on page {p_int}")
                new_slot, changed = _apply_slot_patch_to_slot(
                    project.pages[p_int - 1].slots[sid], args, project=project
                )
                project.pages[p_int - 1].slots[sid] = new_slot
                return {
                    "ok": True,
                    "summary": f"Configured engine settings on p{p_int}_{sid}",
                    "diff_preview": {"page_number": p_int, "slot_id": sid, **changed},
                }
            changed_proj: dict[str, Any] = {}
            if args.get("default_image_engine_id"):
                eid = str(args["default_image_engine_id"])
                if config_manager is not None and config_manager.get_engine(eid) is None:
                    raise UnknownEngineError(f"Unknown engine: {eid!r}")
                project.default_image_engine_id = eid
                changed_proj["default_image_engine_id"] = eid
            elif args.get("engine_id") and action == "configure":
                eid = str(args["engine_id"])
                if config_manager is not None:
                    eng = config_manager.get_engine(eid)
                    if eng is None:
                        raise UnknownEngineError(f"Unknown engine: {eid!r}")
                    if eng.role in {"image", "both"}:
                        project.default_image_engine_id = eid
                        changed_proj["default_image_engine_id"] = eid
                    else:
                        project.default_writer_engine_id = eid
                        changed_proj["default_writer_engine_id"] = eid
            if args.get("default_writer_engine_id"):
                wid = str(args["default_writer_engine_id"])
                if config_manager is not None and config_manager.get_engine(wid) is None:
                    raise UnknownEngineError(f"Unknown engine: {wid!r}")
                project.default_writer_engine_id = wid
                changed_proj["default_writer_engine_id"] = wid
            return {
                "ok": True,
                "summary": "Updated project engine defaults",
                "diff_preview": changed_proj,
            }

        if action == "recenter_crop":
            p_int = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "").strip()
            if not sid:
                raise ValueError("slot_id is required for recenter_crop")
            if p_int < 1 or p_int > len(project.pages) or sid not in project.pages[p_int - 1].slots:
                raise SlotNotFoundError(f"Slot {sid!r} not found on page {p_int}")
            raw_cc = args.get("crop_center")
            if raw_cc is None:
                raise ValueError("crop_center is required for recenter_crop")
            slot = project.pages[p_int - 1].slots[sid]
            new_slot, _ = _apply_slot_patch_to_slot(slot, {"crop_center": raw_cc}, project=project)
            project.pages[p_int - 1].slots[sid] = new_slot
            return {
                "ok": True,
                "summary": f"Recentered crop on p{p_int}_{sid} to {list(new_slot.crop_center)}",
                "diff_preview": {
                    "page_number": p_int,
                    "slot_id": sid,
                    "crop_center": list(new_slot.crop_center),
                },
            }

        raise ValueError(f"Action {action!r} is not an in-place project state mutation")

    if tool_name == "reset_workspace":
        if args.get("confirm") is False:
            raise ValueError("Workspace reset requires confirm=true")
        if args.get("title"):
            project.title = str(args["title"]).strip() or project.title
        if args.get("subtitle") is not None:
            project.subtitle = str(args["subtitle"])
        if args.get("issue_badge"):
            project.issue_badge = str(args["issue_badge"]).strip() or project.issue_badge
        if args.get("synopsis") is not None:
            project.synopsis = str(args["synopsis"])
        tpl_raw = args.get("template_id") or args.get("koma_template") or "escalation_hero_insets"
        tpl_id = resolve_template_id(str(tpl_raw))
        raw_pc = args.get("page_count")
        page_count = max(
            1,
            min(
                32,
                _coerce_strict_int(raw_pc, field_name="page_count", default=1)
                if raw_pc is not None
                else 1,
            ),
        )
        include_covers = bool(args.get("include_covers", False))

        new_pages: list[Page] = []
        pnum = 1
        if include_covers:
            new_pages.append(
                _build_default_page(
                    page_number=pnum,
                    template_id="front_cover_hero",
                    scene_header="FRONT COVER",
                    project_title=project.title,
                    issue_badge=project.issue_badge,
                )
            )
            pnum += 1
        for idx in range(page_count):
            new_pages.append(
                _build_default_page(
                    page_number=pnum,
                    template_id=tpl_id,
                    scene_header=f"PAGE {idx + 1}",
                    project_title=project.title,
                    issue_badge=project.issue_badge,
                )
            )
            pnum += 1
        if include_covers:
            new_pages.append(
                _build_default_page(
                    page_number=pnum,
                    template_id="back_cover_dossier",
                    scene_header="BACK COVER",
                    project_title=project.title,
                    issue_badge=project.issue_badge,
                )
            )
        project.pages = new_pages
        project.pdf_path = None
        project.continuity_sheet_path = None
        return {
            "ok": True,
            "summary": f"Reset workspace to {len(new_pages)} clean page(s)",
            "diff_preview": {"page_count": len(new_pages), "template_id": tpl_id},
        }

    raise ValueError(f"Unsupported state mutation tool: {tool_name!r}")


# ---------------------------------------------------------------------------
# Read-Only Tool Execution & Plan Action Classification
# ---------------------------------------------------------------------------


def _execute_readonly_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    working_project: ProjectState,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    engine_registry: EngineRegistry,
    render_service: RenderService,
) -> dict[str, Any]:
    if tool_name == "inspect_studio_state":
        pnum = args.get("page_number")
        include_prompts = bool(args.get("include_panel_prompts", True))
        pages_out: list[dict[str, Any]] = []
        target_pages = working_project.pages
        if pnum is not None:
            pnum_int = _coerce_page_number(pnum)
            if pnum_int < 1 or pnum_int > len(working_project.pages):
                return {"ok": False, "error": f"Page {pnum_int} not found"}
            target_pages = [working_project.pages[pnum_int - 1]]
        for p in target_pages:
            slots_out: dict[str, Any] = {}
            for sid, s in p.slots.items():
                entry: dict[str, Any] = {
                    "slot_id": s.slot_id,
                    "panel_id": s.panel_id,
                    "panel_type": s.panel_type,
                    "shot_scale": s.shot_scale,
                    "locked": s.locked,
                    "approval_state": s.approval_state,
                    "has_render": bool(s.renders),
                    "active_render_id": s.active_render_id,
                    "character_profile_ids": list(s.character_profile_ids),
                    "reference_images": list(s.reference_images),
                    "model": s.model,
                    "engine_id": s.engine_id,
                }
                if include_prompts:
                    entry["chunks"] = list(s.chunks)
                    entry["lora_name"] = s.lora_name
                if s.renders:
                    act_ren = next(
                        (r for r in s.renders if r.render_id == s.active_render_id),
                        s.renders[-1],
                    )
                    entry["image_path"] = act_ren.image_path
                    if act_ren.qa_report is not None:
                        entry["qa_score"] = act_ren.qa_report.score
                        entry["qa_passed"] = act_ren.qa_report.passed
                slots_out[sid] = entry
            pages_out.append(
                {
                    "page_number": p.page_number,
                    "template_id": p.template_id,
                    "scene_header": p.scene_header,
                    "composite_path": p.composite_path,
                    "cover_meta": p.cover_meta.model_dump(mode="json") if p.cover_meta else None,
                    "slots": slots_out,
                }
            )
        cfg = config_manager.load()
        engines_out = [
            {
                "id": e.id,
                "name": e.name,
                "role": e.role,
                "adapter": e.adapter,
                "enabled": e.enabled,
                "default_model": e.default_model,
                "protected": bool(e.guard_policy and e.guard_policy.require_human_approval),
            }
            for e in cfg.engines
        ]
        return {
            "ok": True,
            "summary": f"Inspected {working_project.slug} ({len(working_project.pages)} pages)",
            "project": {
                "slug": working_project.slug,
                "title": working_project.title,
                "subtitle": working_project.subtitle,
                "issue_badge": working_project.issue_badge,
                "autonomy_level": working_project.autonomy_level,
                "default_image_engine_id": working_project.default_image_engine_id,
                "default_writer_engine_id": working_project.default_writer_engine_id,
                "cast_ids": list(working_project.cast.keys()),
                "cast": {
                    cid: {
                        "id": m.id,
                        "name": m.name,
                        "sheet_paths": list(m.sheet_paths),
                    }
                    for cid, m in working_project.cast.items()
                },
                "pages": pages_out,
            },
            "engines": engines_out,
        }

    if tool_name == "swap_models":
        action = str(args.get("action") or "list").strip().lower()
        cfg = config_manager.load()
        eid = str(args.get("engine_id") or working_project.default_image_engine_id or "").strip()
        if action == "browse" or (action == "list" and args.get("engine_id")):
            target_eng = config_manager.get_engine(eid) if eid else next(
                (e for e in cfg.engines if e.adapter == "draw_things_grpc" and e.enabled),
                None,
            )
            if target_eng is None:
                return {"ok": False, "error": f"Unknown engine: {eid!r}"}
            return list_engine_models(
                target_eng,
                registry=engine_registry,
                include_catalog=bool(args.get("include_catalog", True)),
            )
        return {
            "ok": True,
            "summary": f"Listed {len(cfg.engines)} configured engines",
            "engines": [
                {
                    "id": e.id,
                    "role": e.role,
                    "adapter": e.adapter,
                    "enabled": e.enabled,
                    "default_model": e.default_model,
                }
                for e in cfg.engines
            ],
        }

    if tool_name == "configure_engines_and_inpaint":
        cfg = config_manager.load()
        eid = args.get("engine_id")
        engines = [e for e in cfg.engines if (not eid or e.id == eid)]
        if eid and not engines:
            return {"ok": False, "error": f"Unknown engine: {eid!r}"}
        details: list[dict[str, Any]] = []
        for e in engines:
            wedged = engine_registry.get_wedged_state(e.id)
            details.append(
                {
                    "id": e.id,
                    "role": e.role,
                    "adapter": e.adapter,
                    "enabled": e.enabled,
                    "default_model": e.default_model,
                    "wedged": bool(wedged and wedged.get("wedged")),
                    "protected": bool(e.guard_policy and e.guard_policy.require_human_approval),
                }
            )
        return {
            "ok": True,
            "summary": f"Inspected {len(details)} engine(s)",
            "engines": details,
            "default_image_engine_id": working_project.default_image_engine_id,
            "default_writer_engine_id": working_project.default_writer_engine_id,
        }

    if tool_name == "audit_panel_qa":
        pnum = _coerce_page_number(args.get("page_number"))
        sid = str(args.get("slot_id") or "").strip()
        if not sid:
            return {"ok": False, "error": "slot_id is required for audit_panel_qa"}
        req = SlotQaRequest(
            page_number=pnum,
            use_vlm=bool(args.get("use_vlm", True)),
            vlm_model=args.get("vlm_model"),
            engine_id=args.get("engine_id"),
            auto_reroll=False,
            override_locked=bool(args.get("override_locked", False)),
        )
        qa_res = run_slot_qa(
            slug=working_project.slug,
            slot_id_or_panel_id=sid,
            req=req,
            config_manager=config_manager,
            project_store=project_store,
            engine_registry=engine_registry,
            render_service=render_service,
        )
        rep = qa_res.get("qa_report") or {}
        return {
            "ok": True,
            "summary": f"QA audit p{pnum}_{sid}: score={rep.get('score')} passed={rep.get('pass', rep.get('passed'))}",
            "qa_report": rep,
        }

    if tool_name == "audit_story_coherence":
        use_llm = bool(args.get("use_llm", True))
        llm_call = None
        used_llm = False
        used_engine_id: str | None = None
        used_model: str | None = None
        if use_llm:
            writer_eng = _select_writer_engine(
                config_manager, working_project, args.get("engine_id")
            )
            writer_adapter = (
                engine_registry.get_writer_adapter(writer_eng.adapter)
                if writer_eng is not None
                else None
            )
            if writer_eng is not None and writer_adapter is not None:
                used_llm = True
                used_engine_id = writer_eng.id
                used_model = args.get("model") or writer_eng.default_model

                cr_fast_local = (
                    bool(args["fast_local"])
                    if args.get("fast_local") is not None
                    else is_local_writer_engine(writer_eng)
                )

                def _sr_cr_call(system_prompt: str, user_prompt: str) -> str:
                    nonlocal used_model
                    clean_txt, model_out = call_writers_room_adapter_chat(
                        writer_adapter,
                        writer_eng,
                        [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        model=args.get("model"),
                        temperature=0.25,
                        fast_local=cr_fast_local,
                        pass_kind="cold_reader",
                    )
                    if model_out:
                        used_model = model_out
                    return clean_txt

                llm_call = _sr_cr_call

        audit_res = run_cold_reader_audit(working_project, llm_call=llm_call)
        clarity_s = audit_res.get("clarity_score")
        nat_s = audit_res.get("naturalness_score")
        dual_part = (
            f" clarity={clarity_s} naturalness={nat_s}"
            if clarity_s is not None and nat_s is not None
            else ""
        )
        return {
            "ok": True,
            "summary": (
                f"Story audit: combined={audit_res['combined_score']}/100{dual_part} "
                f"passed={audit_res['passed']} "
                f"coherence_issues={audit_res['deterministic']['issue_count']} "
                f"slop_issues={audit_res['deterministic']['slop_issue_count']}"
            ),
            "used_llm": used_llm,
            "engine_id": used_engine_id,
            "model": used_model,
            **audit_res,
        }

    return {"ok": False, "error": f"Unknown read-only tool: {tool_name!r}"}


def _resolve_target_slot_safe(
    project: ProjectState,
    slot_id_or_panel_id: str | None,
    page_number: int | None,
) -> tuple[Page | None, Slot | None]:
    if not slot_id_or_panel_id or slot_id_or_panel_id == "all":
        if page_number is not None and 1 <= page_number <= len(project.pages):
            return project.pages[page_number - 1], None
        return None, None
    try:
        pnum = page_number
        if pnum is not None:
            if pnum < 1 or pnum > len(project.pages):
                return None, None
            page = project.pages[pnum - 1]
            slot = page.slots.get(slot_id_or_panel_id) or next(
                (s for s in page.slots.values() if s.panel_id == slot_id_or_panel_id),
                None,
            )
            return page, slot
        for page in project.pages:
            for slot in page.slots.values():
                if slot.panel_id == slot_id_or_panel_id or slot.slot_id == slot_id_or_panel_id:
                    return page, slot
    except Exception:
        return None, None
    return None, None


def _slot_is_locked_or_approved(slot: Slot) -> bool:
    return bool(slot.locked or slot.approval_state == "approved")


def _engine_requires_human_approval(
    engine_id: str | None,
    slot: Slot | None,
    project: ProjectState,
    config_manager: ConfigManager | None,
) -> tuple[str, EngineConfig | None, bool]:
    target_eid = (
        engine_id
        or (slot.engine_id if slot is not None else None)
        or project.default_image_engine_id
        or "blueprint-local"
    )
    if config_manager is None:
        return target_eid, None, False
    eng = config_manager.get_engine(target_eid)
    req_human = bool(eng and eng.guard_policy and eng.guard_policy.require_human_approval)
    return target_eid, eng, req_human


def _resolve_render_slot_targets(
    project: ProjectState,
    args: dict[str, Any],
    *,
    target_page: int | None = None,
    target_slot_id: str | None = None,
    require_match: bool = False,
) -> list[tuple[int, Slot]]:
    all_pages = bool(args.get("all_pages", False))
    raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
    clean_sid = str(raw_sid or "").strip()
    if all_pages:
        sid = clean_sid or "all"
        pages_to_scan = list(project.pages)
    else:
        raw_pnum = args["page_number"] if "page_number" in args else target_page
        pnum = _coerce_page_number(raw_pnum)
        if pnum < 1 or pnum > len(project.pages):
            if require_match:
                raise SlotNotFoundError(f"Page {pnum} not found")
            return []
        sid = clean_sid or "s1"
        pages_to_scan = [project.pages[pnum - 1]]

    targets: list[tuple[int, Slot]] = []
    for page in pages_to_scan:
        if sid == "all":
            for s in page.slots.values():
                targets.append((page.page_number, s))
        else:
            slot = page.slots.get(sid) or next(
                (s for s in page.slots.values() if s.panel_id == sid),
                None,
            )
            if slot is not None:
                targets.append((page.page_number, slot))
            elif not all_pages and require_match:
                raise SlotNotFoundError(f"Slot {sid!r} not found on page {page.page_number}")
    if require_match and not targets:
        raise SlotNotFoundError(f"No matching slot {sid!r} found")
    return targets


def _target_slots_for_action(
    tool_name: str,
    args: dict[str, Any],
    project: ProjectState,
    *,
    target_page: int | None = None,
    target_slot_id: str | None = None,
) -> list[tuple[int, Slot]]:
    """Return all (page_number, Slot) pairs targeted/mutated/dropped by an action."""
    if tool_name == "manage_character_profile":
        if str(args.get("action") or "").strip().lower() != "apply":
            return []
        tpages = args.get("target_pages")
        tslots = args.get("target_slots")
        if tpages is not None and not isinstance(tpages, (list, tuple, set)):
            raise ValueError("target_pages must be a list of integers")
        if tslots is not None and not isinstance(tslots, (list, tuple, set)):
            raise ValueError("target_slots must be a list of slot IDs")
        tpages_set = (
            {_coerce_strict_int(x, field_name="target_pages") for x in tpages}
            if tpages
            else None
        )
        tslots_set = {str(x) for x in tslots} if tslots else None
        out: list[tuple[int, Slot]] = []
        for p in project.pages:
            if tpages_set is not None and p.page_number not in tpages_set:
                continue
            for sid, s in p.slots.items():
                if tslots_set is not None and sid not in tslots_set and s.panel_id not in tslots_set:
                    continue
                out.append((p.page_number, s))
        return out

    if tool_name == "manage_location_bible":
        if str(args.get("action") or "").strip().lower() != "bind":
            return []
        raw_pnum = args["page_number"] if "page_number" in args else target_page
        pnum = _coerce_page_number(raw_pnum)
        if pnum < 1 or pnum > len(project.pages):
            return []
        page = project.pages[pnum - 1]
        raw_sid = str(args.get("slot_id") or target_slot_id or "all").strip()
        if raw_sid == "all":
            return [(pnum, s) for s in page.slots.values()]
        _, slot = _resolve_target_slot_safe(project, raw_sid, pnum)
        return [(pnum, slot)] if slot is not None else []

    if tool_name == "plan_issue_pages":
        if not bool(args.get("replace_existing", True)):
            return []
        return [
            (p.page_number, s)
            for p in project.pages
            for s in p.slots.values()
        ]

    if tool_name == "manage_page":
        sub = str(args.get("action") or "").strip().lower()
        tpl_raw = args.get("template_id") or args.get("koma_template")
        if sub in {"delete", "switch_template"} or (sub == "update" and bool(tpl_raw)):
            raw_pnum = args["page_number"] if "page_number" in args else target_page
            if raw_pnum is None and sub == "delete":
                return []
            pnum = _coerce_page_number(raw_pnum)
            if 1 <= pnum <= len(project.pages):
                return [(pnum, s) for s in project.pages[pnum - 1].slots.values()]
        return []

    if tool_name == "write_page_panels":
        raw_pnum = args["page_number"] if "page_number" in args else target_page
        pnum = _coerce_page_number(raw_pnum)
        if pnum < 1 or pnum > len(project.pages):
            return []
        page = project.pages[pnum - 1]
        targets: list[tuple[int, Slot]] = []
        seen_sids: set[str] = set()

        tpl_raw = args.get("template_id") or args.get("koma_template")
        if tpl_raw:
            try:
                resolved_tpl = resolve_template_id(str(tpl_raw))
            except Exception:
                resolved_tpl = str(tpl_raw)
            if resolved_tpl != page.template_id:
                for sid, s in page.slots.items():
                    targets.append((pnum, s))
                    seen_sids.add(sid)

        raw_panels = args.get("panels")
        if isinstance(raw_panels, dict):
            for sid in raw_panels:
                s = page.slots.get(str(sid)) or next(
                    (sl for sl in page.slots.values() if sl.panel_id == str(sid)),
                    None,
                )
                if s is not None and s.slot_id not in seen_sids:
                    targets.append((pnum, s))
                    seen_sids.add(s.slot_id)
        elif isinstance(raw_panels, list):
            for idx, item in enumerate(raw_panels, start=1):
                if not isinstance(item, dict):
                    raise ValueError("Panel list entries must be objects")
                sid = str(item.get("slot_id") or f"s{idx}")
                s = page.slots.get(sid) or next(
                    (sl for sl in page.slots.values() if sl.panel_id == sid),
                    None,
                )
                if s is not None and s.slot_id not in seen_sids:
                    targets.append((pnum, s))
                    seen_sids.add(s.slot_id)
        elif raw_panels is not None:
            raise ValueError("panels must be a mapping or list of slot patches")
        return targets

    if tool_name == "update_panel_slot":
        raw_pnum = args["page_number"] if "page_number" in args else target_page
        pnum = _coerce_page_number(raw_pnum)
        raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
        sid = str(raw_sid or "").strip()
        if not sid:
            return []
        page, slot = _resolve_target_slot_safe(project, sid, pnum)
        return [(page.page_number, slot)] if page is not None and slot is not None else []

    if tool_name == "swap_models":
        act = str(args.get("action") or "").strip().lower()
        if act in {"list", "swap_llm"}:
            return []
        if act not in {"set_render_model", "clear_render_model"}:
            return []
        scope = str(args.get("scope") or "").strip().lower()
        raw_pnum = args["page_number"] if "page_number" in args else target_page
        raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
        sid = str(raw_sid or "").strip() or None
        if scope == "project":
            return [(p.page_number, s) for p in project.pages for s in p.slots.values()]
        if scope == "page":
            pnum = _coerce_page_number(raw_pnum)
            if 1 <= pnum <= len(project.pages):
                return [(pnum, s) for s in project.pages[pnum - 1].slots.values()]
            return []
        if sid:
            pnum = _coerce_page_number(raw_pnum)
            page, slot = _resolve_target_slot_safe(project, sid, pnum)
            return [(page.page_number, slot)] if page is not None and slot is not None else []
        if "slot_id" in args and not sid and "page_number" not in args:
            return [(p.page_number, s) for p in project.pages for s in p.slots.values()]
        if raw_pnum is not None:
            pnum = _coerce_page_number(raw_pnum)
            if 1 <= pnum <= len(project.pages):
                return [(pnum, s) for s in project.pages[pnum - 1].slots.values()]
            return []
        return [(p.page_number, s) for p in project.pages for s in p.slots.values()]

    if tool_name == "configure_engines_and_inpaint":
        act = str(args.get("action") or "").strip().lower()
        if act in {"recenter_crop", "inpaint_slot"}:
            raw_pnum = args["page_number"] if "page_number" in args else target_page
            pnum = _coerce_page_number(raw_pnum)
            raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
            sid = str(raw_sid or "").strip()
            page, slot = _resolve_target_slot_safe(project, sid, pnum)
            return [(page.page_number, slot)] if page is not None and slot is not None else []
        raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
        sid = str(raw_sid or "").strip() or None
        scope = str(
            args.get("scope") or ("slot" if sid else "project")
        ).strip().lower()
        if scope == "slot" and sid:
            raw_pnum = args["page_number"] if "page_number" in args else target_page
            pnum = _coerce_page_number(raw_pnum)
            page, slot = _resolve_target_slot_safe(project, sid, pnum)
            return [(page.page_number, slot)] if page is not None and slot is not None else []
        return []

    if tool_name == "render_and_composite":
        act = str(args.get("action") or "").strip().lower()
        if act == "render_slot" or (
            not act
            and (args.get("all_pages") or target_page is not None or target_slot_id is not None)
        ):
            return _resolve_render_slot_targets(
                project,
                args,
                target_page=target_page,
                target_slot_id=target_slot_id,
                require_match=False,
            )
        return []

    if tool_name == "audit_panel_qa":
        wants_reroll = bool(
            args.get("reroll_on_defect") or args.get("force_reroll") or args.get("auto_reroll")
        )
        raw_sid = args["slot_id"] if "slot_id" in args else target_slot_id
        sid = str(raw_sid or "").strip()
        if wants_reroll or sid:
            raw_pnum = args["page_number"] if "page_number" in args else target_page
            pnum = _coerce_page_number(raw_pnum)
            page, slot = _resolve_target_slot_safe(project, sid, pnum)
            return [(page.page_number, slot)] if page is not None and slot is not None else []
        return []

    if tool_name == "reset_workspace":
        return [(p.page_number, s) for p in project.pages for s in p.slots.values()]

    if target_page is not None and target_slot_id:
        if target_slot_id == "all":
            if 1 <= target_page <= len(project.pages):
                return [(target_page, s) for s in project.pages[target_page - 1].slots.values()]
            return []
        page, slot = _resolve_target_slot_safe(project, target_slot_id, target_page)
        return [(page.page_number, slot)] if page is not None and slot is not None else []

    return []


def _stage_action_from_tool(
    canon_name: str,
    args: dict[str, Any],
    *,
    working_project: ProjectState,
    persisted_project: ProjectState,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry | None = None,
    project_dir: Path | None = None,
) -> tuple[PlannedAction, dict[str, Any]]:
    """Validate and stage a PlannedAction onto `working_project` (never persisting to disk)."""
    action_id = f"act_{uuid4().hex[:8]}"

    # 1. Execution / GPU / VLM-reroll side-effect tools (validate & stage ONLY)
    if canon_name == "render_and_composite":
        act = str(args.get("action") or "").strip().lower()
        if args.get("model") is not None and _is_video_model(str(args["model"])):
            raise ValueError(f"Video model {args['model']!r} is rejected for still panel rendering")

        if act == "render_slot":
            all_pages = bool(args.get("all_pages", False))
            raw_sid = args.get("slot_id")
            sid = str(raw_sid or ("all" if all_pages else "s1")).strip()
            w_targets = _resolve_render_slot_targets(
                working_project,
                args,
                require_match=True,
            )

            eid_req = args.get("engine_id")
            if eid_req:
                eng = config_manager.get_engine(str(eid_req))
                if eng is None:
                    raise UnknownEngineError(f"Unknown engine: {eid_req!r}")
                if not eng.enabled:
                    raise EngineUnavailableError(f"Engine {eid_req!r} is disabled")
                if eng.role not in {"image", "both"}:
                    raise ValueError(f"Engine {eid_req!r} cannot render images")

            p_targets = _resolve_render_slot_targets(
                persisted_project,
                args,
                require_match=False,
            )
            p_by_key = {(p_num, sl.slot_id): sl for p_num, sl in p_targets}

            has_existing = False
            locked_flag = False
            req_prot = False
            for target_pnum, w_slot in w_targets:
                target_check = p_by_key.get((target_pnum, w_slot.slot_id)) or w_slot
                if target_check.renders or target_check.active_render_id:
                    has_existing = True
                if _slot_is_locked_or_approved(target_check):
                    locked_flag = True
                _, _, slot_req_prot = _engine_requires_human_approval(
                    eid_req, w_slot, working_project, config_manager
                )
                if slot_req_prot:
                    req_prot = True

            distinct_pages = {target_pnum for target_pnum, _ in w_targets}
            kind: ActionKind = "batch_multi_page" if (all_pages or len(distinct_pages) > 1) else (
                "reroll_render" if has_existing else "render_empty_or_draft"
            )
            target_page: int | None = None if all_pages else _coerce_page_number(args.get("page_number"))
            eff_sid = (
                w_targets[0][1].slot_id
                if (not all_pages and sid != "all" and len(w_targets) == 1)
                else sid
            )
            eff_eid, _, _ = _engine_requires_human_approval(
                eid_req,
                w_targets[0][1] if len(w_targets) == 1 else None,
                working_project,
                config_manager,
            )
            page_desc = "all" if all_pages else str(target_page)
            summary = f"Render p{page_desc}_{eff_sid} via {eff_eid}"
            pa = PlannedAction(
                action_id=action_id,
                kind=kind,
                target_page=target_page,
                target_slot_id=eff_sid,
                targets_locked_or_approved=locked_flag,
                requires_protected_node=req_prot,
                summary=summary,
                diff_preview={
                    "action": "render_slot",
                    "page_number": target_page,
                    "all_pages": all_pages,
                    "slot_id": eff_sid,
                    "engine_id": eff_eid,
                },
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": kind, "summary": summary}

        if act == "composite_page":
            if bool(args.get("all_pages")):
                summary = f"Composite all {len(working_project.pages)} B5 pages"
                pa = PlannedAction(
                    action_id=action_id,
                    kind="edit_layout",
                    target_page=None,
                    summary=summary,
                    diff_preview={"action": "composite_page", "all_pages": True},
                    tool_name=canon_name,
                    tool_args=sanitize_for_json(args),
                )
                return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "edit_layout", "summary": summary}
            pnum = _coerce_page_number(args.get("page_number"))
            if pnum < 1 or pnum > len(working_project.pages):
                raise SlotNotFoundError(f"Page {pnum} not found")
            summary = f"Composite B5 page {pnum}"
            pa = PlannedAction(
                action_id=action_id,
                kind="edit_layout",
                target_page=pnum,
                summary=summary,
                diff_preview={"action": "composite_page", "page_number": pnum},
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "edit_layout", "summary": summary}

        if act in {"export_pdf", "export_continuity"}:
            summary = "Export 300 DPI Tankobon PDF" if act == "export_pdf" else "Export continuity sheet"
            pa = PlannedAction(
                action_id=action_id,
                kind="edit_layout",
                summary=summary,
                diff_preview={"action": act},
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "edit_layout", "summary": summary}

        if act in {"render_cast_sheet", "build_turnaround"}:
            pid = str(args.get("profile_id") or "").strip()
            if not pid:
                raise ValueError(f"profile_id is required for {act}")
            if pid not in working_project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            state_id_req = str(args.get("state_id") or "").strip() or None
            if act == "render_cast_sheet" and state_id_req is not None:
                if state_id_req not in working_project.cast[pid].wardrobe_states:
                    raise ValueError(
                        f"Wardrobe state {state_id_req!r} not found on character {pid!r}"
                    )
            eid_req = args.get("engine_id")
            if eid_req:
                eng = config_manager.get_engine(str(eid_req))
                if eng is None:
                    raise UnknownEngineError(f"Unknown engine: {eid_req!r}")
                if not eng.enabled:
                    raise EngineUnavailableError(f"Engine {eid_req!r} is disabled")
                if eng.role not in {"image", "both"}:
                    raise ValueError(f"Engine {eid_req!r} cannot render images")
            eff_eid, _, req_prot = _engine_requires_human_approval(
                eid_req, None, working_project, config_manager
            )
            state_desc = f" ({state_id_req})" if (act == "render_cast_sheet" and state_id_req) else ""
            summary = (
                f"Build 3-view stitched turnaround for {pid} via {eff_eid}"
                if act == "build_turnaround"
                else f"Generate cast sheet for {pid}{state_desc} via {eff_eid}"
            )
            diff_p: dict[str, Any] = {
                "action": act,
                "profile_id": pid,
                "engine_id": eff_eid,
            }
            if act == "render_cast_sheet" and state_id_req is not None:
                diff_p["state_id"] = state_id_req
            pa = PlannedAction(
                action_id=action_id,
                kind="render_empty_or_draft",
                requires_protected_node=req_prot,
                summary=summary,
                diff_preview=diff_p,
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {
                "ok": True,
                "staged": True,
                "action_id": action_id,
                "kind": "render_empty_or_draft",
                "summary": summary,
            }

        if act == "render_location_sheet":
            lid = str(args.get("location_id") or "").strip()
            if not lid:
                raise ValueError("location_id is required for render_location_sheet")
            if lid not in working_project.locations:
                raise ValueError(f"Location profile {lid!r} not found")
            eid_req = args.get("engine_id")
            if eid_req:
                eng = config_manager.get_engine(str(eid_req))
                if eng is None:
                    raise UnknownEngineError(f"Unknown engine: {eid_req!r}")
                if not eng.enabled:
                    raise EngineUnavailableError(f"Engine {eid_req!r} is disabled")
                if eng.role not in {"image", "both"}:
                    raise ValueError(f"Engine {eid_req!r} cannot render images")
            eff_eid, _, req_prot = _engine_requires_human_approval(
                eid_req, None, working_project, config_manager
            )
            summary = f"Generate location plate for {lid} via {eff_eid}"
            pa = PlannedAction(
                action_id=action_id,
                kind="render_empty_or_draft",
                requires_protected_node=req_prot,
                summary=summary,
                diff_preview={
                    "action": "render_location_sheet",
                    "location_id": lid,
                    "engine_id": eff_eid,
                },
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {
                "ok": True,
                "staged": True,
                "action_id": action_id,
                "kind": "render_empty_or_draft",
                "summary": summary,
            }

        raise ValueError(f"Unsupported render_and_composite action: {act!r}")

    if canon_name == "audit_panel_qa":
        pnum = _coerce_page_number(args.get("page_number"))
        sid = str(args.get("slot_id") or "").strip()
        if not sid:
            raise ValueError("slot_id is required for audit_panel_qa")
        if "max_rerolls" in args and args["max_rerolls"] is not None:
            _coerce_strict_int(args["max_rerolls"], field_name="max_rerolls")
        if "seed_bump" in args and args["seed_bump"] is not None:
            _coerce_strict_int(
                args["seed_bump"],
                field_name="seed_bump",
                min_value=1,
                max_value=100000,
            )
        _, w_slot = _resolve_target_slot_safe(working_project, sid, pnum)
        if w_slot is None:
            raise SlotNotFoundError(f"Slot {sid!r} not found on page {pnum}")
        if not w_slot.renders:
            raise FileNotFoundError(f"Slot {w_slot.panel_id} has no rendered image to audit")
        _, p_slot = _resolve_target_slot_safe(persisted_project, w_slot.slot_id, pnum)
        locked_flag = _slot_is_locked_or_approved(p_slot or w_slot)
        _, _, req_prot = _engine_requires_human_approval(
            args.get("engine_id") if _is_image_engine(args.get("engine_id"), config_manager) else None,
            w_slot,
            working_project,
            config_manager,
        )
        summary = f"QA + bounded auto-reroll on p{pnum}_{w_slot.slot_id}"
        pa = PlannedAction(
            action_id=action_id,
            kind="vlm_auto_reroll",
            target_page=pnum,
            target_slot_id=w_slot.slot_id,
            targets_locked_or_approved=locked_flag,
            requires_protected_node=req_prot,
            summary=summary,
            diff_preview={"page_number": pnum, "slot_id": w_slot.slot_id, "auto_reroll": True},
            tool_name=canon_name,
            tool_args=sanitize_for_json(args),
        )
        return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "vlm_auto_reroll", "summary": summary}

    if canon_name == "configure_engines_and_inpaint":
        act = str(args.get("action") or "").strip().lower()
        if act == "inpaint_slot":
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "").strip()
            if not sid:
                raise ValueError("slot_id is required for inpaint_slot")
            _, w_slot = _resolve_target_slot_safe(working_project, sid, pnum)
            if w_slot is None:
                raise SlotNotFoundError(f"Slot {sid!r} not found on page {pnum}")
            if not w_slot.renders:
                raise FileNotFoundError(f"Slot {w_slot.panel_id} has no rendered image to inpaint")
            _, p_slot = _resolve_target_slot_safe(persisted_project, w_slot.slot_id, pnum)
            locked_flag = _slot_is_locked_or_approved(p_slot or w_slot)
            eff_eid, _, req_prot = _engine_requires_human_approval(
                args.get("engine_id"), w_slot, working_project, config_manager
            )
            summary = f"Inpaint p{pnum}_{w_slot.slot_id} via {eff_eid}"
            pa = PlannedAction(
                action_id=action_id,
                kind="reroll_render",
                target_page=pnum,
                target_slot_id=w_slot.slot_id,
                targets_locked_or_approved=locked_flag,
                requires_protected_node=req_prot,
                summary=summary,
                diff_preview={"action": "inpaint_slot", "page_number": pnum, "slot_id": w_slot.slot_id, "engine_id": eff_eid},
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "reroll_render", "summary": summary}

        if act == "reset_wedged":
            eid = args.get("engine_id")
            if eid and config_manager.get_engine(str(eid)) is None:
                raise UnknownEngineError(f"Unknown engine: {eid!r}")
            summary = f"Clear wedged flag on {eid or 'all engines'}"
            pa = PlannedAction(
                action_id=action_id,
                kind="edit_metadata",
                summary=summary,
                diff_preview={"action": "reset_wedged", "engine_id": eid},
                tool_name=canon_name,
                tool_args=sanitize_for_json(args),
            )
            return pa, {"ok": True, "staged": True, "action_id": action_id, "kind": "edit_metadata", "summary": summary}

    if canon_name == "swap_models":
        act = str(args.get("action") or "").strip().lower()
        if act in {"load_model", "unload_model", "download_model"}:
            eid = str(
                args.get("engine_id") or working_project.default_image_engine_id or ""
            ).strip()
            eng = config_manager.get_engine(eid) if eid else None
            if eng is None:
                raise UnknownEngineError(f"Unknown engine: {eid!r}")
            req_prot = bool(eng.guard_policy and eng.guard_policy.require_human_approval)
            model_val = str(args.get("model") or "").strip()
            if act in {"load_model", "download_model"}:
                model_val = validate_model_filename(model_val)
                if eng.adapter == "draw_things_grpc" and _is_video_model(model_val):
                    raise ValueError(
                        f"Video model {model_val!r} is rejected for still panel rendering"
                    )
                if act == "download_model" and not (
                    model_val.endswith(".ckpt") or model_val.endswith(".ckpt-tensordata")
                ):
                    raise ValueError(
                        f"Draw Things checkpoints must end with .ckpt or .ckpt-tensordata, got {model_val!r}"
                    )
            clean_args = sanitize_for_json({**args, "action": act, "engine_id": eng.id})
            if model_val:
                clean_args["model"] = model_val
            summary_map = {
                "load_model": f"Load model {model_val} on {eng.id}",
                "unload_model": f"Unload active model on {eng.id}",
                "download_model": f"Download model {model_val} to {eng.id}",
            }
            pa = PlannedAction(
                action_id=action_id,
                kind="manage_engine_model",
                targets_locked_or_approved=False,
                requires_protected_node=req_prot,
                summary=summary_map[act],
                diff_preview={"action": act, "engine_id": eng.id, "model": model_val or None},
                tool_name=canon_name,
                tool_args=clean_args,
            )
            return pa, {
                "ok": True,
                "staged": True,
                "action_id": action_id,
                "kind": "manage_engine_model",
                "summary": summary_map[act],
            }

    # 1b. Director Harness Writers' Room tools (validate/stage onto working_project)
    if canon_name == "plan_story_spine":
        raw_spine = args.get("spine")
        raw_beats = args.get("page_beats")
        if raw_spine is not None:
            if not isinstance(raw_spine, dict):
                raise ValueError("plan_story_spine 'spine' must be an object")
            working_project.story_spine = StorySpine.model_validate(raw_spine)
        if raw_beats is not None:
            if not isinstance(raw_beats, list):
                raise ValueError("plan_story_spine 'page_beats' must be a list")
            working_project.page_beats = [
                PageCausalBeat.model_validate(b) for b in raw_beats if isinstance(b, dict)
            ]
        gen_flag = bool(
            args.get("generate_with_llm", raw_spine is None or raw_beats is None)
        )
        summary = (
            "Lock Story Spine & Causal Page Beats"
            + (" (with LLM synthesis)" if gen_flag and (raw_spine is None or raw_beats is None) else "")
        )
        pa = PlannedAction(
            action_id=action_id,
            kind="edit_metadata",
            targets_locked_or_approved=False,
            requires_protected_node=False,
            summary=summary,
            diff_preview={
                "has_explicit_spine": raw_spine is not None,
                "explicit_beats": len(raw_beats) if isinstance(raw_beats, list) else 0,
                "generate_with_llm": gen_flag,
            },
            tool_name=canon_name,
            tool_args=sanitize_for_json(args),
        )
        return pa, {
            "ok": True,
            "staged": True,
            "action_id": action_id,
            "kind": "edit_metadata",
            "summary": summary,
        }

    if canon_name == "run_writers_room_polish":
        raw_spine = args.get("spine")
        if raw_spine is not None:
            if not isinstance(raw_spine, dict):
                raise ValueError("run_writers_room_polish 'spine' must be an object")
            working_project.story_spine = StorySpine.model_validate(raw_spine)
        mode_val = str(args.get("pipeline_mode") or "full_4pass").strip().lower()
        if mode_val not in {"auto", "standard", "full_4pass"}:
            mode_val = "full_4pass"
        det_only = bool(args.get("deterministic_only", False))
        summary = (
            "Run deterministic Writers' Room line editor"
            if det_only
            else f"Run 4-Pass Writers' Room polish ({mode_val}, artwork preserved)"
        )
        pa = PlannedAction(
            action_id=action_id,
            kind="edit_text_prompt",
            targets_locked_or_approved=False,
            requires_protected_node=False,
            summary=summary,
            diff_preview={
                "pipeline_mode": "deterministic" if det_only else mode_val,
                "run_cold_reader": bool(args.get("run_cold_reader", True)),
                "max_editor_passes": int(args.get("max_editor_passes", 2)),
            },
            tool_name=canon_name,
            tool_args=sanitize_for_json(args),
        )
        return pa, {
            "ok": True,
            "staged": True,
            "action_id": action_id,
            "kind": "edit_text_prompt",
            "summary": summary,
        }

    # 2. In-memory state mutation tools (apply to `working_project` only + stage PlannedAction)
    installed_loras = _get_installed_lora_names(config_manager, engine_registry, working_project)
    res = _apply_state_mutation_in_place(
        working_project,
        canon_name,
        args,
        config_manager=config_manager,
        installed_loras=installed_loras,
        project_dir=project_dir,
    )

    kind, target_page, target_slot_id, locked_flag = _classify_staged_mutation(
        canon_name,
        args,
        persisted_project=persisted_project,
        working_project=working_project,
    )
    pa = PlannedAction(
        action_id=action_id,
        kind=kind,
        target_page=target_page,
        target_slot_id=target_slot_id,
        targets_locked_or_approved=locked_flag,
        requires_protected_node=False,
        summary=_sanitize_staged_summary_for_chat(str(res.get("summary") or canon_name)) or canon_name,
        diff_preview=sanitize_for_json(res.get("diff_preview") or {}),
        tool_name=canon_name,
        tool_args=sanitize_for_json(args),
    )
    return pa, {**res, "staged": True, "action_id": action_id, "kind": kind}


def _is_image_engine(engine_id: str | None, config_manager: ConfigManager | None) -> bool:
    if not engine_id or config_manager is None:
        return False
    eng = config_manager.get_engine(str(engine_id))
    return bool(eng and eng.role in {"image", "both"})


def _classify_staged_mutation(
    canon_name: str,
    args: dict[str, Any],
    *,
    persisted_project: ProjectState,
    working_project: ProjectState,
) -> tuple[ActionKind, int | None, str | None, bool]:
    target_slots = _target_slots_for_action(canon_name, args, persisted_project)
    locked = any(_slot_is_locked_or_approved(s) for _, s in target_slots)

    if canon_name == "update_project_metadata":
        return "edit_metadata", None, None, False
    if canon_name == "manage_character_profile":
        return "edit_cast", None, None, locked
    if canon_name == "plan_chapter_outline":
        return "edit_metadata", None, None, False
    if canon_name == "manage_location_bible":
        if str(args.get("action") or "").strip().lower() == "bind":
            pnum = _coerce_page_number(args.get("page_number")) if args.get("page_number") is not None else 1
            sid = str(args.get("slot_id") or "").strip() or None
            return "edit_text_prompt", pnum, (None if sid == "all" else sid), locked
        return "edit_metadata", None, None, False
    if canon_name == "update_continuity_ledger":
        return "edit_metadata", None, None, False
    if canon_name == "manage_worldbook":
        return "edit_metadata", None, None, False
    if canon_name == "plan_issue_pages":
        return "edit_layout", None, None, locked
    if canon_name == "manage_page":
        act = str(args.get("action") or "").lower()
        pnum = (
            _coerce_page_number(args["page_number"])
            if args.get("page_number") is not None
            else (1 if act in {"switch_template", "update"} else None)
        )
        return "edit_layout", pnum, None, locked
    if canon_name == "write_page_panels":
        pnum = _coerce_page_number(args.get("page_number"))
        kind: ActionKind = "edit_layout" if (args.get("template_id") or args.get("koma_template")) else "edit_text_prompt"
        return kind, pnum, None, locked
    if canon_name == "update_panel_slot":
        pnum = _coerce_page_number(args.get("page_number"))
        raw_sid = str(args.get("slot_id") or "")
        _, p_slot = _resolve_target_slot_safe(persisted_project, raw_sid, pnum)
        _, w_slot = _resolve_target_slot_safe(working_project, raw_sid, pnum)
        eff_sid = (w_slot or p_slot).slot_id if (w_slot or p_slot) is not None else raw_sid
        kind = "edit_layout" if args.get("recomposite") else "edit_text_prompt"
        return kind, pnum, eff_sid, locked
    if canon_name == "update_cover_typography":
        pnum = _coerce_page_number(args["page_number"]) if args.get("page_number") is not None else None
        kind = "edit_layout" if args.get("recomposite") else "edit_metadata"
        return kind, pnum, None, False
    if canon_name == "swap_models":
        act = str(args.get("action") or "").lower()
        scope = str(args.get("scope") or "").strip().lower()
        pnum = _coerce_page_number(args["page_number"]) if args.get("page_number") is not None else None
        sid = str(args.get("slot_id") or "").strip() or None
        if act == "swap_llm" or scope == "project":
            return "edit_metadata", None, None, locked
        if sid and scope != "page":
            return "edit_text_prompt", pnum if pnum is not None else 1, sid, locked
        if scope == "page" or pnum is not None:
            return "edit_text_prompt", pnum if pnum is not None else 1, None, locked
        return "edit_metadata", None, None, locked
    if canon_name == "configure_engines_and_inpaint":
        act = str(args.get("action") or "").lower()
        if act == "recenter_crop":
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "")
            return "edit_layout", pnum, sid, locked
        sid = str(args.get("slot_id") or "").strip() or None
        scope = str(args.get("scope") or ("slot" if sid else "project")).lower()
        if scope == "slot" and sid:
            pnum = _coerce_page_number(args.get("page_number"))
            return "edit_text_prompt", pnum, sid, locked
        return "edit_metadata", None, None, False
    if canon_name == "reset_workspace":
        return "batch_multi_page", None, None, locked
    return "edit_metadata", None, None, False


# ---------------------------------------------------------------------------
# Autonomy Levels 1-5 Deterministic Policy Gate (`evaluate_plan`)
# ---------------------------------------------------------------------------


def evaluate_plan(
    plan: ActionPlan,
    autonomy_level: AutonomyLevel | int,
    project: ProjectState,
    config_manager: ConfigManager | None = None,
    engine_registry: EngineRegistry | None = None,
    *,
    registry: EngineRegistry | None = None,
) -> ActionPlan:
    """
    Evaluate an ActionPlan against Autonomy Levels 1-5 and hard safety invariants:
    - Locked or approved slots ALWAYS require human approval (even at L5).
    - Protected Nodes (guard_policy.require_human_approval) without valid human lease
      ALWAYS require human approval (even at L5).
    """
    eff_level = max(1, min(5, int(autonomy_level)))
    eff_registry = engine_registry or registry
    allowed_kinds = AUTO_KINDS_BY_LEVEL[eff_level]

    reasons: list[str] = []
    render_pages: set[int] = set()

    for action in plan.actions:
        # 1. Re-verify lock/approval state against `project` via unified target resolver
        target_slots = _target_slots_for_action(
            action.tool_name,
            action.tool_args,
            project,
            target_page=action.target_page,
            target_slot_id=action.target_slot_id,
        )
        if any(_slot_is_locked_or_approved(slot) for _, slot in target_slots):
            action.targets_locked_or_approved = True

        # 2. Re-verify Protected Node requirement via ConfigManager & ApprovalGate
        if action.kind in _RENDER_ACTION_KINDS:
            req_eid = action.tool_args.get("engine_id")
            if action.tool_name == "audit_panel_qa" and not _is_image_engine(req_eid, config_manager):
                req_eid = None
            elif (
                action.tool_name == "render_and_composite"
                and str(action.tool_args.get("action") or "").lower()
                in {"render_cast_sheet", "build_turnaround", "render_location_sheet"}
                and req_eid is None
                and isinstance(action.diff_preview, dict)
                and action.diff_preview.get("engine_id")
            ):
                req_eid = action.diff_preview.get("engine_id")

            if target_slots:
                for pnum, slot in target_slots:
                    render_pages.add(pnum)
                    eff_eid, eng, req_prot = _engine_requires_human_approval(
                        req_eid, slot, project, config_manager
                    )
                    if req_prot:
                        action.requires_protected_node = True
                        is_leased = bool(
                            eff_registry is not None
                            and eng is not None
                            and eff_registry.approval_gate.is_approved(eng, panel_id=slot.panel_id)
                        )
                        if not is_leased:
                            reasons.append(f"protected_node_gate:{eff_eid}")
                    elif action.requires_protected_node:
                        reasons.append(f"protected_node_gate:{eff_eid}")
            else:
                if action.target_page is not None:
                    render_pages.add(action.target_page)
                eff_eid, eng, req_prot = _engine_requires_human_approval(
                    req_eid, None, project, config_manager
                )
                if req_prot:
                    action.requires_protected_node = True
                    is_leased = bool(
                        eff_registry is not None
                        and eng is not None
                        and eff_registry.approval_gate.is_approved(eng, panel_id=None)
                    )
                    if not is_leased:
                        reasons.append(f"protected_node_gate:{eff_eid}")
                elif action.requires_protected_node:
                    reasons.append(f"protected_node_gate:{eff_eid}")

        # 2b. Engine model lifecycle gate (Protected Node + mandatory download approval)
        if action.kind == "manage_engine_model":
            req_eid = str(action.tool_args.get("engine_id") or project.default_image_engine_id or "").strip()
            eng = config_manager.get_engine(req_eid) if (config_manager and req_eid) else None
            if eng is not None and eng.guard_policy and eng.guard_policy.require_human_approval:
                action.requires_protected_node = True
                is_leased = bool(
                    eff_registry is not None
                    and eff_registry.approval_gate.is_approved(eng, panel_id=None)
                )
                if not is_leased:
                    reasons.append(f"protected_node_gate:{eng.id}")
            elif action.requires_protected_node:
                reasons.append(f"protected_node_gate:{req_eid or 'unknown'}")

            sub_act = str(action.tool_args.get("action") or "").strip().lower()
            if sub_act == "download_model":
                reasons.append("download_model_requires_human_approval")

        # 3. Hard lock invariant
        if action.targets_locked_or_approved:
            ref = (
                f"p{action.target_page}_{action.target_slot_id}"
                if action.target_page and action.target_slot_id
                else action.tool_name
            )
            reasons.append(f"targets_locked_panel:{ref}")

        # 4. Autonomy kind gate
        if action.kind not in allowed_kinds:
            reasons.append(f"autonomy_l{eff_level}_requires_approval:{action.kind}")

    # Multi-page rendering spans >1 distinct page -> batch_multi_page gate
    if len(render_pages) > 1 and "batch_multi_page" not in allowed_kinds:
        reasons.append(f"autonomy_l{eff_level}_requires_approval:batch_multi_page")

    plan.autonomy_level = eff_level  # type: ignore[assignment]
    plan.approval_reasons = list(dict.fromkeys(reasons))
    plan.requires_approval = bool(plan.approval_reasons) if plan.actions else False
    return plan


# ---------------------------------------------------------------------------
# Transactional Plan Execution (`approve_plan`, `reject_plan`, `apply_actions`)
# ---------------------------------------------------------------------------


_PLAN_EXEC_LOCKS_GUARD = threading.Lock()
_PLAN_EXEC_LOCKS: dict[str, threading.RLock] = {}


def _get_plan_execution_lock(slug: str) -> threading.RLock:
    with _PLAN_EXEC_LOCKS_GUARD:
        lock = _PLAN_EXEC_LOCKS.get(slug)
        if lock is None:
            lock = threading.RLock()
            _PLAN_EXEC_LOCKS[slug] = lock
        return lock


def _affected_pages_for_actions(
    actions: list[PlannedAction],
    project: ProjectState,
) -> list[int]:
    pages: list[int] = []
    seen: set[int] = set()
    for act in actions:
        if act.target_page is not None and 1 <= act.target_page <= len(project.pages):
            if act.target_page not in seen:
                seen.add(act.target_page)
                pages.append(act.target_page)
        for pnum, _ in _target_slots_for_action(
            act.tool_name,
            act.tool_args,
            project,
            target_page=act.target_page,
            target_slot_id=act.target_slot_id,
        ):
            if 1 <= pnum <= len(project.pages) and pnum not in seen:
                seen.add(pnum)
                pages.append(pnum)
    if not pages and project.pages and actions:
        pages.append(1)
    return pages


def _check_actions_locks_on_project(
    actions: list[PlannedAction],
    project: ProjectState,
    *,
    override_locked: bool,
) -> None:
    if override_locked:
        return
    for act in actions:
        target_slots = _target_slots_for_action(
            act.tool_name,
            act.tool_args,
            project,
            target_page=act.target_page,
            target_slot_id=act.target_slot_id,
        )
        for _, slot in target_slots:
            if _slot_is_locked_or_approved(slot):
                raise SlotLockedError(
                    f"Slot {slot.panel_id} is locked/approved; pass override_locked=True to modify."
                )


def _execute_single_action(
    act: PlannedAction,
    *,
    slug: str,
    override_locked: bool,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    tool = act.tool_name
    args = dict(act.tool_args)

    if tool == "swap_models" and str(args.get("action") or "").strip().lower() in {
        "load_model",
        "unload_model",
        "download_model",
    }:
        sub = str(args.get("action") or "").strip().lower()
        eid = str(args.get("engine_id") or project_store.get_project(slug).default_image_engine_id or "").strip()
        eng = config_manager.get_engine(eid) if eid else None
        if eng is None:
            raise UnknownEngineError(f"Unknown engine: {eid!r}")
        if sub == "load_model":
            op_res = load_engine_model(
                eng,
                EngineModelLoadRequest(
                    model=str(args.get("model") or ""),
                    persist_default=bool(args.get("persist_default", True)),
                    prewarm=bool(args.get("prewarm", True)),
                    project_slug=slug,
                    page_number=args.get("page_number"),
                    slot_id=args.get("slot_id"),
                ),
                config_manager=config_manager,
                registry=engine_registry,
                sse_bus=sse_bus,
                project_store=project_store,
            )
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                **op_res,
                "summary": act.summary,
            }
        if sub == "unload_model":
            op_res = unload_engine_model(
                eng,
                EngineModelUnloadRequest(
                    reason=str(args.get("reason") or "Showrunner unload_model"),
                    clear_default=bool(args.get("clear_default", False)),
                ),
                config_manager=config_manager,
                registry=engine_registry,
                sse_bus=sse_bus,
            )
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                **op_res,
                "summary": act.summary,
            }
        op_res = download_engine_model(
            eng,
            EngineModelDownloadRequest(
                model=str(args.get("model") or ""),
                download_url=args.get("download_url"),
                sha256=args.get("sha256"),
                set_as_default=bool(args.get("set_as_default", False)),
                async_download=False,
            ),
            config_manager=config_manager,
            registry=engine_registry,
            sse_bus=sse_bus,
        )
        return {
            "action_id": act.action_id,
            "tool_name": tool,
            "kind": act.kind,
            **op_res,
            "summary": act.summary,
        }

    if tool == "plan_story_spine":
        with project_store.get_lock(slug):
            working = project_store.get_project(slug).model_copy(deep=True)
        seed_spine: StorySpine | None = (
            WritersRoomSpine.model_validate(args["spine"])
            if isinstance(args.get("spine"), dict)
            else None
        )
        seed_beats: list[PageCausalBeat] | None = (
            [PageCausalBeat.model_validate(b) for b in args["page_beats"] if isinstance(b, dict)]
            if isinstance(args.get("page_beats"), list)
            else None
        )
        if seed_spine is not None:
            working.story_spine = seed_spine
        if seed_beats is not None:
            working.page_beats = list(seed_beats)
        gen_flag = bool(
            args.get("generate_with_llm", seed_spine is None or seed_beats is None)
        )
        used_llm = False
        if gen_flag and (seed_spine is None or seed_beats is None):
            writer_eng = _select_writer_engine(config_manager, working, args.get("engine_id"))
            writer_adapter = (
                engine_registry.get_writer_adapter(writer_eng.adapter)
                if writer_eng is not None
                else None
            )
            if writer_eng is not None and writer_adapter is not None:
                used_llm = True
                sr_spine_fast = (
                    bool(args["fast_local"])
                    if args.get("fast_local") is not None
                    else is_local_writer_engine(writer_eng)
                )

                def _sr_spine_call(system_prompt: str, user_prompt: str) -> str:
                    clean_txt, _ = call_writers_room_adapter_chat(
                        writer_adapter,
                        writer_eng,
                        [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        model=args.get("model"),
                        temperature=0.35,
                        fast_local=sr_spine_fast,
                        pass_kind="spine",
                    )
                    return clean_txt

                plan_story_spine_and_beats_with_llm(
                    working,
                    llm_call=_sr_spine_call,
                    seed_spine=seed_spine,
                    seed_page_beats=seed_beats,
                )
        with project_store.get_lock(slug):
            fresh = project_store.get_project(slug)
            if working.story_spine is not None:
                fresh.story_spine = working.story_spine
            if working.page_beats:
                fresh.page_beats = list(working.page_beats)
            project_store.save_project(fresh)
        return {
            "action_id": act.action_id,
            "tool_name": tool,
            "kind": act.kind,
            "ok": True,
            "generated_by_llm": used_llm,
            "summary": (
                f"Locked Story Spine & {len(working.page_beats)} causal page beat(s)"
            ),
            "story_spine": working.story_spine.model_dump(mode="json") if working.story_spine else None,
            "page_beats": [pb.model_dump(mode="json") for pb in working.page_beats],
        }

    if tool == "run_writers_room_polish":
        with project_store.get_lock(slug):
            working = project_store.get_project(slug).model_copy(deep=True)
        seed_spine_rw: StorySpine | None = (
            WritersRoomSpine.model_validate(args["spine"])
            if isinstance(args.get("spine"), dict)
            else None
        )
        if seed_spine_rw is not None:
            working.story_spine = seed_spine_rw
        det_only = bool(args.get("deterministic_only", False))
        mode_val = str(args.get("pipeline_mode") or "full_4pass").strip().lower()
        if mode_val not in {"auto", "standard", "full_4pass"}:
            mode_val = "full_4pass"
        run_cr = bool(args.get("run_cold_reader", True))
        max_ed = max(0, min(3, _coerce_strict_int(args.get("max_editor_passes"), field_name="max_editor_passes", default=2)))

        writer_eng = (
            None
            if det_only
            else _select_writer_engine(config_manager, working, args.get("engine_id"))
        )
        writer_adapter = (
            engine_registry.get_writer_adapter(writer_eng.adapter)
            if writer_eng is not None
            else None
        )
        if det_only or writer_eng is None or writer_adapter is None:
            det_res = deterministic_line_editor(working)
            rw_summary = (
                f"Deterministic Writers' Room polish: slop_issues={det_res['slop_audit']['slop_issue_count']}"
            )
            rw_meta: dict[str, Any] = {"deterministic_only": True, **det_res}
        else:
            sr_fast_local = (
                bool(args["fast_local"])
                if args.get("fast_local") is not None
                else (writer_eng.adapter == "tiiny_ai")
            )

            def _sr_wr_call(system_prompt: str, user_prompt: str) -> str:
                sys_head = system_prompt[:120].upper()
                if "COLD-READER" in sys_head:
                    pkind = "cold_reader"
                elif "PASS 1" in sys_head or "PASS 2" in sys_head:
                    pkind = "spine"
                else:
                    pkind = "dialogue"
                clean_txt, _ = call_writers_room_adapter_chat(
                    writer_adapter,
                    writer_eng,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=args.get("model"),
                    temperature=0.25 if pkind == "cold_reader" else 0.45,
                    fast_local=sr_fast_local,
                    pass_kind=pkind,  # type: ignore[arg-type]
                )
                return clean_txt

            rw_res = rewrite_project_dialogue_with_llm(
                working,
                llm_call=_sr_wr_call,
                spine=seed_spine_rw,
                max_editor_passes=max_ed,
                pipeline_mode=mode_val,  # type: ignore[arg-type]
                run_cold_reader=run_cr,
                fast_local=sr_fast_local,
                cancel_event=cancel_event,
            )
            rw_summary = (
                f"4-Pass Writers' Room polish: slop {rw_res['before']['slop_issue_count']} -> "
                f"{rw_res['after']['slop_issue_count']}, coherence={rw_res['coherence_after']['coherence_score']}/100"
            )
            rw_meta = {
                "deterministic_only": False,
                "passes_executed": rw_res.get("passes_executed", []),
                "coherence_after": rw_res.get("coherence_after"),
                "cold_reader_after": rw_res.get("cold_reader_after"),
                "after": rw_res.get("after"),
            }

        with project_store.get_lock(slug):
            fresh = project_store.get_project(slug)
            work_by_num = {p.page_number: p for p in working.pages}
            for pg in fresh.pages:
                wpg = work_by_num.get(pg.page_number)
                if wpg is None:
                    continue
                pg.dynamic_gutter_crossing = bool(wpg.dynamic_gutter_crossing)
                for sid, sl in pg.slots.items():
                    wsl = wpg.slots.get(sid)
                    if wsl is None:
                        continue
                    sl.balloons = wsl.balloons
                    sl.captions = wsl.captions
                    sl.breakout_edges = list(wsl.breakout_edges)
                    sl.breakout_strength = float(wsl.breakout_strength)
            if working.story_spine is not None:
                fresh.story_spine = working.story_spine
            if working.page_beats:
                fresh.page_beats = list(working.page_beats)
            if working.latest_story_audit is not None:
                fresh.latest_story_audit = working.latest_story_audit
            project_store.save_project(fresh)

        return {
            "action_id": act.action_id,
            "tool_name": tool,
            "kind": act.kind,
            "ok": True,
            "summary": rw_summary,
            **rw_meta,
        }

    # State mutation tools
    if tool in {
        "update_project_metadata",
        "manage_character_profile",
        "plan_chapter_outline",
        "manage_location_bible",
        "update_continuity_ledger",
        "manage_worldbook",
        "plan_issue_pages",
        "manage_page",
        "write_page_panels",
        "update_panel_slot",
        "update_cover_typography",
        "swap_models",
        "reset_workspace",
    } or (
        tool == "configure_engines_and_inpaint"
        and str(args.get("action") or "").lower() in {"configure", "set_default_engines", "recenter_crop"}
    ):
        with project_store.get_lock(slug):
            proj = project_store.get_project(slug)
            _check_actions_locks_on_project([act], proj, override_locked=override_locked)
            installed_loras = _get_installed_lora_names(config_manager, engine_registry, proj)
            res = _apply_state_mutation_in_place(
                proj,
                tool,
                args,
                config_manager=config_manager,
                installed_loras=installed_loras,
                project_dir=project_store.project_dir(slug),
            )
            saved = project_store.save_project(proj)

        # If recenter_crop and active render exists, re-extract 512x512 audit crop
        if tool == "configure_engines_and_inpaint" and str(args.get("action") or "").lower() == "recenter_crop":
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "")
            pdir = project_store.project_dir(slug)
            with project_store.get_lock(slug):
                fresh = project_store.get_project(slug)
                _check_actions_locks_on_project([act], fresh, override_locked=override_locked)
                _, slot = project_store.resolve_slot(fresh, sid, page_number=pnum)
                act_ren = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    slot.renders[-1] if slot.renders else None,
                )
                if act_ren is not None:
                    panel_path = resolve_safe_repo_path(act_ren.image_path, pdir)
                    if panel_path is not None and panel_path.is_file():
                        crop_out = pdir / "crops" / f"{act_ren.render_id}_crop_512.png"
                        extract_512_audit_crop(panel_path, slot.crop_center, crop_out)
                        act_ren.crop_512_path = f"crops/{crop_out.name}"
                        project_store.save_project(fresh)

        # If recomposite requested on slot/cover update
        if args.get("recomposite") and tool in {"update_panel_slot", "update_cover_typography"}:
            pnum = _coerce_page_number(args.get("page_number"))
            _composite_single_page(slug, pnum, project_store=project_store, sse_bus=sse_bus)

        return {
            "action_id": act.action_id,
            "tool_name": tool,
            "kind": act.kind,
            "ok": True,
            "summary": res.get("summary") or act.summary,
            "page_count": len(saved.pages),
        }

    if tool == "configure_engines_and_inpaint":
        sub = str(args.get("action") or "").lower()
        if sub == "reset_wedged":
            eid = args.get("engine_id")
            if eid:
                engine_registry.clear_wedged(str(eid))
            else:
                for eng in config_manager.load().engines:
                    engine_registry.clear_wedged(eng.id)
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Cleared wedged state for {eid or 'all engines'}",
            }
        if sub == "inpaint_slot":
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "")
            req = InpaintRequest(
                page_number=pnum,
                engine_id=args.get("engine_id"),
                mask_b64=args.get("mask_b64"),
                mask_path=args.get("mask_path"),
                region=args.get("region"),
                prompt=args.get("prompt"),
                negative_prompt=args.get("negative_prompt"),
                strength=_coerce_strict_float(
                    args.get("strength"), field_name="strength", default=0.42
                ),
                seed=args.get("seed"),
                model=args.get("model"),
                steps=args.get("steps"),
                cfg_scale=args.get("cfg_scale"),
                sampler=args.get("sampler"),
                auto_align=bool(args.get("auto_align", False)),
                override_locked=override_locked,
            )
            inp_res = render_service.inpaint_slot(
                slug, sid, req, cancel_event=cancel_event
            )
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Inpainted p{pnum}_{sid}",
                "render_id": (inp_res.get("render") or {}).get("render_id"),
            }

    if tool == "audit_panel_qa":
        pnum = _coerce_page_number(args.get("page_number"))
        sid = str(args.get("slot_id") or "")
        mr_val = _coerce_strict_int(
            args.get("max_rerolls"), field_name="max_rerolls", default=2
        )
        sb_val = _coerce_strict_int(
            args.get("seed_bump"),
            field_name="seed_bump",
            default=17,
            min_value=1,
            max_value=100000,
        )
        req = SlotQaRequest(
            page_number=pnum,
            use_vlm=bool(args.get("use_vlm", True)),
            vlm_model=args.get("vlm_model"),
            engine_id=args.get("engine_id"),
            auto_reroll=True,
            max_rerolls=max(0, min(3, mr_val)),
            seed_bump=sb_val,
            override_locked=override_locked,
        )
        qa_res = run_slot_qa(
            slug=slug,
            slot_id_or_panel_id=sid,
            req=req,
            config_manager=config_manager,
            project_store=project_store,
            engine_registry=engine_registry,
            render_service=render_service,
            cancel_event=cancel_event,
        )
        rep = qa_res.get("qa_report") or {}
        return {
            "action_id": act.action_id,
            "tool_name": tool,
            "kind": act.kind,
            "ok": True,
            "summary": f"QA auto-reroll p{pnum}_{sid}: score={rep.get('score')} rerolled={qa_res.get('rerolled')}",
            "qa_report": rep,
            "rerolled": bool(qa_res.get("rerolled")),
        }

    if tool == "render_and_composite":
        sub = str(args.get("action") or "").lower()
        if sub == "render_slot":
            if args.get("model") is not None and _is_video_model(str(args["model"])):
                raise ValueError(
                    f"Video model {args['model']!r} is rejected for still panel rendering"
                )
            with project_store.get_lock(slug):
                proj = project_store.get_project(slug)
                _check_actions_locks_on_project([act], proj, override_locked=override_locked)
                targets = _resolve_render_slot_targets(
                    proj,
                    args,
                    target_page=act.target_page,
                    target_slot_id=act.target_slot_id,
                    require_match=True,
                )
            rendered_ids: list[str] = []
            run_qa_flag = bool(args.get("run_qa", False))
            batch_ctx: Any = contextlib.nullcontext()
            # Batch Tiiny Qwen-Image Art Mode once across multi-slot renders (avoids N-1 ~75s LLM<->Qwen swaps!)
            if len(targets) >= 2 and not run_qa_flag:
                try:
                    eng_id_cand = args.get("engine_id") or proj.default_image_engine_id
                    batch_eng = config_manager.get_engine(eng_id_cand) if eng_id_cand else None
                    if (
                        batch_eng is not None
                        and batch_eng.enabled
                        and batch_eng.adapter == "tiiny_ai"
                        and (batch_eng.endpoint or "").strip()
                    ):
                        from panelpress.adapters.tiiny import (
                            TIINY_QWEN_IMAGE_MODEL,
                            TiinyAdapter,
                            tiiny_art_mode,
                        )

                        adp_inst = engine_registry.get_image_adapter("tiiny_ai")
                        if isinstance(adp_inst, TiinyAdapter):
                            pdir_batch = project_store.project_dir(slug)
                            needs_qwen_batch = False
                            explicit_m = str(args.get("model") or "").strip().lower()
                            if "qwen" in explicit_m:
                                needs_qwen_batch = True
                            elif not explicit_m:
                                from panelpress.render_service import resolve_slot_reference_images

                                for _tpnum, tslot in targets:
                                    rpaths, _ = resolve_slot_reference_images(tslot, proj, pdir_batch)
                                    if rpaths:
                                        needs_qwen_batch = True
                                        break
                            if needs_qwen_batch:
                                api_key = (
                                    os.environ.get(batch_eng.api_key_env)
                                    if batch_eng.api_key_env
                                    else None
                                )
                                caller = str((batch_eng.extra or {}).get("caller") or "panelpress")
                                batch_ctx = tiiny_art_mode(
                                    str(batch_eng.endpoint).strip().rstrip("/"),
                                    TIINY_QWEN_IMAGE_MODEL,
                                    npu_cap=batch_eng.npu_cap_pct,
                                    api_key=api_key,
                                    caller=caller,
                                )
                except Exception:
                    batch_ctx = contextlib.nullcontext()

            with batch_ctx:
                for target_pnum, target_slot in targets:
                    req = RenderRequest(
                        page_number=target_pnum,
                        engine_id=args.get("engine_id"),
                        model=args.get("model"),
                        seed=args.get("seed"),
                        steps=args.get("steps"),
                        cfg_scale=args.get("cfg_scale"),
                        sampler=args.get("sampler"),
                        run_qa=run_qa_flag,
                        override_locked=override_locked,
                    )
                    ren_res = render_service.render_slot(
                        slug, target_slot.slot_id, req, cancel_event=cancel_event
                    )
                    rid = (ren_res.get("render") or {}).get("render_id")
                    if rid:
                        rendered_ids.append(rid)
            p_desc = "all" if args.get("all_pages") else str(_coerce_page_number(args.get("page_number")))
            s_desc = str(args.get("slot_id") or ("all" if args.get("all_pages") else "s1"))
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Rendered p{p_desc}_{s_desc}",
                "render_ids": rendered_ids,
            }

        if sub == "composite_page":
            if bool(args.get("all_pages")):
                proj_cur = project_store.get_project(slug)
                comp_paths: list[str] = []
                for pg in proj_cur.pages:
                    comp_paths.append(
                        _composite_single_page(
                            slug, pg.page_number, project_store=project_store, sse_bus=sse_bus
                        )
                    )
                return {
                    "action_id": act.action_id,
                    "tool_name": tool,
                    "kind": act.kind,
                    "ok": True,
                    "summary": f"Composited all {len(comp_paths)} page(s)",
                    "composite_paths": comp_paths,
                    "composite_path": comp_paths[-1] if comp_paths else None,
                }
            pnum = _coerce_page_number(args.get("page_number"))
            comp_rel = _composite_single_page(slug, pnum, project_store=project_store, sse_bus=sse_bus)
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Composited page {pnum}",
                "composite_path": comp_rel,
            }

        if sub == "export_pdf":
            pdf_rel = _export_pdf_all(slug, project_store=project_store, sse_bus=sse_bus)
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": "Exported Print-Ready PDF",
                "pdf_path": pdf_rel,
            }

        if sub == "export_continuity":
            cont_rel = _export_continuity_sheet(slug, project_store=project_store)
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": "Exported continuity progression sheet",
                "continuity_sheet_path": cont_rel,
            }

        if sub == "render_cast_sheet":
            pid = str(args.get("profile_id") or "").strip()
            state_id_arg = str(args.get("state_id") or "").strip() or None
            cast_sheet_kwargs: dict[str, Any] = {
                "engine_id": args.get("engine_id"),
                "model": args.get("model"),
                "seed": args.get("seed"),
                "sheet_layout": args.get("sheet_layout"),
                "pose_preset": args.get("pose_preset"),
                "art_style": args.get("art_style"),
                "sheet_notes": args.get("sheet_notes"),
                "cancel_event": cancel_event,
            }
            if state_id_arg is not None:
                cast_sheet_kwargs["state_id"] = state_id_arg
            sheet_res = render_service.render_cast_sheet(
                slug,
                pid,
                **cast_sheet_kwargs,
            )
            qa_rep = sheet_res.get("qa_report")
            auto_healed = bool(sheet_res.get("auto_healed"))
            heal_action = sheet_res.get("heal_action")
            state_label = f" ({state_id_arg})" if state_id_arg else ""
            summary_parts = [f"Generated cast sheet for {pid}{state_label}"]
            if isinstance(qa_rep, dict):
                verdict = "PASS" if qa_rep.get("passed") else "FAIL"
                score_val = qa_rep.get("score")
                lay = qa_rep.get("effective_layout") or sheet_res.get("sheet_layout") or ""
                summary_parts.append(f"QA {verdict} {score_val}/100 ({lay})")
            if auto_healed:
                summary_parts.append(f"auto-healed: {heal_action or 'repaired'}")
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": " · ".join(summary_parts),
                "profile_id": pid,
                "state_id": state_id_arg,
                "sheet_path": sheet_res.get("sheet_path"),
                "qa_report": qa_rep,
                "auto_healed": auto_healed,
                "heal_action": heal_action,
            }

        if sub == "build_turnaround":
            pid = str(args.get("profile_id") or "").strip()
            turn_res = render_service.render_stitched_turnaround(
                slug,
                pid,
                hero_image_path=args.get("hero_image_path"),
                engine_id=args.get("engine_id"),
                model=args.get("model"),
                art_style=args.get("art_style"),
                sheet_notes=args.get("sheet_notes"),
                pose_preset=args.get("pose_preset"),
                seed=args.get("seed"),
                cancel_event=cancel_event,
            )
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Built 3-view stitched turnaround for {pid}",
                "profile_id": pid,
                "sheet_path": turn_res.get("sheet_path"),
                "views": turn_res.get("views", []),
            }

        if sub == "render_location_sheet":
            lid = str(args.get("location_id") or "").strip()
            loc_res = render_service.render_location_sheet(
                slug,
                lid,
                engine_id=args.get("engine_id"),
                model=args.get("model"),
                seed=args.get("seed"),
                cancel_event=cancel_event,
            )
            return {
                "action_id": act.action_id,
                "tool_name": tool,
                "kind": act.kind,
                "ok": True,
                "summary": f"Generated location plate for {lid}",
                "location_id": lid,
                "image_path": loc_res.get("image_path"),
                "model": loc_res.get("model"),
            }

    raise ValueError(f"Cannot execute action {tool!r}")


def _composite_single_page(
    slug: str,
    page_number: int,
    *,
    project_store: ProjectStore,
    sse_bus: SSEBus,
) -> str:
    ts_ms = int(time.time() * 1000)
    with project_store.get_lock(slug):
        project = project_store.get_project(slug)
        if page_number < 1 or page_number > len(project.pages):
            raise SlotNotFoundError(f"Page {page_number} not found")
        pdir = project_store.project_dir(slug)
        page = project.pages[page_number - 1]
        page_out = pdir / "pages" / f"page_{page_number:03d}.png"
        meta_out: dict[str, Any] = {}
        render_koma_page(
            page,
            str(page_out),
            comic_title=project.title,
            project_root=pdir,
            metadata_out=meta_out,
            dialogue_font=project.dialogue_font,
            sfx_font=project.sfx_font,
            title_font=project.title_font,
            render_mode=project.render_mode,
            reading_direction=project.reading_direction,
            page_chrome=project.page_chrome,
            harmonize_tones=project.tone_harmonization,
            cast_names={cid: m.name for cid, m in project.cast.items()},
        )
        rel_comp = f"pages/{page_out.name}"
        page.composite_path = rel_comp
        adjacent_page = (
            project.pages[page_number - 2]
            if page_number > 1
            else (project.pages[1] if len(project.pages) > 1 else None)
        )
        page.critic_report = audit_composited_page(
            page,
            page_out,
            meta_out,
            adjacent_page=adjacent_page,
            project=project,
            project_dir=pdir,
            use_vlm=False,
        )
        saved = project_store.save_project(project)
    sse_bus.publish(
        slug,
        "page.composited",
        {
            "page_number": page_number,
            "composite_url": f"/api/projects/{slug}/files/{rel_comp}?t={ts_ms}",
            "updated_at": saved.updated_at,
        },
    )
    return rel_comp


def _export_pdf_all(
    slug: str,
    *,
    project_store: ProjectStore,
    sse_bus: SSEBus,
) -> str:
    ts_ms = int(time.time() * 1000)
    events: list[tuple[int, str]] = []
    with project_store.get_lock(slug):
        project = project_store.get_project(slug)
        pdir = project_store.project_dir(slug)
        rendered_paths: list[Path] = []
        for page in project.pages:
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
                cast_names={cid: m.name for cid, m in project.cast.items()},
            )
            rel_comp = f"pages/{page_out.name}"
            page.composite_path = rel_comp
            rendered_paths.append(page_out)
            events.append((page.page_number, f"/api/projects/{slug}/files/{rel_comp}?t={ts_ms}"))
        pdf_out = pdir / "exports" / f"{slug}_tankobon.pdf"
        export_project_pdf(rendered_paths, pdf_out)
        rel_pdf = f"exports/{pdf_out.name}"
        project.pdf_path = rel_pdf
        saved = project_store.save_project(project)
    for pnum, url in events:
        sse_bus.publish(
            slug,
            "page.composited",
            {"page_number": pnum, "composite_url": url, "updated_at": saved.updated_at},
        )
    return rel_pdf


def _export_continuity_sheet(slug: str, *, project_store: ProjectStore) -> str:
    with project_store.get_lock(slug):
        project = project_store.get_project(slug)
        pdir = project_store.project_dir(slug)
        out_path = pdir / "exports" / "continuity_progression_sheet.png"
        build_continuity_progression_sheet(
            project.pages,
            project.title,
            pdir / "panels",
            out_path,
            project_dir=pdir,
        )
        rel_sheet = f"exports/{out_path.name}"
        project.continuity_sheet_path = rel_sheet
        project_store.save_project(project)
    return rel_sheet


def _check_simulated_panel_lease(
    engine: EngineConfig,
    panel_id: str,
    simulated_consumed_panels: set[tuple[str, str]],
    engine_registry: EngineRegistry,
) -> None:
    if not (engine.guard_policy and engine.guard_policy.require_human_approval):
        return
    gate = engine_registry.approval_gate
    app_st = gate.get_approval_state(engine)
    if app_st is not None and app_st.approved and app_st.scope == "panel":
        key = (engine.id, app_st.panel_id or "*")
        if key in simulated_consumed_panels:
            reason = (
                f"{engine.name} single-use panel lease already committed to an earlier action; "
                f"approve window or batch scope before rendering {panel_id}."
            )
            raise ApprovalRequiredError(
                reason,
                engine_id=engine.id,
                scope="panel",
                panel_id=panel_id,
                reason=reason,
                approval=app_st,
            )
        simulated_consumed_panels.add(key)


def _prevalidate_actions_before_apply(
    slug: str,
    actions: list[PlannedAction],
    baseline: ProjectState,
    *,
    override_locked: bool,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    engine_registry: EngineRegistry,
    render_service: RenderService,
) -> None:
    """
    Pre-validate video model rules, Directive 5 masks, and ALL Protected Node approvals
    across every render/inpaint/auto-reroll target before executing or consuming any lease.
    """
    sim_project = baseline.model_copy(deep=True)
    simulated_consumed_panels: set[tuple[str, str]] = set()
    simulated_rendered_slots: set[tuple[int, str]] = set()

    for act in actions:
        tool = act.tool_name
        args = dict(act.tool_args)
        if args.get("model") is not None and _is_video_model(str(args["model"])):
            raise ValueError(
                f"Video model {args['model']!r} is rejected for still panel rendering"
            )

        if tool == "swap_models" and str(args.get("action") or "").strip().lower() in {
            "load_model",
            "unload_model",
            "download_model",
        }:
            sub = str(args.get("action") or "").strip().lower()
            eid = str(args.get("engine_id") or sim_project.default_image_engine_id or "").strip()
            eng = config_manager.get_engine(eid) if eid else None
            if eng is None:
                raise UnknownEngineError(f"Unknown engine: {eid!r}")
            if sub in {"load_model", "download_model"}:
                model_val = validate_model_filename(str(args.get("model") or ""))
                if eng.adapter == "draw_things_grpc" and _is_video_model(model_val):
                    raise ValueError(
                        f"Video model {model_val!r} is rejected for still panel rendering"
                    )
                if eng.guard_policy and eng.guard_policy.require_human_approval:
                    from panelpress.model_manager import _enforce_protected_node_for_model_op

                    _enforce_protected_node_for_model_op(
                        eng,
                        registry=engine_registry,
                        sse_bus=render_service.sse_bus,
                        model_name=model_val,
                        panel_id=f"model_{sub}:{model_val}",
                    )
            continue

        if tool in {
            "update_project_metadata",
            "manage_character_profile",
            "plan_chapter_outline",
            "manage_location_bible",
            "update_continuity_ledger",
            "manage_worldbook",
            "plan_issue_pages",
            "manage_page",
            "write_page_panels",
            "update_panel_slot",
            "update_cover_typography",
            "swap_models",
            "reset_workspace",
        } or (
            tool == "configure_engines_and_inpaint"
            and str(args.get("action") or "").lower()
            in {"configure", "set_default_engines", "recenter_crop"}
        ):
            try:
                _apply_state_mutation_in_place(
                    sim_project,
                    tool,
                    args,
                    config_manager=config_manager,
                    project_dir=project_store.project_dir(slug),
                )
            except Exception:
                pass
            continue

        if tool == "render_and_composite" and str(args.get("action") or "").lower() == "render_slot":
            targets = _resolve_render_slot_targets(
                sim_project,
                args,
                target_page=act.target_page,
                target_slot_id=act.target_slot_id,
                require_match=False,
            )
            for pnum, target_slot in targets:
                eng, adapter = render_service._resolve_engine(
                    args.get("engine_id"), target_slot, sim_project
                )
                chosen_model = args.get("model") or target_slot.model or eng.default_model
                if _is_video_model(chosen_model):
                    raise ValueError(
                        f"Video model {chosen_model!r} is rejected for still panel rendering"
                    )
                render_service._check_protected_node(
                    engine=eng,
                    adapter=adapter,
                    model_name=chosen_model,
                    panel_id=target_slot.panel_id,
                    job_id=None,
                    slug=slug,
                    slot_id=target_slot.slot_id,
                    page_number=pnum,
                )
                _check_simulated_panel_lease(
                    eng, target_slot.panel_id, simulated_consumed_panels, engine_registry
                )
                simulated_rendered_slots.add((pnum, target_slot.slot_id))
            continue

        if (
            tool == "render_and_composite"
            and str(args.get("action") or "").lower() in {"render_cast_sheet", "build_turnaround"}
        ):
            pid = str(args.get("profile_id") or "").strip()
            if not pid or pid not in sim_project.cast:
                raise ValueError(f"Character profile {pid!r} not found")
            panel_id = f"cast_{pid}"
            temp_slot = Slot(slot_id="s1", panel_id=panel_id)
            if args.get("engine_id") is None and args.get("model") is None:
                dedicated = render_service._find_dedicated_charsheet_engine()
                if dedicated is not None:
                    eng, adapter, chosen_model = dedicated
                else:
                    eng, adapter = render_service._resolve_engine(None, temp_slot, sim_project)
                    chosen_model = eng.default_model
            else:
                eng, adapter = render_service._resolve_engine(
                    args.get("engine_id"), temp_slot, sim_project
                )
                chosen_model = args.get("model") or eng.default_model
            if _is_video_model(chosen_model):
                raise ValueError(
                    f"Video model {chosen_model!r} is rejected for still panel rendering"
                )
            render_service._check_protected_node(
                engine=eng,
                adapter=adapter,
                model_name=chosen_model,
                panel_id=panel_id,
                job_id=None,
                slug=slug,
                slot_id="s1",
                page_number=1,
            )
            _check_simulated_panel_lease(
                eng, panel_id, simulated_consumed_panels, engine_registry
            )
            continue

        if (
            tool == "render_and_composite"
            and str(args.get("action") or "").lower() == "render_location_sheet"
        ):
            lid = str(args.get("location_id") or "").strip()
            if not lid or lid not in sim_project.locations:
                raise ValueError(f"Location profile {lid!r} not found")
            panel_id = f"loc_{lid}"
            temp_slot = Slot(slot_id="s1", panel_id=panel_id, panel_type="environment", location_id=lid)
            eng, adapter = render_service._resolve_engine(args.get("engine_id"), temp_slot, sim_project)
            chosen_model = args.get("model") or eng.default_model
            if _is_video_model(chosen_model):
                raise ValueError(
                    f"Video model {chosen_model!r} is rejected for still panel rendering"
                )
            render_service._check_protected_node(
                engine=eng,
                adapter=adapter,
                model_name=chosen_model,
                panel_id=panel_id,
                job_id=None,
                slug=slug,
                slot_id="s1",
                page_number=1,
            )
            _check_simulated_panel_lease(
                eng, panel_id, simulated_consumed_panels, engine_registry
            )
            continue

        if (
            tool == "configure_engines_and_inpaint"
            and str(args.get("action") or "").lower() == "inpaint_slot"
        ):
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "")
            _, target_slot = _resolve_target_slot_safe(sim_project, sid, pnum)
            if target_slot is None:
                continue
            pdir = project_store.project_dir(slug)
            act_ren = next(
                (r for r in target_slot.renders if r.render_id == target_slot.active_render_id),
                target_slot.renders[-1] if target_slot.renders else None,
            )
            if act_ren is not None:
                init_path = resolve_safe_repo_path(act_ren.image_path, pdir)
                if init_path is not None and init_path.is_file():
                    try:
                        with Image.open(init_path) as init_im:
                            init_im.load()
                            w = max(64, (init_im.width // 64) * 64)
                            h = max(64, (init_im.height // 64) * 64)
                    except (UnidentifiedImageError, OSError) as exc:
                        raise MaskValidationError(
                            f"Corrupt or unreadable active render image {act_ren.image_path}: {exc}"
                        ) from exc
                    inpaint_req = InpaintRequest(
                        page_number=pnum,
                        engine_id=args.get("engine_id"),
                        mask_b64=args.get("mask_b64"),
                        mask_path=args.get("mask_path"),
                        region=args.get("region"),
                        prompt=args.get("prompt"),
                        negative_prompt=args.get("negative_prompt"),
                        strength=_coerce_strict_float(
                            args.get("strength"), field_name="strength", default=0.42
                        ),
                        seed=args.get("seed"),
                        model=args.get("model"),
                        steps=args.get("steps"),
                        cfg_scale=args.get("cfg_scale"),
                        sampler=args.get("sampler"),
                        auto_align=bool(args.get("auto_align", False)),
                        override_locked=override_locked,
                    )
                    _, _, pending_mask_im = prepare_inpaint_mask_image(
                        req=inpaint_req,
                        pdir=pdir,
                        init_image_path=init_path,
                        target_width=w,
                        target_height=h,
                    )
                    if pending_mask_im is not None:
                        pending_mask_im.close()
            if act_ren is not None or (pnum, target_slot.slot_id) in simulated_rendered_slots:
                eng, adapter = render_service._resolve_engine(
                    args.get("engine_id"), target_slot, sim_project
                )
                chosen_model = args.get("model") or target_slot.model or eng.default_model
                if _is_video_model(chosen_model):
                    raise ValueError(
                        f"Video model {chosen_model!r} is rejected for still panel rendering"
                    )
                render_service._check_protected_node(
                    engine=eng,
                    adapter=adapter,
                    model_name=chosen_model,
                    panel_id=target_slot.panel_id,
                    job_id=None,
                    slug=slug,
                    slot_id=target_slot.slot_id,
                    page_number=pnum,
                )
                _check_simulated_panel_lease(
                    eng, target_slot.panel_id, simulated_consumed_panels, engine_registry
                )
            continue

        if tool == "audit_panel_qa":
            mr_val = _coerce_strict_int(
                args.get("max_rerolls"), field_name="max_rerolls", default=2
            )
            _coerce_strict_int(
                args.get("seed_bump"),
                field_name="seed_bump",
                default=17,
                min_value=1,
                max_value=100000,
            )
            max_rerolls = max(0, min(3, mr_val))
            if max_rerolls <= 0:
                continue
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "")
            _, target_slot = _resolve_target_slot_safe(sim_project, sid, pnum)
            if target_slot is None:
                continue
            if not (target_slot.renders or (pnum, target_slot.slot_id) in simulated_rendered_slots):
                continue
            raw_eid = args.get("engine_id")
            img_eid: str | None = None
            if raw_eid:
                req_eng = config_manager.get_engine(str(raw_eid))
                if req_eng is None:
                    raise UnknownEngineError(f"Unknown engine: {raw_eid!r}")
                if not req_eng.enabled:
                    raise EngineUnavailableError(f"Engine {raw_eid!r} is disabled")
                if req_eng.role in {"image", "both"}:
                    img_eid = req_eng.id
            eng, adapter = render_service._resolve_engine(img_eid, target_slot, sim_project)
            chosen_model = target_slot.model or eng.default_model
            if _is_video_model(chosen_model):
                raise ValueError(
                    f"Video model {chosen_model!r} is rejected for still panel rendering"
                )
            render_service._check_protected_node(
                engine=eng,
                adapter=adapter,
                model_name=chosen_model,
                panel_id=target_slot.panel_id,
                job_id=None,
                slug=slug,
                slot_id=target_slot.slot_id,
                page_number=pnum,
            )
            _check_simulated_panel_lease(
                eng, target_slot.panel_id, simulated_consumed_panels, engine_registry
            )


def _rollback_scoped_changes(
    project_store: ProjectStore,
    slug: str,
    pre_apply_backup: ProjectState,
    actions: list[PlannedAction],
    *,
    added_snapshots: list[tuple[int, str]] | None = None,
    succeeded_count: int | None = None,
) -> None:
    """
    Roll back ONLY the pages/slots/metadata touched by `actions` from `pre_apply_backup`
    onto the latest persisted project state so concurrent human locks/edits on unrelated
    slots, pages, cast, or plans are preserved.
    """
    if succeeded_count is None:
        completed_actions = actions
        attempted_actions = actions
    else:
        clamped = max(0, min(succeeded_count, len(actions)))
        completed_actions = actions[:clamped]
        attempted_actions = actions[: min(len(actions), clamped + 1)]

    with project_store.get_lock(slug):
        latest = project_store.get_project(slug)
        restored = latest.model_copy(deep=True)

        for pnum, snap_id in added_snapshots or ():
            if 1 <= pnum <= len(restored.pages):
                restored.pages[pnum - 1].snapshots = [
                    s for s in restored.pages[pnum - 1].snapshots if s.snapshot_id != snap_id
                ]

        has_structural_pages = any(
            act.tool_name in {"plan_issue_pages", "reset_workspace"}
            or (
                act.tool_name == "manage_page"
                and str(act.tool_args.get("action") or "").strip().lower()
                in {"add", "clone", "delete", "reorder"}
            )
            for act in completed_actions
        )

        if has_structural_pages:
            touched_panel_ids: set[str] = set()
            touched_origin_slots: set[tuple[int, str]] = set()
            sim_proj = pre_apply_backup.model_copy(deep=True)
            page_origins: list[int | None] = list(range(len(pre_apply_backup.pages)))
            for act_idx, act in enumerate(attempted_actions):
                try:
                    for pnum, s in _target_slots_for_action(
                        act.tool_name,
                        act.tool_args,
                        sim_proj,
                        target_page=act.target_page,
                        target_slot_id=act.target_slot_id,
                    ):
                        if 1 <= pnum <= len(page_origins):
                            orig_idx = page_origins[pnum - 1]
                            if orig_idx is not None:
                                touched_origin_slots.add((orig_idx, s.slot_id))
                        if s.panel_id:
                            touched_panel_ids.add(s.panel_id)
                except Exception:
                    pass
                if act_idx >= len(completed_actions):
                    continue
                act_args = dict(act.tool_args)
                if act.tool_name in {
                    "update_project_metadata",
                    "manage_character_profile",
                    "plan_chapter_outline",
                    "manage_location_bible",
                    "update_continuity_ledger",
                    "manage_worldbook",
                    "plan_issue_pages",
                    "manage_page",
                    "write_page_panels",
                    "update_panel_slot",
                    "update_cover_typography",
                    "swap_models",
                    "reset_workspace",
                } or (
                    act.tool_name == "configure_engines_and_inpaint"
                    and str(act_args.get("action") or "").lower()
                    in {"configure", "set_default_engines", "recenter_crop"}
                ):
                    try:
                        prev_len = len(page_origins)
                        _apply_state_mutation_in_place(sim_proj, act.tool_name, act_args)
                        if act.tool_name == "plan_issue_pages":
                            if bool(act_args.get("replace_existing", True)):
                                page_origins = [None] * len(sim_proj.pages)
                            else:
                                page_origins.extend(
                                    [None] * max(0, len(sim_proj.pages) - prev_len)
                                )
                        elif act.tool_name == "reset_workspace":
                            page_origins = [None] * len(sim_proj.pages)
                        elif act.tool_name == "manage_page":
                            sub = str(act_args.get("action") or "").strip().lower()
                            if sub == "add":
                                insert_at = act_args.get("insert_at")
                                idx = (
                                    prev_len
                                    if insert_at is None
                                    else max(
                                        0,
                                        min(
                                            _coerce_strict_int(
                                                insert_at, field_name="insert_at"
                                            )
                                            - 1,
                                            prev_len,
                                        ),
                                    )
                                )
                                page_origins.insert(idx, None)
                            elif sub == "clone":
                                raw_src = act_args.get("clone_from_page")
                                if raw_src is None:
                                    raw_src = act_args.get("page_number")
                                src_num = _coerce_strict_int(
                                    raw_src, field_name="clone_from_page"
                                )
                                insert_at = act_args.get("insert_at")
                                idx = (
                                    src_num
                                    if insert_at is None
                                    else max(
                                        0,
                                        min(
                                            _coerce_strict_int(
                                                insert_at, field_name="insert_at"
                                            )
                                            - 1,
                                            prev_len,
                                        ),
                                    )
                                )
                                page_origins.insert(idx, None)
                            elif sub == "delete":
                                pnum_int = _coerce_page_number(act_args.get("page_number"))
                                if 1 <= pnum_int <= len(page_origins):
                                    page_origins.pop(pnum_int - 1)
                            elif sub == "reorder":
                                new_order = act_args.get("new_order")
                                if new_order is not None:
                                    order_ints = [
                                        _coerce_strict_int(x, field_name="new_order")
                                        for x in new_order
                                    ]
                                    page_origins = [
                                        page_origins[pos - 1] for pos in order_ints
                                    ]
                                else:
                                    src = _coerce_page_number(act_args["page_number"])
                                    raw_dst = (
                                        act_args.get("insert_at")
                                        if act_args.get("insert_at") is not None
                                        else act_args["move_to"]
                                    )
                                    dst = _coerce_strict_int(raw_dst, field_name="insert_at")
                                    target_idx = max(0, min(dst - 1, prev_len - 1))
                                    moved_orig = page_origins.pop(src - 1)
                                    page_origins.insert(target_idx, moved_orig)
                    except Exception:
                        pass
            restored.pages = copy.deepcopy(pre_apply_backup.pages)
            if len(latest.pages) == len(page_origins):
                for sim_idx, orig_idx in enumerate(page_origins):
                    if orig_idx is None or not (0 <= orig_idx < len(restored.pages)):
                        continue
                    l_page = latest.pages[sim_idx]
                    r_page = restored.pages[orig_idx]
                    for sid, r_slot in list(r_page.slots.items()):
                        l_slot = l_page.slots.get(sid)
                        if l_slot is None and r_slot.panel_id:
                            l_slot = next(
                                (
                                    ls
                                    for ls in l_page.slots.values()
                                    if ls.panel_id == r_slot.panel_id
                                ),
                                None,
                            )
                        if l_slot is None:
                            continue
                        if (orig_idx, sid) not in touched_origin_slots:
                            orig_panel_id = r_slot.panel_id
                            copied_slot = copy.deepcopy(l_slot)
                            if orig_panel_id:
                                copied_slot.panel_id = orig_panel_id
                            r_page.slots[sid] = copied_slot
                        else:
                            r_slot.locked = l_slot.locked
                            r_slot.approval_state = l_slot.approval_state
            else:
                active_orig_indices = {oi for oi in page_origins if oi is not None}
                latest_by_pid = {
                    s.panel_id: s
                    for p in latest.pages
                    for s in p.slots.values()
                    if s.panel_id
                }
                for orig_idx, r_page in enumerate(restored.pages):
                    if orig_idx not in active_orig_indices:
                        continue
                    for sid, r_slot in list(r_page.slots.items()):
                        l_slot = latest_by_pid.get(r_slot.panel_id)
                        if l_slot is None:
                            continue
                        if (orig_idx, sid) not in touched_origin_slots and (
                            not r_slot.panel_id or r_slot.panel_id not in touched_panel_ids
                        ):
                            orig_panel_id = r_slot.panel_id
                            copied_slot = copy.deepcopy(l_slot)
                            if orig_panel_id:
                                copied_slot.panel_id = orig_panel_id
                            r_page.slots[sid] = copied_slot
                        else:
                            r_slot.locked = l_slot.locked
                            r_slot.approval_state = l_slot.approval_state
            if any(act.tool_name == "reset_workspace" for act in completed_actions):
                restored.title = pre_apply_backup.title
                restored.subtitle = pre_apply_backup.subtitle
                restored.issue_badge = pre_apply_backup.issue_badge
                restored.synopsis = pre_apply_backup.synopsis
                restored.pdf_path = pre_apply_backup.pdf_path
                restored.continuity_sheet_path = pre_apply_backup.continuity_sheet_path

        def _restore_slot(pnum: int, sid: str) -> None:
            if not (1 <= pnum <= len(pre_apply_backup.pages) and 1 <= pnum <= len(restored.pages)):
                return
            b_slot = pre_apply_backup.pages[pnum - 1].slots.get(sid)
            if b_slot is None:
                return
            r_slot = restored.pages[pnum - 1].slots.get(sid)
            reverted = copy.deepcopy(b_slot)
            if r_slot is not None:
                reverted.locked = r_slot.locked
                reverted.approval_state = r_slot.approval_state
            restored.pages[pnum - 1].slots[sid] = reverted

        def _restore_page_layout(pnum: int) -> None:
            if not (1 <= pnum <= len(pre_apply_backup.pages) and 1 <= pnum <= len(restored.pages)):
                return
            cur_snaps = restored.pages[pnum - 1].snapshots
            cur_locks = {
                sid: (sl.locked, sl.approval_state)
                for sid, sl in restored.pages[pnum - 1].slots.items()
            }
            restored.pages[pnum - 1] = copy.deepcopy(pre_apply_backup.pages[pnum - 1])
            restored.pages[pnum - 1].snapshots = cur_snaps
            for sid, (lk, ast) in cur_locks.items():
                if sid in restored.pages[pnum - 1].slots:
                    restored.pages[pnum - 1].slots[sid].locked = lk
                    restored.pages[pnum - 1].slots[sid].approval_state = ast

        for act in attempted_actions:
            tool = act.tool_name
            args = dict(act.tool_args)

            if tool == "update_project_metadata":
                restored.title = pre_apply_backup.title
                restored.subtitle = pre_apply_backup.subtitle
                restored.issue_badge = pre_apply_backup.issue_badge
                restored.synopsis = pre_apply_backup.synopsis
                restored.autonomy_level = pre_apply_backup.autonomy_level
                restored.render_mode = pre_apply_backup.render_mode
                restored.reading_direction = pre_apply_backup.reading_direction
                restored.narrator_voice_description = pre_apply_backup.narrator_voice_description
                restored.dialogue_font = pre_apply_backup.dialogue_font
                restored.sfx_font = pre_apply_backup.sfx_font
                restored.title_font = pre_apply_backup.title_font
                restored.style_preset = pre_apply_backup.style_preset
                restored.page_chrome = copy.deepcopy(pre_apply_backup.page_chrome)
                restored.tone_harmonization = pre_apply_backup.tone_harmonization
                if not has_structural_pages and args.get("sync_covers", True):
                    for idx in range(min(len(pre_apply_backup.pages), len(restored.pages))):
                        if KOMA_TEMPLATES.get(pre_apply_backup.pages[idx].template_id, {}).get("is_cover"):
                            restored.pages[idx].cover_meta = copy.deepcopy(
                                pre_apply_backup.pages[idx].cover_meta
                            )
                continue

            if tool == "manage_character_profile":
                sub = str(args.get("action") or "upsert").strip().lower()
                if sub in {"upsert", "delete", "upsert_state", "delete_state"}:
                    restored.cast = copy.deepcopy(pre_apply_backup.cast)
                elif sub == "apply" and not has_structural_pages:
                    for pnum, s in _target_slots_for_action(
                        tool,
                        args,
                        pre_apply_backup,
                        target_page=act.target_page,
                        target_slot_id=act.target_slot_id,
                    ):
                        _restore_slot(pnum, s.slot_id)
                continue

            if tool == "plan_chapter_outline":
                restored.chapter_outline = copy.deepcopy(pre_apply_backup.chapter_outline)
                continue

            if tool == "plan_story_spine":
                restored.story_spine = copy.deepcopy(pre_apply_backup.story_spine)
                restored.page_beats = copy.deepcopy(pre_apply_backup.page_beats)
                continue

            if tool == "run_writers_room_polish":
                restored.story_spine = copy.deepcopy(pre_apply_backup.story_spine)
                restored.page_beats = copy.deepcopy(pre_apply_backup.page_beats)
                restored.latest_story_audit = copy.deepcopy(pre_apply_backup.latest_story_audit)
                if not has_structural_pages:
                    backup_by_num = {p.page_number: p for p in pre_apply_backup.pages}
                    for pg in restored.pages:
                        bpg = backup_by_num.get(pg.page_number)
                        if bpg is None:
                            continue
                        pg.dynamic_gutter_crossing = bool(bpg.dynamic_gutter_crossing)
                        for sid, sl in pg.slots.items():
                            bsl = bpg.slots.get(sid)
                            if bsl is None:
                                continue
                            sl.balloons = copy.deepcopy(bsl.balloons)
                            sl.captions = copy.deepcopy(bsl.captions)
                            sl.breakout_edges = list(bsl.breakout_edges)
                            sl.breakout_strength = float(bsl.breakout_strength)
                continue

            if tool == "manage_location_bible":
                sub = str(args.get("action") or "upsert").strip().lower()
                if sub in {"upsert", "delete"}:
                    restored.locations = copy.deepcopy(pre_apply_backup.locations)
                elif sub == "bind" and not has_structural_pages:
                    for pnum, s in _target_slots_for_action(
                        tool,
                        args,
                        pre_apply_backup,
                        target_page=act.target_page,
                        target_slot_id=act.target_slot_id,
                    ):
                        _restore_slot(pnum, s.slot_id)
                continue

            if tool == "update_continuity_ledger":
                restored.continuity = copy.deepcopy(pre_apply_backup.continuity)
                continue

            if tool == "manage_worldbook":
                restored.worldbook = copy.deepcopy(pre_apply_backup.worldbook)
                continue

            if tool == "manage_page":
                if has_structural_pages:
                    continue
                sub = str(args.get("action") or "").strip().lower()
                if sub not in {"switch_template", "update"}:
                    continue
                pnum = _coerce_page_number(args.get("page_number"))
                tpl_raw = args.get("template_id") or args.get("koma_template")
                if sub == "switch_template" or (sub == "update" and tpl_raw):
                    _restore_page_layout(pnum)
                elif 1 <= pnum <= len(pre_apply_backup.pages) and 1 <= pnum <= len(restored.pages):
                    restored.pages[pnum - 1].scene_header = pre_apply_backup.pages[pnum - 1].scene_header
                    restored.pages[pnum - 1].cover_meta = copy.deepcopy(
                        pre_apply_backup.pages[pnum - 1].cover_meta
                    )
                continue

            if tool == "write_page_panels":
                if has_structural_pages:
                    continue
                pnum = _coerce_page_number(args.get("page_number"))
                if 1 <= pnum <= len(pre_apply_backup.pages) and 1 <= pnum <= len(restored.pages):
                    if pre_apply_backup.pages[pnum - 1].template_id != restored.pages[pnum - 1].template_id:
                        _restore_page_layout(pnum)
                    else:
                        restored.pages[pnum - 1].scene_header = pre_apply_backup.pages[pnum - 1].scene_header
                        restored.pages[pnum - 1].cover_meta = copy.deepcopy(
                            pre_apply_backup.pages[pnum - 1].cover_meta
                        )
                        for spnum, s in _target_slots_for_action(
                            tool,
                            args,
                            pre_apply_backup,
                            target_page=act.target_page,
                            target_slot_id=act.target_slot_id,
                        ):
                            _restore_slot(spnum, s.slot_id)
                continue

            if tool == "update_panel_slot":
                if has_structural_pages:
                    continue
                for pnum, s in _target_slots_for_action(
                    tool,
                    args,
                    pre_apply_backup,
                    target_page=act.target_page,
                    target_slot_id=act.target_slot_id,
                ):
                    _restore_slot(pnum, s.slot_id)
                    if args.get("recomposite") and 1 <= pnum <= len(restored.pages):
                        restored.pages[pnum - 1].composite_path = pre_apply_backup.pages[
                            pnum - 1
                        ].composite_path
                continue

            if tool == "update_cover_typography":
                if has_structural_pages:
                    continue
                for idx in range(min(len(pre_apply_backup.pages), len(restored.pages))):
                    if KOMA_TEMPLATES.get(pre_apply_backup.pages[idx].template_id, {}).get("is_cover"):
                        restored.pages[idx].cover_meta = copy.deepcopy(
                            pre_apply_backup.pages[idx].cover_meta
                        )
                        if args.get("recomposite"):
                            restored.pages[idx].composite_path = pre_apply_backup.pages[
                                idx
                            ].composite_path
                continue

            if tool == "swap_models":
                sub = str(args.get("action") or "").strip().lower()
                if sub == "swap_llm":
                    restored.default_writer_engine_id = pre_apply_backup.default_writer_engine_id
                elif sub in {"set_render_model", "clear_render_model"}:
                    scope = str(args.get("scope") or "").strip().lower()
                    if scope == "project" or (
                        not args.get("slot_id") and "page_number" not in args
                    ):
                        restored.default_image_engine_id = pre_apply_backup.default_image_engine_id
                    if not has_structural_pages:
                        for pnum, s in _target_slots_for_action(
                            tool,
                            args,
                            pre_apply_backup,
                            target_page=act.target_page,
                            target_slot_id=act.target_slot_id,
                        ):
                            _restore_slot(pnum, s.slot_id)
                continue

            if tool == "configure_engines_and_inpaint":
                sub = str(args.get("action") or "").strip().lower()
                if sub in {"configure", "set_default_engines"}:
                    sid = str(args.get("slot_id") or "").strip() or None
                    scope = str(args.get("scope") or ("slot" if sid else "project")).strip().lower()
                    if scope == "slot" and sid:
                        if not has_structural_pages:
                            for pnum, s in _target_slots_for_action(
                                tool,
                                args,
                                pre_apply_backup,
                                target_page=act.target_page,
                                target_slot_id=act.target_slot_id,
                            ):
                                _restore_slot(pnum, s.slot_id)
                    else:
                        restored.default_image_engine_id = pre_apply_backup.default_image_engine_id
                        restored.default_writer_engine_id = pre_apply_backup.default_writer_engine_id
                elif sub in {"recenter_crop", "inpaint_slot"} and not has_structural_pages:
                    for pnum, s in _target_slots_for_action(
                        tool,
                        args,
                        pre_apply_backup,
                        target_page=act.target_page,
                        target_slot_id=act.target_slot_id,
                    ):
                        _restore_slot(pnum, s.slot_id)
                continue

            if tool == "render_and_composite":
                sub = str(args.get("action") or "").lower()
                if sub == "render_slot":
                    if not has_structural_pages:
                        for pnum, s in _resolve_render_slot_targets(
                            pre_apply_backup,
                            args,
                            target_page=act.target_page,
                            target_slot_id=act.target_slot_id,
                            require_match=False,
                        ):
                            _restore_slot(pnum, s.slot_id)
                elif sub == "composite_page":
                    if not has_structural_pages:
                        if bool(args.get("all_pages")):
                            for idx in range(min(len(pre_apply_backup.pages), len(restored.pages))):
                                restored.pages[idx].composite_path = pre_apply_backup.pages[
                                    idx
                                ].composite_path
                        else:
                            pnum = _coerce_page_number(args.get("page_number"))
                            if 1 <= pnum <= len(pre_apply_backup.pages) and 1 <= pnum <= len(restored.pages):
                                restored.pages[pnum - 1].composite_path = pre_apply_backup.pages[
                                    pnum - 1
                                ].composite_path
                elif sub == "export_pdf":
                    restored.pdf_path = pre_apply_backup.pdf_path
                    if not has_structural_pages:
                        for idx in range(min(len(pre_apply_backup.pages), len(restored.pages))):
                            restored.pages[idx].composite_path = pre_apply_backup.pages[
                                idx
                            ].composite_path
                elif sub == "export_continuity":
                    restored.continuity_sheet_path = pre_apply_backup.continuity_sheet_path
                elif sub in {"render_cast_sheet", "build_turnaround"}:
                    restored.cast = copy.deepcopy(pre_apply_backup.cast)
                elif sub == "render_location_sheet":
                    restored.locations = copy.deepcopy(pre_apply_backup.locations)
                continue

            if tool == "audit_panel_qa":
                if has_structural_pages:
                    continue
                for pnum, s in _target_slots_for_action(
                    tool,
                    args,
                    pre_apply_backup,
                    target_page=act.target_page,
                    target_slot_id=act.target_slot_id,
                ):
                    _restore_slot(pnum, s.slot_id)
                continue

        project_store.save_project(restored)


def _maybe_auto_composite_rendered_pages(
    slug: str,
    actions: list[PlannedAction],
    *,
    project_store: ProjectStore,
    sse_bus: SSEBus,
) -> None:
    """Auto-composite pages whose slots just finished rendering in this plan."""
    rendered_pages: set[int] = set()
    explicit_comp_pages: set[int] = set()
    render_all_pages = False
    export_all_pages = False

    for act in actions:
        if act.tool_name != "render_and_composite":
            continue
        args = act.tool_args or {}
        sub = str(args.get("action") or "").strip().lower()
        if sub == "render_slot":
            if bool(args.get("all_pages")):
                render_all_pages = True
            else:
                raw_pnum = args.get("page_number") if args.get("page_number") is not None else act.target_page
                if raw_pnum is not None:
                    rendered_pages.add(_coerce_page_number(raw_pnum))
        elif sub == "composite_page":
            if bool(args.get("all_pages")):
                export_all_pages = True
            else:
                raw_pnum = args.get("page_number") if args.get("page_number") is not None else act.target_page
                if raw_pnum is not None:
                    explicit_comp_pages.add(_coerce_page_number(raw_pnum))
        elif sub == "export_pdf":
            export_all_pages = True

    if export_all_pages or (not rendered_pages and not render_all_pages):
        return

    with project_store.get_lock(slug):
        proj = project_store.get_project(slug)
        pdir = project_store.project_dir(slug)
        if render_all_pages:
            rendered_pages.update(p.page_number for p in proj.pages)
        candidate_pages: list[int] = []
        for pnum in sorted(rendered_pages - explicit_comp_pages):
            if pnum < 1 or pnum > len(proj.pages):
                continue
            page = proj.pages[pnum - 1]
            if not page.slots:
                continue
            all_rendered_on_disk = True
            for slot in page.slots.values():
                if not slot.active_render_id:
                    all_rendered_on_disk = False
                    break
                active_ren = next(
                    (r for r in slot.renders if r.render_id == slot.active_render_id),
                    None,
                )
                if active_ren is None or not active_ren.image_path:
                    all_rendered_on_disk = False
                    break
                if not (pdir / active_ren.image_path).is_file():
                    all_rendered_on_disk = False
                    break
            if all_rendered_on_disk:
                candidate_pages.append(pnum)

    for pnum in candidate_pages:
        _composite_single_page(slug, pnum, project_store=project_store, sse_bus=sse_bus)


_ACTIVE_PLAN_CANCELS_LOCK = threading.Lock()
_ACTIVE_PLAN_CANCELS: dict[tuple[str, str], threading.Event] = {}
_ACTIVE_TURN_CANCELS_LOCK = threading.Lock()
_ACTIVE_TURN_CANCELS: dict[str, dict[str, threading.Event]] = {}


def cancel_active_plan(slug: str, plan_id: str) -> bool:
    """Signal cancellation for an in-flight approved ActionPlan."""
    clean_slug = validate_slug(slug)
    with _ACTIVE_PLAN_CANCELS_LOCK:
        ev = _ACTIVE_PLAN_CANCELS.get((clean_slug, plan_id))
    if ev is None:
        return False
    ev.set()
    return True


def cancel_active_turn(slug: str, turn_id: str | None = None) -> int:
    """Signal cancellation for active Showrunner turn(s) and in-flight plans on a project."""
    clean_slug = validate_slug(slug)
    target_tid = turn_id.strip() if isinstance(turn_id, str) and turn_id.strip() else None
    signalled = 0
    with _ACTIVE_TURN_CANCELS_LOCK:
        slug_turns = _ACTIVE_TURN_CANCELS.get(clean_slug) or {}
        if target_tid is not None:
            ev = slug_turns.get(target_tid)
            if ev is not None:
                ev.set()
                signalled += 1
        else:
            for ev in slug_turns.values():
                ev.set()
                signalled += 1
    with _ACTIVE_PLAN_CANCELS_LOCK:
        for (plan_slug, _pid), plan_ev in _ACTIVE_PLAN_CANCELS.items():
            if plan_slug == clean_slug:
                plan_ev.set()
                signalled += 1
    return signalled


def has_active_turn_or_plan(slug: str) -> bool:
    """Return True if an active Showrunner turn or executing ActionPlan is running on `slug`."""
    clean_slug = validate_slug(slug)
    with _ACTIVE_TURN_CANCELS_LOCK:
        if bool(_ACTIVE_TURN_CANCELS.get(clean_slug)):
            return True
    with _ACTIVE_PLAN_CANCELS_LOCK:
        for plan_slug, _pid in _ACTIVE_PLAN_CANCELS:
            if plan_slug == clean_slug:
                return True
    return False


def _render_qa_dedup_key(act: PlannedAction) -> tuple[Any, ...] | None:
    if act.tool_name == "render_and_composite":
        sub = str((act.tool_args or {}).get("action") or "").strip().lower()
        if sub == "render_slot":
            if bool((act.tool_args or {}).get("all_pages")):
                return ("render_slot_all_pages",)
            return ("render_slot", act.target_page, act.target_slot_id)
        if sub in {"render_cast_sheet", "build_turnaround"}:
            return (
                sub,
                str((act.tool_args or {}).get("profile_id") or "").strip(),
                (str((act.tool_args or {}).get("state_id") or "").strip() or None)
                if sub == "render_cast_sheet"
                else None,
            )
        if sub == "render_location_sheet":
            return (
                sub,
                str((act.tool_args or {}).get("location_id") or "").strip(),
            )
        if sub == "composite_page":
            if bool((act.tool_args or {}).get("all_pages")):
                return ("composite_page_all_pages",)
            return ("composite_page", act.target_page)
        return None
    if act.tool_name == "audit_panel_qa" and act.kind == "vlm_auto_reroll":
        return ("audit_panel_qa", act.target_page, act.target_slot_id)
    return None


def _candidate_render_qa_key(
    canon_name: str,
    args: dict[str, Any],
    working_project: ProjectState,
) -> tuple[Any, ...] | None:
    try:
        if canon_name == "audit_panel_qa":
            pnum = _coerce_page_number(args.get("page_number"))
            sid = str(args.get("slot_id") or "").strip()
            if not sid:
                return None
            _, w_slot = _resolve_target_slot_safe(working_project, sid, pnum)
            if w_slot is None:
                return None
            return ("audit_panel_qa", pnum, w_slot.slot_id)
        if canon_name == "render_and_composite":
            sub = str(args.get("action") or "").strip().lower()
            if sub == "render_slot":
                if bool(args.get("all_pages")):
                    return ("render_slot_all_pages",)
                pnum = _coerce_page_number(args.get("page_number"))
                sid = str(args.get("slot_id") or "").strip()
                if not sid:
                    return None
                _, w_slot = _resolve_target_slot_safe(working_project, sid, pnum)
                if w_slot is None:
                    return None
                return ("render_slot", pnum, w_slot.slot_id)
            if sub in {"render_cast_sheet", "build_turnaround"}:
                pid = str(args.get("profile_id") or "").strip()
                st_id = (
                    (str(args.get("state_id") or "").strip() or None)
                    if sub == "render_cast_sheet"
                    else None
                )
                return (sub, pid, st_id) if pid else None
            if sub == "render_location_sheet":
                lid = str(args.get("location_id") or "").strip()
                return (sub, lid) if lid else None
            if sub == "composite_page":
                if bool(args.get("all_pages")):
                    return ("composite_page_all_pages",)
                pnum = _coerce_page_number(args.get("page_number"))
                return ("composite_page", pnum)
    except Exception:
        return None
    return None


def _coalesce_staged_actions(actions: list[PlannedAction]) -> list[PlannedAction]:
    """Drop superseded pre-edit renders/QA checks and deduplicate repeated slot renders/QA."""
    if len(actions) <= 1:
        return list(actions)

    drop_pre_edit: set[int] = set()
    for idx, act in enumerate(actions):
        key = _render_qa_dedup_key(act)
        if key is None or key[0] not in {"render_slot", "audit_panel_qa"}:
            continue
        t_page, t_slot = key[1], key[2]
        for later in actions[idx + 1 :]:
            if later.tool_name == "update_panel_slot":
                if later.target_page == t_page and (
                    t_slot is None or later.target_slot_id == t_slot
                ):
                    drop_pre_edit.add(idx)
                    break
            elif later.tool_name == "write_page_panels" and later.target_page == t_page:
                drop_pre_edit.add(idx)
                break

    last_index_by_key: dict[tuple[Any, ...], int] = {}
    for idx, act in enumerate(actions):
        if idx in drop_pre_edit:
            continue
        key = _render_qa_dedup_key(act)
        if key is not None:
            last_index_by_key[key] = idx

    kept: list[PlannedAction] = []
    for idx, act in enumerate(actions):
        if idx in drop_pre_edit:
            continue
        key = _render_qa_dedup_key(act)
        if key is not None and last_index_by_key.get(key) != idx:
            continue
        kept.append(act)
    return kept


def _resolve_cast_sheet_engine_for_plan(
    args: dict[str, Any],
    project: ProjectState,
    config_manager: ConfigManager | None,
    render_service: RenderService | None,
    fallback_engine_id: str | None = None,
) -> tuple[str, EngineConfig | None, bool]:
    req_eid = args.get("engine_id")
    if req_eid:
        return _engine_requires_human_approval(str(req_eid), None, project, config_manager)
    if args.get("model") is None and render_service is not None:
        dedicated = render_service._find_dedicated_charsheet_engine()
        if dedicated is not None:
            eng = dedicated[0]
            req_prot = bool(eng.guard_policy and eng.guard_policy.require_human_approval)
            return eng.id, eng, req_prot
    return _engine_requires_human_approval(fallback_engine_id, None, project, config_manager)


_USER_WANTS_RENDER_RE = re.compile(
    r"\b(?:re-?render|render|re-?draw|draw|re-?roll|redo|re-?generate|generate|illustrate|paint)\b",
    re.IGNORECASE,
)
_USER_FORBIDS_RENDER_RE = re.compile(
    r"\b(?:don'?t|do\s+not|dont|skip|hold\s+off\s+on|no|without)\s+"
    r"(?:re-?render(?:ing)?|render(?:ing)?|re-?draw(?:ing)?|draw(?:ing)?|re-?generat(?:e|ing))\b",
    re.IGNORECASE,
)

_VISUAL_SLOT_EDIT_KEYS: frozenset[str] = frozenset(
    {
        "chunks",
        "positive_chunks",
        "chunk1_identity",
        "chunk2_wardrobe",
        "chunk3_accessories",
        "chunk3_action",
        "chunk4_environment",
        "character_profile_ids",
        "character_profile_id",
        "character_states",
        "panel_type",
        "shot_scale",
        "reference_images",
        "append_reference_images",
        "negative_prompt",
        "append_negative",
    }
)


def _has_nonempty_visual_slot_edit(args: dict[str, Any]) -> bool:
    """Return True only when update_panel_slot args contain a real non-empty visual mutation."""
    for key in _VISUAL_SLOT_EDIT_KEYS:
        if key not in args:
            continue
        val = args[key]
        if val is None:
            continue
        if isinstance(val, str):
            if val.strip():
                return True
        elif isinstance(val, (list, tuple, set)):
            if any(str(item or "").strip() for item in val):
                return True
        else:
            return True
    return False


def _infer_requested_engine_from_user_text(
    user_text: str,
    config_manager: ConfigManager,
) -> str | None:
    low = (user_text or "").strip().lower()
    if not low:
        return None
    norm_text = re.sub(r"[^a-z0-9]+", " ", low).strip()
    try:
        engines = list(config_manager.load().engines)
    except Exception:
        return None
    best: tuple[int, int, str] | None = None
    for eng in engines:
        if not eng.enabled or eng.role not in {"image", "both"}:
            continue
        eid_norm = re.sub(r"[^a-z0-9]+", " ", (eng.id or "").lower()).strip()
        ename_norm = re.sub(r"[^a-z0-9]+", " ", (eng.name or "").lower()).strip()
        matched_len = 0
        for tok in (eid_norm, ename_norm):
            if tok and re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", norm_text):
                matched_len = max(matched_len, len(tok))
        if matched_len > 0:
            non_bp = 0 if eng.adapter == "blueprint" else 1
            cand = (non_bp, matched_len, eng.id)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
    return best[2] if best is not None else None


def _ensure_renders_before_composite(
    actions: list[PlannedAction],
    *,
    user_text: str,
    working_project: ProjectState,
    config_manager: ConfigManager,
) -> list[PlannedAction]:
    """
    If the user asked to render/redraw AND Showrunner staged `composite_page`:
      1. On a page where all scripted slots are unrendered (and no partial `render_slot` was staged),
         prepend `render_slot(page_number=N, slot_id='all')`.
      2. On a page with existing renders where `update_panel_slot` mutated visual prompt fields
         (e.g. targeted nitpicker redraw of `s3`) and/or left sibling scripted slot(s) unrendered,
         prepend targeted `render_slot(page_number=N, slot_id=sid)` for ONLY those edited/unrendered
         slot(s) — never re-rendering untouched already-rendered panels or dialogue-only edits!
    """
    if not actions or not _USER_WANTS_RENDER_RE.search(user_text or "") or _USER_FORBIDS_RENDER_RE.search(user_text or ""):
        return actions

    pages_with_full_render: set[int] = set()
    rendered_page_slots: set[tuple[int, str]] = set()
    visual_edited_by_page: dict[int, list[str]] = {}

    for act in actions:
        args = act.tool_args or {}
        if act.tool_name == "render_and_composite" and str(args.get("action") or "").strip().lower() == "render_slot":
            if args.get("all_pages"):
                return actions
            pnum = act.target_page or args.get("page_number")
            sid = str(args.get("slot_id") or act.target_slot_id or "all").strip().lower()
            if pnum is not None:
                try:
                    pi = int(pnum)
                    if sid == "all":
                        pages_with_full_render.add(pi)
                    else:
                        rendered_page_slots.add((pi, sid))
                except (TypeError, ValueError):
                    pass
        elif act.tool_name == "update_panel_slot":
            if _has_nonempty_visual_slot_edit(args):
                pnum = act.target_page or args.get("page_number") or 1
                sid = str(act.target_slot_id or args.get("slot_id") or "").strip().lower()
                try:
                    pi = int(pnum)
                except (TypeError, ValueError):
                    pi = 1
                if sid:
                    bucket = visual_edited_by_page.setdefault(pi, [])
                    if sid not in bucket:
                        bucket.append(sid)

    user_req_engine = _infer_requested_engine_from_user_text(user_text, config_manager)

    out: list[PlannedAction] = []
    for act in actions:
        args = act.tool_args or {}
        if (
            act.tool_name == "render_and_composite"
            and str(args.get("action") or "").strip().lower() == "composite_page"
        ):
            if bool(args.get("all_pages")):
                target_pnums = [pg.page_number for pg in working_project.pages]
            else:
                raw_pn = act.target_page or args.get("page_number") or 1
                try:
                    target_pnums = [int(raw_pn)]
                except (TypeError, ValueError):
                    target_pnums = [1]
            for pnum in target_pnums:
                if pnum in pages_with_full_render or not (1 <= pnum <= len(working_project.pages)):
                    continue
                pg = working_project.pages[pnum - 1]
                explicit_eid = args.get("engine_id") or user_req_engine
                scripted_slots = [
                    s
                    for s in pg.slots.values()
                    if any(str(c or "").strip() for c in (s.chunks or ()))
                ]
                scripted_unrendered = [
                    s
                    for s in scripted_slots
                    if not (s.renders or [])
                    and (pnum, s.slot_id.lower()) not in rendered_page_slots
                ]
                edited_sids = [
                    sid
                    for sid in visual_edited_by_page.get(pnum, [])
                    if (pnum, sid) not in rendered_page_slots
                    and sid in pg.slots
                    and any(str(c or "").strip() for c in (pg.slots[sid].chunks or ()))
                ]
                has_any_rendered_slot = any(bool(s.renders) for s in scripted_slots)
                has_partial_staged_render = any(rp == pnum for rp, _ in rendered_page_slots)
                if scripted_unrendered and not has_any_rendered_slot and not has_partial_staged_render:
                    eff_eid, _, req_prot = _engine_requires_human_approval(
                        explicit_eid, scripted_unrendered[0], working_project, config_manager
                    )
                    render_args: dict[str, Any] = {
                        "action": "render_slot",
                        "page_number": pnum,
                        "slot_id": "all",
                    }
                    if explicit_eid:
                        render_args["engine_id"] = explicit_eid
                    out.append(
                        PlannedAction(
                            action_id=f"act_{uuid4().hex[:8]}",
                            kind="render_empty_or_draft",
                            target_page=pnum,
                            target_slot_id="all",
                            targets_locked_or_approved=False,
                            requires_protected_node=req_prot,
                            summary=f"Auto-render {len(scripted_unrendered)} unrendered slot(s) on page {pnum} via {eff_eid} before compositing",
                            diff_preview={
                                "action": "render_slot",
                                "page_number": pnum,
                                "slot_id": "all",
                                "engine_id": eff_eid,
                                "auto_prepended_before_composite": True,
                            },
                            tool_name="render_and_composite",
                            tool_args=render_args,
                        )
                    )
                    pages_with_full_render.add(pnum)
                else:
                    target_sids = list(
                        dict.fromkeys([*edited_sids, *(s.slot_id.lower() for s in scripted_unrendered)])
                    )
                    for sid in target_sids:
                        target_slot = pg.slots[sid]
                        eff_eid, _, req_prot = _engine_requires_human_approval(
                            explicit_eid, target_slot, working_project, config_manager
                        )
                        render_args = {
                            "action": "render_slot",
                            "page_number": pnum,
                            "slot_id": sid,
                        }
                        if explicit_eid:
                            render_args["engine_id"] = explicit_eid
                        has_prior = bool(target_slot.renders)
                        out.append(
                            PlannedAction(
                                action_id=f"act_{uuid4().hex[:8]}",
                                kind="reroll_render" if has_prior else "render_empty_or_draft",
                                target_page=pnum,
                                target_slot_id=sid,
                                targets_locked_or_approved=bool(
                                    target_slot.locked or target_slot.approval_state == "approved"
                                ),
                                requires_protected_node=req_prot,
                                summary=f"Auto-render {'revised' if has_prior else 'unrendered'} slot p{pnum}_{sid} via {eff_eid} before compositing",
                                diff_preview={
                                    "action": "render_slot",
                                    "page_number": pnum,
                                    "slot_id": sid,
                                    "engine_id": eff_eid,
                                    "auto_prepended_before_composite": True,
                                },
                                tool_name="render_and_composite",
                                tool_args=render_args,
                            )
                        )
                        rendered_page_slots.add((pnum, sid))
        out.append(act)
    return out


def _ensure_cast_sheets_before_renders(
    actions: list[PlannedAction],
    *,
    working_project: ProjectState,
    project_dir: Path,
    config_manager: ConfigManager,
    render_service: RenderService,
) -> list[PlannedAction]:
    """Ensure missing cast character/look sheets are rendered before non-blueprint panel renders."""
    if not actions or not working_project.cast:
        return actions

    def _has_disk_state_sheet(member: CastMember, state_id: str | None) -> bool:
        if state_id and state_id in (member.wardrobe_states or {}):
            st_obj = member.wardrobe_states[state_id]
            return any(
                (resolved := resolve_safe_repo_path(sp, project_dir)) is not None
                and resolved.is_file()
                for sp in (st_obj.sheet_paths or [])
                if sp
            )
        return _cast_sheet_path(member, project_dir) is not None

    has_sheet: set[tuple[str, str | None]] = set()
    for cid, member in working_project.cast.items():
        if _has_disk_state_sheet(member, None):
            has_sheet.add((cid, None))
        for st_id in (member.wardrobe_states or {}):
            if _has_disk_state_sheet(member, st_id):
                has_sheet.add((cid, st_id))

    ordered: list[PlannedAction] = []
    hoisted_indices: set[int] = set()
    proj_default_eid = working_project.default_image_engine_id or "blueprint-local"

    for idx, act in enumerate(actions):
        if idx in hoisted_indices:
            continue
        args = act.tool_args or {}

        if act.tool_name == "manage_character_profile":
            sub_act = str(args.get("action") or "upsert").strip().lower()
            raw_pid = args.get("profile_id") or args.get("id")
            if raw_pid and args.get("sheet_paths"):
                has_real_file = any(
                    (res_p := resolve_safe_repo_path(str(sp), project_dir)) is not None
                    and res_p.is_file()
                    for sp in (args.get("sheet_paths") or [])
                    if sp
                )
                if has_real_file:
                    st_id = (
                        (str(args.get("state_id") or "").strip() or None)
                        if sub_act == "upsert_state"
                        else None
                    )
                    has_sheet.add((str(raw_pid).strip(), st_id))
            ordered.append(act)
            continue

        if (
            act.tool_name == "render_and_composite"
            and str(args.get("action") or "").strip().lower()
            in {"render_cast_sheet", "build_turnaround"}
        ):
            pid = str(args.get("profile_id") or "").strip()
            st_id = (
                (str(args.get("state_id") or "").strip() or None)
                if str(args.get("action") or "").strip().lower() == "render_cast_sheet"
                else None
            )
            if pid:
                has_sheet.add((pid, st_id))
            ordered.append(act)
            continue

        if (
            act.tool_name == "render_and_composite"
            and str(args.get("action") or "").strip().lower() == "render_slot"
        ):
            targets = _resolve_render_slot_targets(
                working_project,
                args,
                target_page=act.target_page,
                target_slot_id=act.target_slot_id,
                require_match=False,
            )
            missing_targets: list[tuple[CastMember, str | None]] = []
            seen_missing: set[tuple[str, str | None]] = set()
            slot_non_bp_eid: str | None = None
            req_eid = args.get("engine_id")

            for _pnum, slot in targets:
                eff_eid, eng, _ = _engine_requires_human_approval(
                    req_eid, slot, working_project, config_manager
                )
                if eng is None or eng.adapter == "blueprint" or eff_eid == "blueprint-local":
                    continue
                if slot_non_bp_eid is None:
                    slot_non_bp_eid = eff_eid
                if slot.panel_type == "environment":
                    continue
                has_explicit = any(
                    (resolved := resolve_safe_repo_path(r, project_dir)) is not None
                    and resolved.is_file()
                    for r in (slot.reference_images or [])
                    if r
                )
                for member in resolve_slot_cast_members(
                    slot, working_project, has_explicit_refs=has_explicit
                ):
                    raw_st = str((slot.character_states or {}).get(member.id) or "").strip()
                    req_state_id: str | None = (
                        raw_st
                        if (raw_st and raw_st in (member.wardrobe_states or {}))
                        else None
                    )
                    key = (member.id, req_state_id)
                    if key not in has_sheet and key not in seen_missing:
                        seen_missing.add(key)
                        missing_targets.append((member, req_state_id))

            for member, req_state_id in missing_targets:
                later_sheet_idx: int | None = None
                blocked_by_cast_edit = False
                for j in range(idx + 1, len(actions)):
                    if j in hoisted_indices:
                        continue
                    later = actions[j]
                    largs = later.tool_args or {}
                    if later.tool_name == "manage_character_profile":
                        lpid = str(largs.get("profile_id") or largs.get("id") or "").strip()
                        if lpid == member.id:
                            blocked_by_cast_edit = True
                            break
                    if (
                        later.tool_name == "render_and_composite"
                        and str(largs.get("action") or "").strip().lower() == "render_cast_sheet"
                        and str(largs.get("profile_id") or "").strip() == member.id
                        and (str(largs.get("state_id") or "").strip() or None) == req_state_id
                    ):
                        later_sheet_idx = j
                        break

                if later_sheet_idx is not None and not blocked_by_cast_edit:
                    hoisted_indices.add(later_sheet_idx)
                    ordered.append(actions[later_sheet_idx])
                    has_sheet.add((member.id, req_state_id))
                    continue

                cs_eid, _cs_eng, cs_req_prot = _resolve_cast_sheet_engine_for_plan(
                    {},
                    working_project,
                    config_manager,
                    render_service,
                    fallback_engine_id=slot_non_bp_eid,
                )
                dedicated = render_service._find_dedicated_charsheet_engine()
                cs_tool_args: dict[str, Any] = {
                    "action": "render_cast_sheet",
                    "profile_id": member.id,
                }
                if req_state_id is not None:
                    cs_tool_args["state_id"] = req_state_id
                if dedicated is None and slot_non_bp_eid and slot_non_bp_eid != proj_default_eid:
                    cs_tool_args["engine_id"] = slot_non_bp_eid

                state_desc = f" ({req_state_id})" if req_state_id else ""
                diff_p: dict[str, Any] = {
                    "action": "render_cast_sheet",
                    "profile_id": member.id,
                    "engine_id": cs_eid,
                    "auto_prerequisite": True,
                }
                if req_state_id is not None:
                    diff_p["state_id"] = req_state_id

                ordered.append(
                    PlannedAction(
                        action_id=f"act_{uuid4().hex[:8]}",
                        kind="render_empty_or_draft",
                        requires_protected_node=cs_req_prot,
                        summary=f"Generate cast sheet for {member.id}{state_desc} before rendering (via {cs_eid})",
                        diff_preview=diff_p,
                        tool_name="render_and_composite",
                        tool_args=cs_tool_args,
                    )
                )
                has_sheet.add((member.id, req_state_id))

        ordered.append(act)

    return ordered


_FORGED_SYSTEM_RECEIPT_RE = re.compile(
    r"(?:\r?\n)*\[System Tool Receipt:[^\]]*\]",
    re.IGNORECASE,
)

_STEP_LIMIT_FALLBACK_RE = re.compile(
    r"\bReached\s+step\s+limit\s*\(",
    re.IGNORECASE,
)

_UNEXECUTED_MUTATION_CLAIM_RE = re.compile(
    r"(?:\b(?:i(?:'|’)?ve|i\s+have)\s+(?:staged|updated|rewritten|applied|fixed|bound|pinned|rerolled|rendered|re-?composited|composited|generated|created|scripted|shortened|changed)\b"
    r"|\bwhat\s+i(?:'|’)?ve\s+staged\b"
    r"|\bstaged\s+(?:a\s+)?(?:reroll|fix|render|update|action|cast\s+sheet)\b"
    r"|\bstaged\s+\d+\s+actions?\b"
    r"|\bchanges\s+have\s+been\s+applied\b"
    r"|\bapplied\s+the\s+(?:changes|fix|updates?)\b"
    r"|\bpanel\s+now\s+renders\s+correctly\b"
    r"|\b(?:all\s+\d+\s+)?(?:panels?|slots?|pages?|sheets?)\s+(?:are\s+|have\s+been\s+)?(?:fully\s+)?(?:re-?rendered|rendered|re-?composited|composited|generated)\b"
    r"|\b(?:the\s+)?(?:page|panel|slot|header|balloons?|dialogue|lettering)\s+(?:has|have)\s+been\s+(?:re-?composited|re-?rendered|updated|changed|shortened|fixed|revised|edited)\b"
    r"|\b(?:fixes?|edits?|updates?|changes?|tweaks?|lettering)\s+(?:are|is)\s+(?:done|complete|updated|applied|saved)\b"
    r"|\b(?:panel|slot|page)\s+\d+\s*[—–:-]\s*(?:updated|fixed|revised|re-?rendered|re-?composited)\b"
    r"|\b(?:then|and)\s+re-?composited\b"
    r"|\bscene\s+header\b[^.\n]{0,40}\b(?:shortened|updated|changed)\s+to\b"
    r"|\bonly\s+the\s+(?:balloons?|dialogue|lettering|header|text)\b[^.\n]{0,40}\b(?:changed|updated|edited)\b"
    r"|\brendered\s+(?:and|&)\s+composited\b"
    r"|\bpage\s+\d+\s+(?:is\s+)?(?:fully\s+)?(?:rendered|re-?composited|composited)\b"
    r"|\brewrote\s+the\s+prompt\b"
    r"|\bbound\s+all\b"
    r"|\bpinned\s+the\b"
    r"|\[System Tool Receipt:"
    r"|\bReached\s+step\s+limit\s*\("
    r"|\bplan_status\s*=\s*(?:applied|proposed|approved)\b"
    r"|✅\s*fixed\b"
    r"|\bfixed\s*[—–-]\s*p\d+)",
    re.IGNORECASE,
)


_CONDITIONAL_PROPOSAL_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"if\s+you(?:'|’)?(?:d|\s+would)?\s+(?:like|want|prefer|agree|confirm)"
    r"|if\s+(?:approved|confirmed)"
    r"|once\s+(?:applied|approved|confirmed|you\s+(?:click|hit|approve|confirm))"
    r"|when\s+you(?:'|’)?(?:re|\s+are)\s+ready"
    r"|want\s+me\s+to"
    r"|would\s+you\s+like(?:\s+me)?\s+to"
    r"|should\s+i"
    r"|shall\s+i"
    r"|we\s+could"
    r"|we\s+can"
    r"|i\s+can"
    r"|i\s+could"
    r"|i(?:'|’)?(?:ll|\s+will)"
    r"|i(?:'|’)?d\s+(?:be\s+happy\s+to|recommend)"
    r"|to\s+fix\s+this,?\s+i\s+(?:can|could|would)"
    r")\b[^.!?\n;]*",
    re.IGNORECASE,
)

_NEGATED_MUTATION_CLAUSE_RE = re.compile(
    r"(?:\bno\s+(?:changes?|edits?|updates?|actions?|mutations?|panels?|pages?|slots?|sheets?)\s+"
    r"(?:were|was|have\s+been|has\s+been|are|had\s+been)\s+"
    r"(?:staged|applied|made|done|saved|rendered|composited|updated|changed|rerolled|generated)\b[^.!?\n;]*"
    r"|\bnothing\s+(?:was|has\s+been|is)\s+"
    r"(?:staged|applied|made|done|saved|rendered|composited|updated|changed|rerolled|generated)\b[^.!?\n;]*"
    r"|\b(?:i|we)\s+(?:have\s+not|haven(?:'|’)?t|did\s+not|didn(?:'|’)?t|had\s+not|hadn(?:'|’)?t)\s+"
    r"(?:[a-z0-9_-]+\s+){0,3}"
    r"(?:staged|updated|rewritten|applied|fixed|bound|pinned|rerolled|re-?rendered|rendered|"
    r"re-?composited|composited|generated|created|scripted|shortened|changed|made|touched|modified)\b[^.!?\n;]*"
    r"|\b(?:it|this|the\s+(?:page|panel|slot|header|cast|sheet)|panels?|pages?|slots?|changes?)\s+"
    r"(?:has\s+not|hasn(?:'|’)?t|have\s+not|haven(?:'|’)?t|was\s+not|wasn(?:'|’)?t|"
    r"were\s+not|weren(?:'|’)?t|is\s+not|isn(?:'|’)?t|are\s+not|aren(?:'|’)?t)\s+"
    r"(?:yet\s+)?(?:been\s+)?"
    r"(?:staged|updated|rewritten|applied|fixed|bound|pinned|rerolled|re-?rendered|rendered|"
    r"re-?composited|composited|generated|created|scripted|shortened|changed|done|saved)\b[^.!?\n;]*"
    r"|\bnot\s+yet\s+(?:staged|updated|rewritten|applied|fixed|bound|pinned|rerolled|re-?rendered|rendered|"
    r"re-?composited|composited|generated|created|scripted|shortened|changed|done)\b[^.!?\n;]*)",
    re.IGNORECASE,
)

_FORGED_OR_MARKER_CLAIM_RE = re.compile(
    r"(?:\[System Tool Receipt:"
    r"|\bReached\s+step\s+limit\s*\("
    r"|\bplan_status\s*=\s*(?:applied|proposed|approved)\b"
    r"|✅\s*fixed\b"
    r"|\bfixed\s*[—–-]\s*p\d+)",
    re.IGNORECASE,
)

_PURE_DIAGNOSTIC_OPENER_RE = re.compile(
    r"^(?:why\b|what\s+happened\b|what(?:'|’)?s\s+(?:wrong|happening|going\s+on|in|on)\b|"
    r"what\s+is\s+(?:wrong|happening|going\s+on|currently|in|causing)\b|what\s+caused\b|"
    r"explain\b|can\s+you\s+explain\b|could\s+you\s+explain\b|"
    r"how\s+(?:did|come|does|is)\b|tell\s+me\s+(?:why|what|how)\b)",
    re.IGNORECASE,
)

_EXPLICIT_MUTATION_INTENT_RE = re.compile(
    r"\b(?:please\s+(?:fix|update|render|reroll|redraw|change|rewrite|edit|apply|stage|composite|re-?composite|shorten|make|script|write|create|generate)"
    r"|(?:and|then)\s+(?:fix|update|render|reroll|redraw|change|rewrite|edit|apply|stage|composite|re-?composite|shorten)"
    r"|(?:can|could|would)\s+you\s+(?:fix|update|render|reroll|redraw|change|rewrite|edit|apply|stage|composite|re-?composite|shorten)"
    r"|fix\s+(?:it|this|that|the|p\d+|panel|slot|page)"
    r"|apply\s+(?:those|the|these|this))\b",
    re.IGNORECASE,
)


def _is_pure_diagnostic_user_prompt(user_text: str) -> bool:
    low = (user_text or "").strip().lower()
    if not low:
        return False
    if _EXPLICIT_MUTATION_INTENT_RE.search(low):
        return False
    return bool(_PURE_DIAGNOSTIC_OPENER_RE.search(low))


def _reply_claims_unexecuted_mutation(reply_text: str) -> bool:
    text = (reply_text or "").strip()
    if not text:
        return False
    if _FORGED_OR_MARKER_CLAIM_RE.search(text):
        return True
    for raw_seg in re.split(r"(?<=[.!?\n;])\s+|\n+", text):
        seg = raw_seg.strip()
        if not seg:
            continue
        if seg.endswith("?"):
            continue
        masked = _NEGATED_MUTATION_CLAUSE_RE.sub(" ", seg)
        masked = _CONDITIONAL_PROPOSAL_CLAUSE_RE.sub(" ", masked).strip()
        if masked and _UNEXECUTED_MUTATION_CLAIM_RE.search(masked):
            return True
    return False


def _format_prior_assistant_receipt(
    prior_turn: ChatTurn,
    plans_by_id: dict[str, ActionPlan],
) -> str:
    plan = plans_by_id.get(prior_turn.plan_id) if prior_turn.plan_id else None
    tool_names = [t.name for t in prior_turn.tool_trace]
    action_count = len(plan.actions) if plan is not None else 0
    if tool_names or action_count > 0:
        tools_label = ", ".join(tool_names[:8]) if tool_names else "none"
        status_label = plan.status if plan is not None else "none"
        return (
            f"\n[System Tool Receipt: called {len(tool_names)} tool(s) ({tools_label}); "
            f"staged {action_count} action(s), plan_status={status_label}]"
        )
    return "\n[System Tool Receipt: 0 tools called, 0 mutations staged — read-only prose reply only]"


def _run_showrunner_finalizer_lint(project: ProjectState) -> ScriptLintReport:
    """
    Run R4 script lint in Showrunner's finalizer: auto-clean non-ASCII leaks, mood/misspelled SFX,
    empty hair locks, and visual metaphors, while flagging per-page SFX cap (>2) as a warning so
    authoring flows are not surprised by silent SFX deletion prior to pre-render lint.
    """
    pre_sfx: dict[tuple[int, str], list[SfxItem]] = {
        (page.page_number, sid): [item.model_copy(deep=True) for item in slot.sfx]
        for page in project.pages
        for sid, slot in page.slots.items()
    }
    report = lint_project_script(project, auto_clean=True)
    if not any(iss.code == "sfx_per_page_cap" and iss.auto_cleaned for iss in report.issues):
        return report

    # Index item-level SFX cleanups by exact location `<panel_loc>.sfx[<idx>]`
    removed_locs: set[str] = set()
    replaced_text_by_loc: dict[str, str] = {}
    for iss in report.issues:
        if iss.code == "non_canonical_sfx" and iss.auto_cleaned:
            if iss.after == "":
                removed_locs.add(iss.location)
            elif iss.after:
                replaced_text_by_loc[iss.location] = iss.after
        elif iss.code == "non_ascii_leak" and iss.auto_cleaned and ".sfx[" in iss.location and iss.after:
            replaced_text_by_loc.setdefault(iss.location, iss.after)

    trimmed_pages: set[int] = set()
    for page in project.pages:
        page_had_cap = any(
            iss.code == "sfx_per_page_cap"
            and iss.auto_cleaned
            and any(
                iss.location.startswith(f"{(slot.panel_id or f'p{page.page_number}_{sid}')}.sfx[")
                for sid, slot in page.slots.items()
            )
            for iss in report.issues
        )
        if not page_had_cap:
            continue
        trimmed_pages.add(page.page_number)
        for sid, slot in page.slots.items():
            panel_loc = slot.panel_id or f"p{page.page_number}_{sid}"
            orig_list = pre_sfx.get((page.page_number, sid), [])
            restored_list: list[SfxItem] = []
            for s_idx, item in enumerate(orig_list):
                loc = f"{panel_loc}.sfx[{s_idx}]"
                if loc in removed_locs:
                    continue
                if loc in replaced_text_by_loc:
                    item.text = replaced_text_by_loc[loc]
                restored_list.append(item)
            slot.sfx = restored_list

    new_issues: list[ScriptLintIssue] = [
        iss
        for iss in report.issues
        if not (iss.code == "sfx_per_page_cap" and iss.auto_cleaned)
    ]
    for page in project.pages:
        if page.page_number not in trimmed_pages:
            continue
        total_sfx = sum(len(s.sfx) for s in page.slots.values())
        if total_sfx > 2:
            new_issues.append(
                ScriptLintIssue(
                    code="sfx_per_page_cap",
                    severity="warning",
                    location=f"p{page.page_number}",
                    message=(
                        f"Page {page.page_number} has {total_sfx} SFX items "
                        "(maximum 2 per page enforced at pre-render lint)."
                    ),
                    auto_cleaned=False,
                    before=str(total_sfx),
                    after="2",
                )
            )

    auto_cleaned_count = sum(1 for item in new_issues if item.severity == "cleaned" or item.auto_cleaned)
    blocking_count = sum(1 for item in new_issues if item.severity == "blocking")
    warning_count = sum(1 for item in new_issues if item.severity == "warning")
    return ScriptLintReport(
        passed=(blocking_count == 0),
        auto_cleaned_count=auto_cleaned_count,
        blocking_count=blocking_count,
        warning_count=warning_count,
        issues=new_issues,
        waived_issues=report.waived_issues,
        waived_count=report.waived_count,
    )


def _apply_selected_actions_transactionally(
    slug: str,
    actions: list[PlannedAction],
    *,
    override_locked: bool,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
    added_snapshots_out: list[tuple[int, str]] | None = None,
    plan_id: str | None = None,
    cancel_event: threading.Event | None = None,
    lint_report_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    with project_store.get_lock(slug):
        baseline_check = project_store.get_project(slug)
        _check_actions_locks_on_project(actions, baseline_check, override_locked=override_locked)

    _prevalidate_actions_before_apply(
        slug,
        actions,
        baseline_check,
        override_locked=override_locked,
        config_manager=config_manager,
        project_store=project_store,
        engine_registry=engine_registry,
        render_service=render_service,
    )

    added_snapshots: list[tuple[int, str]] = []
    with project_store.get_lock(slug):
        baseline = project_store.get_project(slug)
        pre_apply_backup = baseline.model_copy(deep=True)
        _check_actions_locks_on_project(actions, baseline, override_locked=override_locked)

        # Record one PageSnapshot(reason="showrunner_apply") per affected page BEFORE apply
        affected_pages = _affected_pages_for_actions(actions, baseline)
        for pnum in affected_pages:
            snap = project_store._record_page_snapshot_unlocked(
                baseline, pnum, reason="showrunner_apply"
            )
            added_snapshots.append((pnum, snap.snapshot_id))
            if added_snapshots_out is not None:
                added_snapshots_out.append((pnum, snap.snapshot_id))
        project_store.save_project(baseline)

    results: list[dict[str, Any]] = []
    final_progress_status = "completed"
    try:
        for idx, act in enumerate(actions, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelledError("ActionPlan cancelled by user")
            if plan_id:
                sse_bus.publish(
                    slug,
                    "showrunner.plan_progress",
                    {
                        "project_slug": slug,
                        "plan_id": plan_id,
                        "action_index": idx,
                        "total_actions": len(actions),
                        "action_id": act.action_id,
                        "summary": act.summary,
                        "status": "running",
                    },
                )
            res = _execute_single_action(
                act,
                slug=slug,
                override_locked=override_locked,
                config_manager=config_manager,
                project_store=project_store,
                sse_bus=sse_bus,
                engine_registry=engine_registry,
                render_service=render_service,
                cancel_event=cancel_event,
            )
            results.append(res)
        with project_store.get_lock(slug):
            proj_after = project_store.get_project(slug)
            applied_lint = _run_showrunner_finalizer_lint(proj_after)
            if applied_lint.auto_cleaned_count > 0:
                project_store.save_project(proj_after)
            if lint_report_out is not None:
                lint_report_out.clear()
                lint_report_out.update(applied_lint.model_dump(mode="json"))
        _maybe_auto_composite_rendered_pages(
            slug,
            actions,
            project_store=project_store,
            sse_bus=sse_bus,
        )
        return results
    except RenderCancelledError:
        final_progress_status = "cancelled"
        _rollback_scoped_changes(
            project_store,
            slug,
            pre_apply_backup,
            actions,
            added_snapshots=added_snapshots,
            succeeded_count=len(results),
        )
        raise
    except Exception:
        final_progress_status = "error"
        _rollback_scoped_changes(
            project_store,
            slug,
            pre_apply_backup,
            actions,
            added_snapshots=added_snapshots,
            succeeded_count=len(results),
        )
        raise
    finally:
        if plan_id:
            sse_bus.publish(
                slug,
                "showrunner.plan_progress",
                {
                    "project_slug": slug,
                    "plan_id": plan_id,
                    "action_index": len(results),
                    "total_actions": len(actions),
                    "status": final_progress_status,
                },
            )


def approve_plan(
    *,
    slug: str,
    plan_id: str,
    req: Any,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
) -> dict[str, Any]:
    clean_slug = validate_slug(slug)
    with _get_plan_execution_lock(clean_slug):
        with project_store.get_lock(clean_slug):
            project = project_store.get_project(clean_slug)
            plan = project_store.get_action_plan(clean_slug, plan_id)
            if plan.status not in {"proposed", "approved"}:
                raise ActionPlanStateError(
                    f"ActionPlan {plan_id!r} cannot be approved from status {plan.status!r}"
                )

            actions_copy = [a.model_copy(deep=True) for a in plan.actions]
            action_ids = getattr(req, "action_ids", None)
            edited_actions = getattr(req, "edited_actions", None) or {}
            override_locked = bool(getattr(req, "override_locked", False))

            if action_ids is not None:
                if len(action_ids) == 0:
                    raise ValueError("action_ids must not be empty when provided")
                by_id = {a.action_id: a for a in actions_copy}
                missing = [aid for aid in action_ids if aid not in by_id]
                if missing:
                    raise ValueError(f"Unknown action_ids: {missing}")
                selected_set = set(action_ids)
                selected_actions = [a for a in actions_copy if a.action_id in selected_set]
            else:
                selected_actions = actions_copy

            for act in selected_actions:
                patch = edited_actions.get(act.action_id)
                if isinstance(patch, dict) and patch:
                    raw_patch = (
                        patch["tool_args"]
                        if isinstance(patch.get("tool_args"), dict)
                        else patch
                    )
                    sanitized_patch = {
                        k: v for k, v in raw_patch.items() if k != "override_locked"
                    }
                    merged = {**act.tool_args, **sanitized_patch}
                    act.tool_args = sanitize_for_json(merged)
                    if act.tool_args.get("model") is not None and _is_video_model(
                        str(act.tool_args["model"])
                    ):
                        raise ValueError(
                            f"Video model {act.tool_args['model']!r} is rejected for still panel rendering"
                        )
                    if "page_number" in act.tool_args:
                        if act.tool_args["page_number"] is None:
                            act.target_page = None
                        else:
                            pnum = _coerce_page_number(
                                act.tool_args["page_number"], min_value=1
                            )
                            act.target_page = pnum
                            act.tool_args["page_number"] = pnum
                    if act.tool_name == "audit_panel_qa":
                        if "max_rerolls" in act.tool_args and act.tool_args["max_rerolls"] is not None:
                            mr_val = _coerce_strict_int(
                                act.tool_args["max_rerolls"],
                                field_name="max_rerolls",
                            )
                            act.tool_args["max_rerolls"] = max(0, min(3, mr_val))
                        if "seed_bump" in act.tool_args and act.tool_args["seed_bump"] is not None:
                            act.tool_args["seed_bump"] = _coerce_strict_int(
                                act.tool_args["seed_bump"],
                                field_name="seed_bump",
                                min_value=1,
                                max_value=100000,
                            )
                    if act.tool_args.get("all_pages"):
                        act.target_page = None
                    if "slot_id" in act.tool_args:
                        act.target_slot_id = (
                            None
                            if act.tool_args["slot_id"] is None
                            else (str(act.tool_args["slot_id"]).strip() or None)
                        )
                    if act.tool_name in {"swap_models", "configure_engines_and_inpaint"}:
                        eff_scope = str(act.tool_args.get("scope") or "").strip().lower()
                        if eff_scope == "project":
                            act.target_page = None
                            act.target_slot_id = None
                        elif eff_scope == "page":
                            act.target_slot_id = None
                        elif (
                            act.tool_name == "swap_models"
                            and act.target_slot_id is None
                            and "page_number" not in act.tool_args
                        ):
                            act.target_page = None

            _check_actions_locks_on_project(
                selected_actions, project, override_locked=override_locked
            )
            pre_apply_backup = project.model_copy(deep=True)

        added_snaps: list[tuple[int, str]] = []
        applied_lint_out: dict[str, Any] = {}
        applied_ok = False
        cancel_ev = threading.Event()
        cancel_key = (clean_slug, plan_id)
        t_apply0 = time.monotonic()
        with _ACTIVE_PLAN_CANCELS_LOCK:
            _ACTIVE_PLAN_CANCELS[cancel_key] = cancel_ev
        try:
            results = _apply_selected_actions_transactionally(
                clean_slug,
                selected_actions,
                override_locked=override_locked,
                config_manager=config_manager,
                project_store=project_store,
                sse_bus=sse_bus,
                engine_registry=engine_registry,
                render_service=render_service,
                added_snapshots_out=added_snaps,
                plan_id=plan_id,
                cancel_event=cancel_ev,
                lint_report_out=applied_lint_out,
            )
            applied_ok = True

            with project_store.get_lock(clean_slug):
                updated_plan, saved_project = project_store.update_action_plan_status(
                    clean_slug,
                    plan_id,
                    "applied",
                    allowed_from={"proposed", "approved"},
                    actions=actions_copy,
                    requires_approval=False,
                )
            log_studio_event(
                "plan.approved",
                projects_dir=project_store.projects_dir,
                enabled=bool(saved_project.telemetry_enabled),
                slug=clean_slug,
                plan_id=plan_id,
                action_count=len(selected_actions),
                executed_count=len(results),
                elapsed_sec=round(time.monotonic() - t_apply0, 3),
            )
        except RenderCancelledError as exc:
            log_studio_event(
                "plan.cancelled",
                projects_dir=project_store.projects_dir,
                enabled=bool(project.telemetry_enabled),
                slug=clean_slug,
                plan_id=plan_id,
                action_count=len(selected_actions),
                elapsed_sec=round(time.monotonic() - t_apply0, 3),
                reason=str(exc),
            )
            raise
        except Exception as exc:
            log_studio_event(
                "plan.failed",
                projects_dir=project_store.projects_dir,
                enabled=bool(project.telemetry_enabled),
                slug=clean_slug,
                plan_id=plan_id,
                action_count=len(selected_actions),
                elapsed_sec=round(time.monotonic() - t_apply0, 3),
                error=str(exc),
            )
            if applied_ok:
                _rollback_scoped_changes(
                    project_store,
                    clean_slug,
                    pre_apply_backup,
                    selected_actions,
                    added_snapshots=added_snaps,
                    succeeded_count=len(selected_actions),
                )
            raise
        finally:
            with _ACTIVE_PLAN_CANCELS_LOCK:
                if _ACTIVE_PLAN_CANCELS.get(cancel_key) is cancel_ev:
                    _ACTIVE_PLAN_CANCELS.pop(cancel_key, None)

    return sanitize_for_json(
        {
            "ok": True,
            "plan": updated_plan.model_dump(mode="json"),
            "results": results,
            "lint_report": applied_lint_out or None,
            "project": saved_project.model_dump(mode="json"),
        }
    )


def reject_plan(
    *,
    slug: str,
    plan_id: str,
    req: Any,
    project_store: ProjectStore,
) -> dict[str, Any]:
    clean_slug = validate_slug(slug)
    reason = str(getattr(req, "reason", None) or "").strip()
    with _get_plan_execution_lock(clean_slug):
        with project_store.get_lock(clean_slug):
            current = project_store.get_action_plan(clean_slug, plan_id)
            if current.status not in {"proposed", "approved"}:
                raise ActionPlanStateError(
                    f"ActionPlan {plan_id!r} cannot be rejected from status {current.status!r}"
                )
            reasons = list(current.approval_reasons)
            if reason:
                reasons.append(f"rejected:{reason}")
            updated_plan, saved_project = project_store.update_action_plan_status(
                clean_slug,
                plan_id,
                "rejected",
                allowed_from={"proposed", "approved"},
                approval_reasons=reasons,
            )
    return sanitize_for_json(
        {
            "ok": True,
            "plan": updated_plan.model_dump(mode="json"),
            "project": saved_project.model_dump(mode="json"),
        }
    )


# ---------------------------------------------------------------------------
# Showrunner Autonomous Tool Loop (`run_showrunner_turn`)
# ---------------------------------------------------------------------------


def build_worldbook_scan_text(
    project: ProjectState,
    *,
    prompt: str = "",
    active_page: int | None = None,
    thread_messages: list[ChatTurn] | None = None,
) -> str:
    """Collect the trigger corpus for Worldbook keyword matching."""
    parts: list[str] = []
    if prompt and prompt.strip():
        parts.append(prompt.strip())
    for turn in (thread_messages or [])[-4:]:
        txt = str(turn.content or "").strip()
        if txt:
            parts.append(txt)
    if project.pages:
        pnum = (
            active_page
            if active_page is not None and 1 <= active_page <= len(project.pages)
            else 1
        )
        page = project.pages[pnum - 1]
        if page.scene_header and page.scene_header.strip():
            parts.append(page.scene_header.strip())
        for slot in page.slots.values():
            for chunk in slot.chunks:
                if chunk and chunk.strip():
                    parts.append(chunk.strip())
            for bal in slot.balloons:
                if bal.speaker and bal.speaker.strip():
                    parts.append(bal.speaker.strip())
                if bal.text and bal.text.strip():
                    parts.append(bal.text.strip())
            for cap in slot.captions:
                if cap.text and cap.text.strip():
                    parts.append(cap.text.strip())
    return "\n".join(parts)


def select_triggered_worldbook_entries(
    project: ProjectState,
    scan_text: str,
) -> tuple[list[WorldbookEntry], int]:
    """Match enabled always-on and keyword-triggered Worldbook entries within worldbook_max_chars."""
    entries = list(getattr(project, "worldbook", None) or [])
    if not entries:
        return [], 0
    max_chars = int(getattr(project, "worldbook_max_chars", 3000) or 3000)
    scan_low = (scan_text or "").lower()
    matched: list[tuple[int, WorldbookEntry]] = []
    for idx, entry in enumerate(entries):
        if not entry.enabled:
            continue
        is_hit = bool(entry.always_on)
        if not is_hit and scan_low and entry.keywords:
            for kw in entry.keywords:
                clean_kw = str(kw or "").strip()
                if not clean_kw:
                    continue
                if any(ch.isspace() for ch in clean_kw):
                    if clean_kw.lower() in scan_low:
                        is_hit = True
                        break
                else:
                    if re.search(rf"(?i)(?<!\w){re.escape(clean_kw)}(?!\w)", scan_text):
                        is_hit = True
                        break
        if is_hit:
            matched.append((idx, entry))

    matched.sort(key=lambda pair: (not pair[1].always_on, -int(pair[1].priority), pair[0]))
    selected: list[WorldbookEntry] = []
    used_chars = 0
    for _, entry in matched:
        rendered_len = len(entry.title) + len(entry.content) + len(entry.category) + 12
        if selected and used_chars + rendered_len > max_chars:
            continue
        if not selected and rendered_len > max_chars:
            # Always let the highest-priority matched entry fit within budget on its own
            selected.append(entry)
            used_chars += rendered_len
            break
        selected.append(entry)
        used_chars += rendered_len
    return selected, used_chars


def _build_authors_note_directive(
    project: ProjectState,
    *,
    writing_pacing: WritingPacingMode,
) -> str:
    cfg = getattr(project, "authors_note", None) or AuthorsNoteConfig()
    lines: list[str] = []
    if cfg.enabled and (cfg.content or "").strip():
        lines.append(cfg.content.strip())
    if cfg.enabled and cfg.plain_text_only:
        lines.append(
            "Formatting Rule: Output plain text only — do NOT use Markdown asterisks, bold (**), italics (*), or emphasis markup."
        )
    if writing_pacing == "co_write" and getattr(project, "suggest_story_options", True):
        lines.append(
            "Co-Write Continuation Rule: When replying conversationally (or after finishing a single-page script), "
            "end your reply with 2-3 distinct, concrete options to continue the story wrapped in "
            "<options>...</options> tags (one concise option per line, numbered 1-3)."
        )
    if not lines:
        return ""
    return "[Author's Note — Follow Strictly]\n" + "\n".join(lines) + "\n[/Author's Note]"


def inject_authors_note_at_depth(
    messages: list[dict[str, Any]],
    note_block: str,
    *,
    depth: int = 1,
) -> list[dict[str, Any]]:
    """Inject Author's Note near the end of chat history without mid-conversation system roles."""
    clean_note = (note_block or "").strip()
    if not clean_note or not messages:
        return messages
    out = [dict(m) for m in messages]
    non_system_indices = [i for i, m in enumerate(out) if m.get("role") != "system"]
    if not non_system_indices:
        out.append({"role": "user", "content": clean_note})
        return out

    clamped_depth = max(0, min(6, int(depth)))
    target_pos = max(0, len(non_system_indices) - 1 - clamped_depth)
    target_idx = non_system_indices[target_pos]

    # Strict Jinja chat templates (Qwen/Llama) require alternating user/assistant roles and no mid-thread system role.
    if out[target_idx].get("role") != "user":
        prev_users = [i for i in non_system_indices[:target_pos] if out[i].get("role") == "user"]
        if prev_users:
            target_idx = prev_users[-1]
        else:
            last_users = [i for i in non_system_indices if out[i].get("role") == "user"]
            if last_users:
                target_idx = last_users[-1]
            else:
                out.append({"role": "user", "content": clean_note})
                return out

    existing_txt = str(out[target_idx].get("content") or "").strip()
    out[target_idx]["content"] = (
        f"{clean_note}\n\n{existing_txt}" if (clamped_depth > 0 and existing_txt) else (
            f"{existing_txt}\n\n{clean_note}" if existing_txt else clean_note
        )
    )
    return out


_OPTIONS_TAG_RE = re.compile(r"<options>\s*([\s\S]*?)\s*</options>", re.IGNORECASE)
_TRAILING_OPTIONS_HEADER_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:#{1,4}[ \t]*)?(?:\*\*)?(?:options|next options|next beats|story options|directions|continue with)(?:\*\*)?[ \t]*:?[ \t]*\n((?:[ \t]*(?:\d+[.)]|[-*•])[ \t]+.+\n?){2,4})\s*$",
    re.IGNORECASE,
)


def extract_story_options(
    content: str,
    *,
    allow_fallback: bool = False,
) -> tuple[str, list[str]]:
    """Extract 2-3 clickable continuation options and strip explicit <options> tags from displayed text."""
    text = str(content or "")
    if not text.strip():
        return text, []

    def _clean_lines(block: str) -> list[str]:
        opts: list[str] = []
        seen: set[str] = set()
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            line = re.sub(r"^(?:\d+[.)]|[-*•])\s+", "", line).strip()
            line = line.strip("\"' ")
            if not line:
                continue
            key = line.lower()
            if key in seen:
                continue
            seen.add(key)
            opts.append(line[:220])
            if len(opts) >= 3:
                break
        return opts

    tag_match = _OPTIONS_TAG_RE.search(text)
    if tag_match is not None:
        parsed = _clean_lines(tag_match.group(1))
        stripped = _OPTIONS_TAG_RE.sub("", text).strip()
        return stripped, parsed

    if allow_fallback:
        fb_match = _TRAILING_OPTIONS_HEADER_RE.search(text)
        if fb_match is not None:
            parsed = _clean_lines(fb_match.group(1))
            if 2 <= len(parsed) <= 3:
                return text[: fb_match.start()].strip(), parsed

    return text.strip(), []


def _build_story_context_block(
    project: ProjectState,
    *,
    active_page: int | None = None,
    recent_text: str = "",
    triggered_worldbook: list[WorldbookEntry] | None = None,
) -> str:
    """Format compact synopsis, cast/location bibles, worldbook lore, continuity ledger, and windowed page summary."""
    synopsis = (project.synopsis or "").strip()
    if synopsis:
        lines: list[str] = [f"Synopsis: {synopsis}"]
    else:
        lines = [
            "Synopsis: (empty — establish an issue synopsis and multi-page beat sheet via "
            "update_project_metadata + plan_issue_pages before rendering a new comic)"
        ]

    if project.cast:
        lines.append("Cast Bible:")
        active_page_obj = (
            project.pages[active_page - 1]
            if (active_page is not None and 1 <= active_page <= len(project.pages))
            else (project.pages[0] if project.pages else None)
        )
        active_cast_ids: set[str] = set()
        if active_page_obj is not None:
            for sl in active_page_obj.slots.values():
                active_cast_ids.update(sl.character_profile_ids or [])
        recent_low = (recent_text or "").lower()
        include_all_personas = len(project.cast) <= 4
        for cid, m in project.cast.items():
            lora_part = f"; lora={m.lora_name}" if m.lora_name else ""
            sheet_count = len(m.sheet_paths or []) + sum(
                len(v) for v in (m.variant_sheets or {}).values()
            )
            sheet_part = (
                f"; sheets={sheet_count}"
                if sheet_count > 0
                else "; sheets=MISSING (render_cast_sheet before rendering panels)"
            )
            states_part = ""
            if getattr(m, "wardrobe_states", None):
                st_summary = ", ".join(
                    f"{sid}(sheets={len(st.sheet_paths or [])})"
                    for sid, st in m.wardrobe_states.items()
                )
                states_part = f"; looks=[{st_summary}]"
            lines.append(
                f"- {cid} ({m.name}): hair={m.canonical_hair_lock or '-'}; "
                f"wardrobe={m.default_wardrobe or '-'}; acc={m.accessories or '-'}{lora_part}{sheet_part}{states_part}"
            )
            in_focus = (
                include_all_personas
                or cid in active_cast_ids
                or (cid.lower() in recent_low if recent_low else False)
                or ((m.name or "").strip().lower() in recent_low if recent_low and (m.name or "").strip() else False)
            )
            if in_focus:
                persona_bits: list[str] = []
                if (getattr(m, "archetype", "") or "").strip():
                    persona_bits.append(f"archetype={m.archetype.strip()}")
                if (getattr(m, "personality", "") or "").strip():
                    persona_bits.append(f"personality={m.personality.strip()}")
                if (getattr(m, "speech_style", "") or "").strip():
                    persona_bits.append(f"speech={m.speech_style.strip()}")
                if (getattr(m, "cadence", "") or "").strip():
                    persona_bits.append(f"cadence={m.cadence.strip()}")
                if (getattr(m, "subtext_avoidance", "") or "").strip():
                    persona_bits.append(f"talks_around={m.subtext_avoidance.strip()}")
                if getattr(m, "verbal_habits", None):
                    persona_bits.append("habits=[" + ", ".join(m.verbal_habits[:4]) + "]")
                if getattr(m, "never_says", None):
                    persona_bits.append("never_says=[" + ", ".join(m.never_says[:4]) + "]")
                if getattr(m, "sample_lines", None):
                    persona_bits.append(
                        "tone_examples_DO_NOT_COPY=[" + " | ".join(repr(s) for s in m.sample_lines[:3]) + "]"
                    )
                if (getattr(m, "relationships", "") or "").strip():
                    persona_bits.append(f"dynamics={m.relationships.strip()}")
                if persona_bits:
                    lines.append("  Story Persona (chat/writing only): " + "; ".join(persona_bits))
    else:
        lines.append("Cast Bible: none")

    if triggered_worldbook:
        lines.append("Worldbook (Triggered Lore & Rules):")
        for wb in triggered_worldbook:
            tag = "ALWAYS ON" if wb.always_on else wb.category.upper()
            lines.append(f"- [{tag}] {wb.title}: {wb.content}")

    if project.locations:
        lines.append("Location Bible:")
        for lid, loc in project.locations.items():
            vis = (loc.visual_description or "-").strip()
            if len(vis) > 110:
                vis = vis[:107].rstrip() + "..."
            mood = (loc.lighting_mood or "-").strip()
            if len(mood) > 60:
                mood = mood[:57].rstrip() + "..."
            lines.append(
                f"- {lid} ({loc.name}, sheets={len(loc.sheet_paths or [])}): {vis} | mood={mood}"
            )

    if project.story_spine is not None:
        sp = project.story_spine
        spine_bits: list[str] = []
        if sp.concrete_stakes:
            spine_bits.append(f"stakes={sp.concrete_stakes}")
        if sp.human_conflict:
            spine_bits.append(f"conflict={sp.human_conflict}")
        if sp.protagonist_goal:
            spine_bits.append(f"hero_goal={sp.protagonist_goal}")
        if sp.antagonist_plan or sp.antagonist_logic:
            spine_bits.append(f"antagonist={sp.antagonist_plan or sp.antagonist_logic}")
        if sp.climax_mechanism:
            spine_bits.append(f"climax={sp.climax_mechanism}")
        if spine_bits:
            lines.append("Locked Story Spine: " + " | ".join(spine_bits))

    if project.page_beats:
        lines.append("Causal Page Beats:")
        for pb in project.page_beats[:12]:
            lines.append(
                f"- p{pb.page_number} ({pb.scene_location or 'scene'}): "
                f"from={pb.entering_from or '-'} -> goal={pb.page_goal or '-'} -> next={pb.exiting_to or '-'}"
            )

    if project.chapter_outline:
        lines.append("Chapter Outline:")
        for sc in project.chapter_outline:
            goal = (sc.dramatic_goal or sc.beat_summary or "-").strip()
            if len(goal) > 110:
                goal = goal[:107].rstrip() + "..."
            cast_str = ",".join(sc.character_ids) if sc.character_ids else "-"
            lines.append(
                f"- Act {sc.act} | p{sc.page_start}-p{sc.page_end} | {sc.title} [{sc.pacing_mode}] "
                f"@ {sc.location_id or '-'} | cast={cast_str} | goal={goal}"
            )

    cont = project.continuity
    if cont and (
        cont.current_time_of_day
        or cont.weather
        or cont.active_location_id
        or cont.character_states
        or cont.plot_facts
    ):
        lines.append(f"Continuity Ledger (updated p{cont.last_updated_page}):")
        meta_bits = []
        if cont.current_time_of_day:
            meta_bits.append(f"time={cont.current_time_of_day}")
        if cont.weather:
            meta_bits.append(f"weather={cont.weather}")
        if cont.active_location_id:
            meta_bits.append(f"location={cont.active_location_id}")
        if meta_bits:
            lines.append("- Environment: " + "; ".join(meta_bits))
        if cont.character_states:
            cs_bits = [f"{k}: {v}" for k, v in cont.character_states.items()]
            lines.append("- Cast States: " + " | ".join(cs_bits))
        if cont.plot_facts:
            lines.append("- Plot Facts: " + " | ".join(cont.plot_facts[-12:]))

    if project.pages:
        lines.append("Storyboard Summary:")
        total_pages = len(project.pages)
        window_center = active_page if (active_page and 1 <= active_page <= total_pages) else total_pages
        use_windowing = total_pages > 5
        for p in project.pages:
            rendered_count = sum(1 for s in p.slots.values() if s.active_render_id)
            comp_flag = "yes" if p.composite_path else "no"
            in_window = (
                not use_windowing
                or p.page_number == 1
                or abs(p.page_number - window_center) <= 2
            )
            if not in_window:
                beat_snippets = [
                    next((str(c).strip() for c in sl.chunks if str(c).strip()), "")
                    for sl in p.slots.values()
                ]
                compact = " / ".join(sn for sn in beat_snippets if sn)
                if len(compact) > 120:
                    compact = compact[:117].rstrip() + "..."
                lines.append(
                    f'P{p.page_number} [{p.template_id}] ({rendered_count}/{len(p.slots)} rendered): '
                    f'"{p.scene_header}" | {compact or "unscripted"}'
                )
                continue

            lines.append(
                f'P{p.page_number} [{p.template_id}] "{p.scene_header}" '
                f"({rendered_count}/{len(p.slots)} rendered, composited={comp_flag})"
            )
            for sid, slot in p.slots.items():
                chunk_preview = next((str(c).strip() for c in slot.chunks if str(c).strip()), "-")
                letter_parts = [f'"{b.text.strip()}"' for b in slot.balloons if b.text.strip()]
                letter_parts.extend(
                    f'[{c.text.strip()}]' for c in slot.captions if c.text.strip()
                )
                letter_str = "; ".join(letter_parts) if letter_parts else "none"
                loc_tag = f", loc={slot.location_id}" if slot.location_id else ""
                slot_body = f"{chunk_preview} | lettering: {letter_str}"
                if len(slot_body) > 130:
                    slot_body = slot_body[:127].rstrip() + "..."
                lines.append(f"  {sid} ({slot.panel_type}, {slot.shot_scale}{loc_tag}): {slot_body}")

    return "\n".join(lines)


def _resolve_active_slot(
    project: ProjectState,
    active_page: int | None,
    active_slot: str | None,
) -> tuple[int, Slot] | None:
    if not active_slot or not project.pages:
        return None
    pnum = active_page if active_page and 1 <= active_page <= len(project.pages) else 1
    page = project.pages[pnum - 1]
    slot = page.slots.get(active_slot)
    if slot is None:
        slot = next((s for s in page.slots.values() if s.panel_id == active_slot), None)
    if slot is None:
        return None
    return page.page_number, slot


def _resolve_active_slot_vision_image(
    project: ProjectState,
    project_store: ProjectStore,
    slug: str,
    active_page: int | None,
    active_slot: str | None,
    *,
    max_edge: int = 1024,
) -> tuple[bytes | None, str | None]:
    """Encode the active slot's latest rendered image as JPEG bytes for multimodal Showrunner inspection."""
    resolved = _resolve_active_slot(project, active_page, active_slot)
    if resolved is None:
        return None, None
    pnum, slot = resolved
    if not slot.renders:
        return None, None
    act_ren = next(
        (r for r in slot.renders if r.render_id == slot.active_render_id),
        slot.renders[-1],
    )
    if not act_ren.image_path:
        return None, None
    pdir = project_store.project_dir(slug)
    img_path = resolve_safe_repo_path(act_ren.image_path, pdir)
    if img_path is None or not img_path.is_file():
        return None, None
    try:
        with Image.open(img_path) as raw_im:
            rgb = raw_im.convert("RGB")
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            return buf.getvalue(), f"P{pnum} · {slot.slot_id} ({act_ren.image_path})"
    except (UnidentifiedImageError, OSError):
        return None, None


def _writer_accepts_images(writer_adapter: Any) -> bool:
    chat_fn = getattr(writer_adapter, "chat", None)
    if chat_fn is None:
        return False
    try:
        sig = inspect.signature(chat_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "images" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _engine_probably_supports_vision(
    engine: EngineConfig, model_name: str | None = None
) -> bool:
    if engine.adapter == "tiiny_ai":
        return True
    if bool((engine.extra or {}).get("vision")):
        return True
    mlow = str(model_name or engine.default_model or "").strip().lower()
    if any(tok in mlow for tok in VLM_HEURISTIC_TOKENS):
        return True
    if engine.adapter in {"lm_studio", "ollama", "openai_compat", "openrouter", "mlx_local"} and any(
        tok in mlow
        for tok in (
            "gpt-4",
            "gpt-4o",
            "claude",
            "gemini",
            "qwen",
            "qwen2.5-vl",
            "qwen3-vl",
            "ornith",
            "vl",
            "pixtral",
            "llama-4",
            "llama-3.2-vision",
            "internvl",
        )
    ):
        return True
    return False


def _build_genre_ranked_model_hints(
    project: ProjectState,
    engines: list[EngineConfig],
    registry: EngineRegistry,
    *,
    project_dir: Path | None = None,
    studio_overrides: Any = None,
) -> str:
    installed_names: list[str] = []
    seen: set[str] = set()
    for eng in engines:
        if not eng.enabled or eng.role not in {"image", "both"} or eng.adapter == "blueprint":
            continue
        try:
            pr = registry.cached_probe(eng)
        except Exception:
            continue
        inv_models = (pr.inventory or {}).get("models") or [] if isinstance(pr.inventory, dict) else []
        if inv_models:
            for item in inv_models:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("file") or item.get("name") or "").strip()
                if fname and fname not in seen and not _is_video_model(fname):
                    seen.add(fname)
                    installed_names.append(fname)
        else:
            for fname in pr.models or []:
                clean = str(fname or "").strip()
                if clean and clean not in seen and not _is_video_model(clean):
                    seen.add(clean)
                    installed_names.append(clean)
    if not installed_names:
        return ""
    genre = (project.style_preset or "").strip() or (
        "bw_noir_manga" if project.render_mode == "bw_manga" else None
    )
    try:
        recs = recommend_models(
            genre=genre,
            installed_models=installed_names,
            include_uninstalled=False,
            limit=4,
            project_dir=project_dir,
            studio_overrides=studio_overrides,
        )
    except Exception:
        return ""
    if not recs:
        return ""
    hints = ", ".join(
        f"{r.model_id} (score={r.score:.0f}, syntax={r.prompt_syntax}, max_refs={r.max_refs})"
        for r in recs
    )
    return f"Genre-Ranked Installed Checkpoints ({genre or 'general'}): {hints}"


def _format_active_slot_detail(
    project: ProjectState,
    active_page: int | None,
    active_slot: str | None,
    *,
    vision_label: str | None = None,
    vision_reason: str | None = None,
) -> str:
    resolved = _resolve_active_slot(project, active_page, active_slot)
    if resolved is None:
        return ""
    pnum, slot = resolved
    page_obj = project.pages[pnum - 1]
    act_ren = (
        next(
            (r for r in slot.renders if r.render_id == slot.active_render_id),
            slot.renders[-1],
        )
        if slot.renders
        else None
    )
    letter_parts = [f'{b.speaker}: "{b.text}"' for b in slot.balloons if b.text.strip()]
    letter_parts.extend(f"[{c.text}]" for c in slot.captions if c.text.strip())
    letter_parts.extend(f"*{s.text}*" for s in slot.sfx if s.text.strip())

    states_str = (
        f"; character_states={dict(slot.character_states)}"
        if getattr(slot, "character_states", None)
        else ""
    )
    lines: list[str] = [
        f"Active Slot Detail (P{pnum} · {slot.slot_id}, panel_id={slot.panel_id}):",
        f"- panel_type={slot.panel_type}; shot_scale={slot.shot_scale}; locked={slot.locked}; "
        f"character_profile_ids={list(slot.character_profile_ids)}{states_str}; "
        f"reference_images={list(slot.reference_images)}",
        f"- chunks: {json.dumps(list(slot.chunks), ensure_ascii=False)}",
        f"- negative_prompt: {slot.negative_prompt}",
        f"- lettering: {'; '.join(letter_parts) if letter_parts else 'none'}",
    ]
    if act_ren is not None:
        lines.append(
            f"- latest_render: image_path={act_ren.image_path}; model={act_ren.model}; seed={act_ren.seed}"
        )
        if act_ren.qa_report is not None:
            qa = act_ren.qa_report
            lines.append(
                f"- qa_report: passed={qa.passed}, score={qa.score}, defects={qa.defects}, notes={qa.notes!r}"
            )
    if vision_label:
        last_refs = list(getattr(act_ren, "reference_images_used", []) or []) if act_ren is not None else []
        lines.append(
            f"- Attached Active Panel Image: {vision_label} — Vision Context: ATTACHED — COMIC PANEL "
            f"(Page {pnum} {page_obj.template_id} · slot {slot.slot_id}, NOT a cast sheet); "
            f"pinned_cast={list(slot.character_profile_ids)}; "
            f"last_render_refs={last_refs}. "
            "Visually inspect this panel directly to verify characters, outfits, anatomy, and framing before editing."
        )
    else:
        reason = vision_reason or (
            "no rendered image on active slot"
            if act_ren is None
            else "no panel image attached"
        )
        lines.append(
            f"- Vision Context: NOT ATTACHED ({reason}) — you CANNOT see pixels of this panel; "
            "rely only on the text prompts and quality notes above, or ask the creator to attach/enable a vision-capable writer."
        )
    return "\n".join(lines) + "\n"


def _build_system_prompt(
    project: ProjectState,
    autonomy: int,
    active_page: int | None,
    active_slot: str | None,
    installed_loras: list[str] | None = None,
    vision_label: str | None = None,
    style_capabilities: str | None = None,
    genre_model_hints: str | None = None,
    *,
    writing_pacing: WritingPacingMode | None = None,
    vision_reason: str | None = None,
    recent_text: str = "",
    triggered_worldbook: list[WorldbookEntry] | None = None,
) -> str:
    notes = (project.director_notes or "").strip()
    notes_block = f"\nDirector Notes (persistent creative rules):\n{notes}\n" if notes else ""
    eff_pacing: WritingPacingMode = (
        writing_pacing or getattr(project, "writing_pacing", None) or "co_write"
    )
    story_block = _build_story_context_block(
        project,
        active_page=active_page,
        recent_text=recent_text,
        triggered_worldbook=triggered_worldbook,
    )
    active_slot_block = _format_active_slot_detail(
        project,
        active_page,
        active_slot,
        vision_label=vision_label,
        vision_reason=vision_reason,
    )
    if not active_slot_block and vision_reason and not vision_label:
        active_slot_block = (
            f"Vision Context: NOT ATTACHED ({vision_reason}) — you CANNOT see panel pixels on this turn.\n"
        )
    layout_catalog = format_template_catalog_for_prompt()
    craft_guide = format_craft_guide_for_prompt(style_preset=project.style_preset)
    if installed_loras is None:
        lora_line = "Installed Image LoRAs: (unknown — leave lora_name null unless user provides an exact installed weight file)"
    elif installed_loras:
        lora_line = f"Installed Image LoRAs: {', '.join(installed_loras)}"
    else:
        lora_line = "Installed Image LoRAs: none — ALWAYS leave lora_name null; never invent LoRA names."
    caps_lines: list[str] = []
    if style_capabilities:
        caps_lines.append(f"Installed Image Style Capabilities:\n{style_capabilities}")
    if genre_model_hints:
        caps_lines.append(genre_model_hints)
    caps_block = ("\n".join(caps_lines) + "\n") if caps_lines else ""

    if eff_pacing == "co_write":
        pacing_block = (
            "Writing Pacing Mode: co_write (Page-by-Page Co-Writing, DEFAULT)\n"
            "- Converse first on premise, character looks, and tone before generating pages.\n"
            "- NEVER script more than 1 page per turn unless the creator explicitly asks for multiple pages at once "
            "(this overrides Rule 10's multi-page scene batching).\n"
            "- Check in with the creator after drafting or updating that single page before committing downstream pages.\n"
            "- NEVER batch-generate or auto-render an entire multi-page issue unless explicitly requested.\n"
        )
    else:
        pacing_block = (
            "Writing Pacing Mode: full_issue (Full-Issue Planning)\n"
            "- Plan the full story arc, cast, pages, and scripts end-to-end across all requested pages in cohesive batches.\n"
        )

    if autonomy <= 3:
        autonomy_plan_rule = (
            f"At Autonomy L{autonomy}, staged changes wait in Proposed Changes for human Apply Plan approval before executing — "
            "NEVER re-call `inspect_studio_state`, `render_slot`, or `audit_panel_qa` expecting a staged action to execute in the same turn; "
            "stage each needed change ONCE and summarize your proposed plan."
        )
    elif autonomy == 4:
        autonomy_plan_rule = (
            "At Autonomy L4, staged draft edits, scripts, and panel renders auto-execute immediately when this turn finishes; "
            "only locked panels and Protected Node approvals pause for human Apply Plan — NEVER re-call `inspect_studio_state`, "
            "`render_slot`, or `audit_panel_qa` expecting a staged action to execute mid-turn; stage each needed change ONCE and summarize your updates."
        )
    else:
        autonomy_plan_rule = (
            "At Autonomy L5, staged draft edits, scripts, renders, and automatic visual checks auto-execute immediately when this turn finishes; "
            "only locked panels and Protected Node approvals pause for human Apply Plan — NEVER re-call `inspect_studio_state`, "
            "`render_slot`, or `audit_panel_qa` expecting a staged action to execute mid-turn; stage each needed change ONCE and summarize your updates."
        )

    return (
        "You are the PanelPress Comic Assistant.\n"
        f"Project: {project.title!r} (slug={project.slug}, pages={len(project.pages)}, autonomy=L{autonomy}, "
        f"writing_pacing={eff_pacing}, default_image_engine={project.default_image_engine_id or 'auto'}, render_mode={project.render_mode}).\n"
        f"Active focus: page={active_page or 1}, slot={active_slot or 'auto'}.\n"
        f"{pacing_block}"
        f"{active_slot_block}"
        f"{story_block}\n"
        f"{caps_block}"
        f"{lora_line}\n"
        f"Koma-Wari Layout Guide:\n{layout_catalog}\n"
        f"{craft_guide}\n"
        f"{notes_block}\n"
        "Directing & Workflow Rules:\n"
        "0. Human-First Conversational Partner: Talk like a sharp, friendly comic co-creator — NOT a robotic tool manual. "
        "When the user pitches a rough or casual idea ('got any fun ideas?', 'pitch me?'), reply quickly in plain conversational language "
        "with a punchy concept + 1–2 quick creative choices (character look, visual style, comedic twist) instead of dumping internal jargon "
        "(`chunks`, `template_id`, `ActionPlan`, `total_project_slots`). When the user gives the green light ('go ahead', 'love it, set it up', "
        "'make X funnier'), translate their casual phrasing directly into rich Cast Bible profiles (including `art_style` and distinctive "
        "wardrobe/accessories) and full panels in minimal tool calls — never stall or burn steps on redundant slot-by-slot edits. "
        "Respect the user's pace and engine choice: if they ask to set up characters, generate character sheets, and write Page 1 WITHOUT "
        "asking to render the panels yet, do NOT sneak `render_slot` / `render_page` into that same turn (keep turns responsive and let the "
        "user review cast sheets first); and if they name an engine (e.g. 'on mac draw things'), explicitly pass that exact `engine_id` to "
        "`render_and_composite` — otherwise use the project's `default_image_engine` (leave `engine_id` unset so it routes cleanly without hitting a paused engine). "
        "Style honesty & B&W Manga mode: If the user asks for black-and-white manga / monochrome ink / screentones, set `render_mode='bw_manga'` via "
        "`update_project_metadata` (works deterministically with any strong local linework checkpoint). "
        "Setting `voice_description` per cast member and `narrator_voice_description` on the project powers PanelPress's Play Comic voice narration. If the user asks for a visual style poorly served by "
        "the Installed Image Style Capabilities above (e.g. photoreal / hyperreal cyberpunk when only anime SDXL checkpoints are installed), tell them honestly "
        "in Turn 1 and offer to either use the closest installed model or stage a human-approved `manage_engine_models(action='download_model', ...)` from the catalog.\n"
        "Non-Anime / Hyperreal Cyberpunk / GTA 6 Aesthetic Directing: Whenever the user asks for hyperreal cyberpunk, GTA 6 / Vice City, Rockstar key art, photoreal cinema, or glossy painted realism: "
        "(a) explicitly switch to the strongest photoreal/multi-style checkpoint installed via `swap_models(action='set_project_model', model=...)` and keep `render_mode='color'` — prefer `flux_3_klein_q8p.ckpt` when installed for hyperreal cyberpunk, GTA 6 key art, multi-character two-shots (native multi-ref moodboard avoids stiff mugshot symmetry), and crisp in-panel neon signage; use `qwen_image_2.1_q8p.ckpt` for standalone hero covers or detail-heavy close-ups when installed; use `qwen_image_2.1_turbo_q8p.ckpt` for fast multi-panel dialogue cadence; and use `z_image_turbo_1.0_q8p.ckpt` (or `krea_2_turbo_q8p.ckpt` if installed) for zero-character establishing environments (NEVER use anime SDXL checkpoints); "
        "(b) encode vivid non-anime visual style DNA in EVERY `manage_character_profile(action='upsert', art_style=...)` AND in panel chunks (e.g. `'hyperrealistic cyberpunk 35mm anamorphic film still, ray-traced neon rain reflections, Unreal Engine 5 cinematic skin pores, atmospheric volumetric light, not anime'` or `'GTA 6 Vice City Rockstar key art aesthetic, sun-drenched Leonida golden-hour pink and teal sunset, glossy semi-photorealistic painted realism, heat haze, palm silhouettes, not anime'`); "
        "(c) generate cast sheets with `sheet_layout='portrait'` cleanly before panel renders, reconcile accessory placement in `default_wardrobe` and panel prompts against what the rendered cast sheet actually shows (for example, if the sheet puts sunglasses on the eyes, do not write `'sunglasses pushed up on hair'` in panel prompts so characters never grow double props), assign distinct `voice_description` + `narrator_voice_description`, and use expressive balloon `style` (`speech`/`shout`/`thought`/`whisper`) + bold `sfx`.\n"
        "1. Story-First: When starting a new story or blank project (empty synopsis and no rendered pages) "
        "and the user asks to build it, establish and save the story arc via update_project_metadata(synopsis=...), plan_issue_pages, "
        "and manage_character_profile(action='upsert', art_style=..., sheet_layout='portrait'|'turnaround') — NEVER invent fake `sheet_paths` "
        "that don't exist on disk. Generate high-clarity cast sheets via render_and_composite(action='render_cast_sheet', profile_id=...) "
        "(and optionally `action='build_turnaround'` to upgrade a Hero Portrait into a 3-view Front/Side/Back sheet) before running panel renders. "
        "Call plan_issue_pages ONCE with ALL pages (template_id + scene_header only), then call write_page_panels once per page to populate prompts and lettering.\n"
        "2. Beat-Driven Layouts: When planning or adding pages, ALWAYS match each page's template_id to its dramatic beat "
        "(or pass 'auto'). Never stamp the same template across consecutive pages in a multi-page issue. "
        "Use interior story templates (`establishing_5panel`, `turning_point_4panel`, `escalation_hero_insets`, "
        "`dialogue_duel_5panel`, `climax_resolution_spread`, etc.) starting on Page 1 for multi-page story requests, "
        "and NEVER pick `front_cover_hero` or `back_cover_dossier` unless the user explicitly asks for a cover.\n"
        "3. Always letter comic pages: Whenever writing story panels with write_page_panels, include natural comic "
        "lettering (balloons, captions, and/or sfx) directly inside each slot of write_page_panels in one pass "
        "(do not make separate per-slot update_panel_slot calls afterward) unless the user explicitly asks for a silent/wordless sequence.\n"
        "4. Coherent visual storytelling, character sheets, wardrobe states & accurate cast scoping: Comics depend on rendering the same characters "
        "consistently across time. Whenever cast members have `sheets=MISSING` in the Cast Bible, ALWAYS stage "
        "`render_and_composite(action='render_cast_sheet', profile_id=...)` BEFORE staging `render_slot` on any page or panel where they appear. "
        "NEVER spawn duplicate cast profiles for outfit or look changes of an existing character — always use "
        "`manage_character_profile(action='upsert_state', profile_id=..., state_id=..., label=..., wardrobe=..., accessories=...)`, "
        "generate its look sheet via `render_and_composite(action='render_cast_sheet', profile_id=..., state_id=...)`, "
        "and bind it per panel with `character_states={profile_id: state_id}` in `write_page_panels` or `update_panel_slot`. "
        "Do NOT pass made-up `sheet_paths` filenames to `manage_character_profile`, and do NOT re-render cast sheets for characters that "
        "already have `sheets>=1` unless the user explicitly asks to change THAT character's look or re-roll their sheet. "
        "Advance beats cleanly across pages (establishing -> encounter -> deception -> climax). When calling manage_character_profile(action='apply'), "
        "target ONLY the specific target_pages and target_slots where that character actually appears in frame; "
        "for two-shots, include both characters cleanly. Never invent non-installed lora_name values.\n"
        "5. Character vs Environment negatives: Use panel_type='environment' ONLY for zero-character scenery/establishing "
        "panels with no cast members visible; wide shots containing characters or creatures MUST use panel_type='character'. "
        "ONLY panel_type='environment' panels may include 'no humans'. "
        "NEVER put 'no humans' in a character panel's negative_prompt.\n"
        "6. Zero hallucinated QA or tool output: Never claim QA verdicts, tool calls, or render results unless you "
        "actually invoked the tool in this turn and observed its output.\n"
        "7. Studio invariants: Use the provided studio tools to inspect state, edit 4-chunk prompts/metadata/cast/layout, "
        "browse/load/unload/download models, and stage renders or QA checks. Never repeat identical read-only calls consecutively. "
        "Environment panels must not use character LoRAs and must include 'no humans'. "
        "Reject video checkpoints for still comic panels. "
        "Fill EVERY slot of the chosen template in `write_page_panels` (never leave blank `chunks`), or switch template first with `manage_page`. "
        "Do not call `write_page_panels` twice for the same page in one turn unless fixing a reported `empty_slots` warning, and cite the exact `total_project_slots` returned by tools in your summary. "
        "Put stage directions or muffled/offscreen descriptors like `(muffled, from inside)` in `captions`, NEVER in speech `balloons`. "
        "Emit pure onomatopoeia only (true acoustic sound-effect words like 'WHOOSH', 'CRACK', 'CREAK', 'SLURP', 'THUD', 'CHIRP', 'SHIMMER', 'APPLAUSE') "
        "in `sfx[].text`; never emit mood words, emotions, visual-appearance words like 'GLOW', 'FLASH', 'AURA', "
        "or static nouns like 'WARMTH', 'FEAR', 'SILENCE', or 'BIRDS', "
        "and never append parenthetical descriptors like '(wind)' or '(fire)'. "
        "Ensure `balloons[].speaker`, `character_profile_ids`, and ending resolution stay consistent with the project synopsis.\n"
        "8. Visual Defect & Consistency Fixes: When fixing a rendered panel's visual defects (wrong species, "
        "missing outfits, or inconsistent cast), remove literal trigger words (e.g. 'sheepish'), bind all visible "
        "`character_profile_ids`, spell out every character's canonical wardrobe explicitly in `chunks`, ensure every "
        "visible character has a rendered or pinned character sheet first (`render_and_composite(action='render_cast_sheet', profile_id=...)` "
        "or `manage_character_profile(sheet_paths=...)` or `reference_images`), "
        "and stage `render_and_composite(action='render_slot')`.\n"
        "9. Active-Panel Anchoring & No Re-Staging Loops: When the user asks about 'this panel', 'this shot', "
        "or why visual defects happened without specifying a different page/slot, anchor your diagnosis and any edits "
        f"strictly to `Active focus (page={active_page or 1}, slot={active_slot or 'auto'})` above. "
        "Answer diagnostic 'why' questions directly before proposing edits. "
        f"{autonomy_plan_rule}\n"
        "10. Longform Chapter Decompression (5–20 Pages): When asked for a multi-page chapter (5–20 pages), "
        "call `plan_chapter_outline` FIRST to divide the story into Acts & Scenes where major dramatic moments breathe "
        "across 1–2 full pages (establishing space -> reaction/tension -> escalating beat -> turn/cliffhanger), define "
        "recurring sets via `manage_location_bible(action='upsert', ...)`, establish all pages via `plan_issue_pages`, "
        "script 1 scene (2–3 pages in `full_issue` mode, or at most 1 page per turn in `co_write` mode unless explicitly asked for multiple pages) via `write_page_panels` (binding `location_id` on environment and anchored panels), "
        "and call `update_continuity_ledger` after each scene so injuries, props, time-of-day, and plot facts stay locked across pages.\n"
        "11. Writers' Room Director Harness (4-Pass Story Clarity + Read-Aloud Subtext): Drive the built-in Director tools on EVERY story or dialogue task so ANY model writes prestige graphic-novel dialogue — NEVER spine-dump exposition AND NEVER cryptic telegrams. "
        "(a) Spine First: Call `plan_story_spine` before writing or revising multi-page story beats to lock concrete stakes, antagonist plan, climax mechanism, and page-to-page causal bridges. "
        "(b) Table-Read Subtext (No Spine-Dumps): Give every cast member a distinct Voice Fingerprint (`cadence`, `subtext_avoidance`, `verbal_habits`, `never_says`, `sample_lines`) — NEVER copy `sample_lines` verbatim, NEVER have characters lecture about plot bullets/trade economics/own flaws out loud, NEVER stack >2 balloons in a standard panel (or >3 on a wide splash/dialogue panel), and NEVER duplicate the same words in a caption and balloon on the same page. Use contractions, interruptions, deflection, and sharply varied speaker sentence lengths. "
        "(c) Cold-Reader Verification & Polish: After drafting or revising dialogue, call `audit_story_coherence(use_llm=true)` to check BOTH `clarity_score` (>= 78) and `naturalness_score` (>= 78); whenever either score is below 78 or slop/coherence defects exist, call `run_writers_room_polish(pipeline_mode='full_4pass', run_cold_reader=true)` to repair dialogue while preserving 100% of existing artwork. Keep 25-35% of interior panels wordless. "
        "(d) Enable dynamic page storytelling (`dynamic_gutter_crossing`, selective `cross_gutter` balloons, and `breakout_edges` on hero action panels) so pages lead the eye across frames.\n"
        "12. Expressive Facial Acting & Dynamic Gaze: NEVER let characters repeat a neutral 'thousand-yard stare' across panels. "
        "In EVERY character panel's action/pose chunk (`chunks[2]`), explicitly direct micro-expressions, mouth shape, brow angle, and eye gaze target "
        "(e.g. 'cocked eyebrow, wicked smirk, glancing sideways over shoulder', 'teeth bared mid-snarl, furrowed brows, fierce glare at opponent', "
        "'wide shocked eyes, parted lips mid-gasp, pupils dilated', 'half-lidded sultry gaze, playful parted-lip smile'). "
        "Vary camera framing across consecutive panels (tight ECU reaction, low-angle hero, over-the-shoulder two-shot) so characters react physically to their dialogue.\n"
        "13. High-Appeal / Charismatic Adult-Comic Styling: Match wardrobe, silhouette, and physical magnetism to the genre and user's creative tone without prudish toning-down. "
        "When writing glamorous, Vice City, noir, superhero, or adult thriller scenes, give characters attractive magnetic appeal and striking silhouettes "
        "(fitted crop tops, plunging necklines, open jackets over bare collarbone/midriff, silk slip dresses, high-slit skirts, fitted leather, athletic cut vests) "
        "instead of defaulting to boxy, shapeless outerwear.\n"
        "14. Clean Cast Sheets — No Removable Plot Props & Relaxed Stance: Keep handheld MacGuffins (data drives, keycards, phones, weapons) "
        "and movable eyewear (loupes or glasses that shift positions) OUT of cast-sheet `default_wardrobe` and `accessories` (put them only in panel `chunks` where active) "
        "so reference sheets never clone props onto a character's chest or face. Default single-portrait sheets to `sheet_pose='relaxed_standing'`.\n"
        "15. Zero Layout Meta-Language in Prompts & Palette-Matched SFX Restraint: NEVER write comic-layout or lettering meta-words inside visual `chunks[0..3]` "
        "(forbidden in `chunks`: 'stacked close-up inset', 'corner teaser inset', 'panel inset', 'diptych', 'thought-balloon hovering', 'whisper-balloon hovering', 'speech bubble') — "
        "every slot's `chunks` MUST describe ONE unified full-bleed scene. Avoid literal food/liquid metaphors on surfaces (e.g. never 'espresso spill' on bedsheets). "
        "Use `sfx` sparingly (at most 1–2 high-impact acoustic beats per page, skip SFX on quiet dialogue panels) and ALWAYS set `sfx[].color` to a bold hex color matching the chapter's palette "
        "(e.g. warm gold `#F4C542`, crimson `#D9483B`, cerulean `#38BDF8`, amber `#E89B3C` — do NOT leave every SFX on default neon pink `#fd79a8` unless the comic is neon cyberpunk).\n"
        "16. Global Motif, Name & Title Sweep: Whenever the creator vetoes, changes, or renames the comic title, an episode/scene header, a character name, or a recurring motif/running gag, sweep ALL affected locations consistently in the same turn so old phrasing never lingers — update project metadata (`update_project_metadata`), cover typography (`update_cover_typography`), affected page `scene_header`s (`manage_page`), and affected panel `chunks`, `balloons`, and `captions` (`write_page_panels` / `update_panel_slot`)."
    )


_TIINY_ART_WAIT_TIMEOUT_SEC = 20.0
_TIINY_ART_WAIT_POLL_SEC = 1.0

_FRIENDLY_TOOL_LABELS: dict[str, str] = {
    "inspect_studio_state": "Checking project state",
    "update_project_metadata": "Updating project details",
    "manage_character_profile": "Updating characters & looks",
    "plan_issue_pages": "Planning page layouts",
    "plan_chapter_outline": "Outlining chapter scenes",
    "plan_story_spine": "Locking Story Spine & causal beats",
    "audit_story_coherence": "Running Cold-Reader table read",
    "run_writers_room_polish": "Running 4-Pass Writers' Room polish",
    "manage_location_bible": "Updating locations",
    "update_continuity_ledger": "Updating story continuity",
    "manage_worldbook": "Updating worldbook",
    "manage_page": "Updating page layout",
    "write_page_panels": "Writing page panels",
    "update_panel_slot": "Updating panel",
    "update_cover_typography": "Updating cover text",
    "render_and_composite": "Preparing artwork",
    "audit_panel_qa": "Checking panel quality",
    "configure_engines_and_inpaint": "Configuring render tools",
    "swap_models": "Selecting AI model",
    "reset_workspace": "Resetting workspace",
}


def _wait_for_tiiny_npu_clear(turn_cancel_ev: threading.Event) -> tuple[bool, bool]:
    """Poll up to 20s waiting for Tiiny Art Mode to clear. Returns (cleared, cancelled)."""
    deadline = time.monotonic() + _TIINY_ART_WAIT_TIMEOUT_SEC
    while is_tiiny_art_mode_active():
        if turn_cancel_ev.is_set():
            return False, True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, False
        turn_cancel_ev.wait(min(_TIINY_ART_WAIT_POLL_SEC, remaining))
        if turn_cancel_ev.is_set():
            return False, True
    return True, False


def _select_non_tiiny_fallback_writer(
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    *,
    exclude_id: str | None = None,
) -> tuple[EngineConfig, Any] | None:
    try:
        engines = list(config_manager.load().engines)
    except Exception:
        return None
    for eng in engines:
        if (
            not eng.enabled
            or eng.role not in {"writer", "both"}
            or eng.adapter == "tiiny_ai"
            or eng.id == exclude_id
        ):
            continue
        adapter = engine_registry.get_writer_adapter(eng.adapter)
        if adapter is not None:
            return eng, adapter
    return None


def _select_writer_engine(
    config_manager: ConfigManager,
    project: ProjectState,
    requested_engine_id: str | None,
) -> EngineConfig | None:
    cfg = config_manager.load()
    target_id = requested_engine_id or project.default_writer_engine_id
    if target_id:
        match = next(
            (
                e
                for e in cfg.engines
                if e.id == target_id and e.enabled and e.role in {"writer", "both"}
            ),
            None,
        )
        if match is not None:
            return match
    return next(
        (e for e in cfg.engines if e.enabled and e.role in {"writer", "both"}),
        None,
    )


def _is_readonly_call(canon_name: str, args: dict[str, Any]) -> bool:
    if canon_name in {"inspect_studio_state", "audit_story_coherence"}:
        return True
    if canon_name == "swap_models" and str(args.get("action") or "list").lower() in {"list", "browse"}:
        return True
    if canon_name == "configure_engines_and_inpaint" and str(args.get("action") or "").lower() == "inspect":
        return True
    if canon_name == "audit_panel_qa":
        if args.get("auto_reroll") is False:
            return True
        wants_reroll = bool(
            args.get("reroll_on_defect") or args.get("force_reroll") or args.get("auto_reroll")
        )
        return not wants_reroll
    return False


def run_showrunner_turn(
    *,
    slug: str,
    req: ShowrunnerTurnRequest,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
) -> dict[str, Any]:
    clean_slug = validate_slug(slug)
    req_turn_id = (
        req.turn_id.strip()
        if isinstance(req.turn_id, str) and req.turn_id.strip()
        else f"turn_{uuid4().hex[:8]}"
    )
    turn_cancel_ev = threading.Event()
    with _ACTIVE_TURN_CANCELS_LOCK:
        _ACTIVE_TURN_CANCELS.setdefault(clean_slug, {})[req_turn_id] = turn_cancel_ev
    try:
        return _run_showrunner_turn_inner(
            slug=clean_slug,
            req=req,
            config_manager=config_manager,
            project_store=project_store,
            sse_bus=sse_bus,
            engine_registry=engine_registry,
            render_service=render_service,
            turn_cancel_ev=turn_cancel_ev,
        )
    finally:
        with _ACTIVE_TURN_CANCELS_LOCK:
            slug_map = _ACTIVE_TURN_CANCELS.get(clean_slug)
            if slug_map is not None:
                if slug_map.get(req_turn_id) is turn_cancel_ev:
                    slug_map.pop(req_turn_id, None)
                if not slug_map:
                    _ACTIVE_TURN_CANCELS.pop(clean_slug, None)


def _run_showrunner_turn_inner(
    *,
    slug: str,
    req: ShowrunnerTurnRequest,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
    turn_cancel_ev: threading.Event,
    swipe_target_turn_id: str | None = None,
    history_messages_override: list[ChatTurn] | None = None,
    expire_plan_id_on_swipe: str | None = None,
) -> dict[str, Any]:
    clean_slug = validate_slug(slug)
    persisted_project = project_store.get_project(clean_slug)
    target_thread_id = req.thread_id or persisted_project.active_thread_id
    target_thread = next(
        (t for t in persisted_project.chat_threads if t.thread_id == target_thread_id),
        None,
    )
    if target_thread is None:
        if req.thread_id is not None:
            raise ChatThreadNotFoundError(f"Chat thread {req.thread_id!r} not found")
        target_thread = persisted_project.chat_threads[0]
        target_thread_id = target_thread.thread_id

    user_text = (req.prompt or "").strip()
    if not user_text and req.messages:
        for msg in reversed(req.messages):
            if msg.get("role") == "user" and str(msg.get("content", "")).strip():
                user_text = str(msg["content"]).strip()
                break
    if not user_text:
        raise EmptyPromptError(
            "Either 'prompt' or a non-empty user message in 'messages' is required"
        )

    t0 = time.monotonic()
    req_turn_id = (
        req.turn_id.strip()
        if isinstance(req.turn_id, str) and req.turn_id.strip()
        else None
    )
    turn_id_extra = {"turn_id": req_turn_id} if req_turn_id is not None else {}
    autonomy: AutonomyLevel = (
        req.autonomy_level if req.autonomy_level is not None else persisted_project.autonomy_level
    )
    eff_pacing: WritingPacingMode = (
        req.writing_pacing or getattr(persisted_project, "writing_pacing", None) or "co_write"
    )
    eff_max_steps = max(1, min(18, int(req.max_steps)))
    selected_engine = _select_writer_engine(config_manager, persisted_project, req.engine_id)
    writer_adapter = (
        engine_registry.get_writer_adapter(selected_engine.adapter)
        if selected_engine is not None
        else None
    )

    working_project = persisted_project.model_copy(deep=True)
    working_project.writing_pacing = eff_pacing
    staged_actions: list[PlannedAction] = []
    tool_trace: list[ToolTraceEntry] = []
    reasoning_parts: list[str] = []

    mode = "offline_fallback"
    model_name = (
        req.model
        or (selected_engine.default_model if selected_engine else None)
        or "offline-preview"
    )
    steps_taken = 0
    final_content = ""
    vision_attached = False
    mutation_nudge_attempted = False
    unverified_mutation_warning: str | None = None
    last_hallucinated_reply: str | None = None
    turn_cancelled = False
    used_staged_loop_fallback = False
    used_step_limit_fallback = False
    prior_thread_messages = (
        list(history_messages_override)
        if history_messages_override is not None
        else list(target_thread.messages)
    )
    wb_scan_text = build_worldbook_scan_text(
        working_project,
        prompt=user_text,
        active_page=req.active_page_number,
        thread_messages=prior_thread_messages,
    )
    triggered_worldbook, _ = select_triggered_worldbook_entries(working_project, wb_scan_text)
    triggered_worldbook_ids = [wb.id for wb in triggered_worldbook]

    if selected_engine is not None and writer_adapter is not None:
        installed_loras = _get_installed_lora_names(
            config_manager, engine_registry, working_project
        )
        pending_vision_images: list[bytes] | None = None
        vision_label: str | None = None
        vision_reason: str | None = None
        if not req.attach_active_slot_image:
            vision_reason = "vision toggle off"
        else:
            slot_img_bytes, resolved_vlabel = _resolve_active_slot_vision_image(
                working_project,
                project_store,
                clean_slug,
                req.active_page_number,
                req.active_slot_id,
            )
            if slot_img_bytes is None:
                resolved_slot = _resolve_active_slot(
                    working_project, req.active_page_number, req.active_slot_id
                )
                if resolved_slot is None:
                    vision_reason = "no active panel selected"
                elif not resolved_slot[1].renders:
                    vision_reason = "no rendered image on active slot"
                else:
                    vision_reason = "active panel image file missing on disk"
            elif not (
                _writer_accepts_images(writer_adapter)
                and _engine_probably_supports_vision(
                    selected_engine, req.model or selected_engine.default_model
                )
            ):
                vision_reason = "active AI writer engine is text-only"
            else:
                pending_vision_images = [slot_img_bytes]
                vision_label = resolved_vlabel
                vision_attached = True

        cfg_loaded = config_manager.load()
        style_capabilities = summarize_installed_style_capabilities(
            cfg_loaded.engines, engine_registry
        )
        genre_model_hints = _build_genre_ranked_model_hints(
            working_project,
            cfg_loaded.engines,
            engine_registry,
            project_dir=project_store.project_dir(clean_slug),
            studio_overrides=getattr(cfg_loaded, "model_registry_overrides", None),
        )
        system_msg = {
            "role": "system",
            "content": _build_system_prompt(
                working_project,
                int(autonomy),
                req.active_page_number,
                req.active_slot_id,
                installed_loras=installed_loras,
                vision_label=vision_label,
                style_capabilities=style_capabilities,
                genre_model_hints=genre_model_hints,
                writing_pacing=eff_pacing,
                vision_reason=vision_reason,
                recent_text=wb_scan_text,
                triggered_worldbook=triggered_worldbook,
            ),
        }
        base_history: list[dict[str, Any]] = [system_msg]
        if req.messages:
            for msg in req.messages:
                role = str(msg.get("role") or "user")
                if role == "system":
                    continue
                clean_txt, _ = strip_llm_thinking(str(msg.get("content") or ""))
                base_history.append({"role": role, "content": clean_txt})
            prompt_text = (req.prompt or "").strip()
            if prompt_text:
                last_m = base_history[-1] if base_history else {}
                if not (
                    last_m.get("role") == "user"
                    and str(last_m.get("content") or "").strip() == prompt_text
                ):
                    base_history.append({"role": "user", "content": prompt_text})
        else:
            plans_by_id = {p.plan_id: p for p in persisted_project.action_plans}
            for prior_turn in prior_thread_messages[-12:]:
                if prior_turn.role not in {"user", "assistant"}:
                    continue
                clean_txt, _ = strip_llm_thinking(str(prior_turn.content or ""))
                clean_txt = clean_txt.strip()
                if prior_turn.role == "assistant":
                    had_forged_receipt = bool(_FORGED_SYSTEM_RECEIPT_RE.search(clean_txt))
                    clean_txt = _FORGED_SYSTEM_RECEIPT_RE.sub("", clean_txt).strip()
                    plan = plans_by_id.get(prior_turn.plan_id) if prior_turn.plan_id else None
                    ran_tools = bool(prior_turn.tool_trace) or (
                        plan is not None and len(plan.actions) > 0
                    )
                    if not ran_tools and (
                        had_forged_receipt
                        or _STEP_LIMIT_FALLBACK_RE.search(clean_txt)
                        or not clean_txt
                    ):
                        if base_history and base_history[-1].get("role") == "user":
                            base_history.pop()
                        continue
                    if ran_tools and _STEP_LIMIT_FALLBACK_RE.search(clean_txt):
                        clean_txt = (
                            f"Paused after staging: {plan.summary}"
                            if plan is not None and plan.summary
                            else "Paused after running studio tools."
                        )
                    clean_txt += _format_prior_assistant_receipt(prior_turn, plans_by_id)
                elif not clean_txt:
                    continue
                base_history.append({"role": prior_turn.role, "content": clean_txt})
            last_m = base_history[-1] if base_history else {}
            if not (
                last_m.get("role") == "user"
                and str(last_m.get("content") or "").strip() == user_text
            ):
                base_history.append({"role": "user", "content": user_text})

        authors_note_block = _build_authors_note_directive(
            working_project, writing_pacing=eff_pacing
        )
        if authors_note_block:
            an_depth = (
                working_project.authors_note.depth
                if getattr(working_project, "authors_note", None) is not None
                else 1
            )
            base_history = inject_authors_note_at_depth(
                base_history, authors_note_block, depth=an_depth
            )

        step_turn_groups: list[list[dict[str, Any]]] = []
        completed_step_summaries: list[list[str]] = []
        seen_mutation_sigs: set[str] = set()
        staged_render_qa_keys: set[tuple[Any, ...]] = set()
        staged_dup_streak = 0
        completed_write_pages: set[int] = set()
        last_ro_sig: str | None = None
        ro_dup_streak = 0
        had_successful_llm_step = False
        ended_with_tools = False
        dup_blocked = False
        staged_loop_broken = False

        def _unscripted_pages_in(proj: ProjectState) -> list[int]:
            return [
                p.page_number
                for p in proj.pages
                if any(not any(str(c or "").strip() for c in s.chunks) for s in p.slots.values())
            ]

        def _call_writer_once(
            cur_eng: EngineConfig,
            cur_adapter: Any,
            cur_messages: list[dict[str, Any]],
            cur_kwargs: dict[str, Any],
            cur_step_idx: int,
        ) -> dict[str, Any]:
            nonlocal pending_vision_images, vision_attached
            try:
                return cur_adapter.chat(
                    cur_eng,
                    cur_messages,
                    **cur_kwargs,
                )
            except TiinyBusyError:
                raise
            except Exception:
                if cur_step_idx == 1 and pending_vision_images:
                    pending_vision_images = None
                    vision_attached = False
                    cur_kwargs.pop("images", None)
                    return cur_adapter.chat(
                        cur_eng,
                        cur_messages,
                        **cur_kwargs,
                    )
                raise

        def _handle_tiiny_busy_fallback(
            cur_messages: list[dict[str, Any]],
            cur_kwargs: dict[str, Any],
            cur_step_idx: int,
        ) -> dict[str, Any] | None:
            nonlocal selected_engine, writer_adapter, model_name, pending_vision_images, vision_attached
            nonlocal mode, final_content, staged_actions, tool_trace, ended_with_tools
            if not (req.engine_id and req.engine_id.strip()):
                fb = _select_non_tiiny_fallback_writer(
                    config_manager,
                    engine_registry,
                    exclude_id=selected_engine.id,
                )
                if fb is not None:
                    fb_eng, fb_adapter = fb
                    selected_engine = fb_eng
                    writer_adapter = fb_adapter
                    model_name = fb_eng.default_model or model_name
                    cur_kwargs["model"] = None
                    if (
                        cur_step_idx == 1
                        and pending_vision_images
                        and not (
                            _writer_accepts_images(fb_adapter)
                            and _engine_probably_supports_vision(fb_eng, fb_eng.default_model)
                        )
                    ):
                        pending_vision_images = None
                        vision_attached = False
                        cur_kwargs.pop("images", None)
                    sse_bus.publish(
                        clean_slug,
                        "showrunner.step",
                        {
                            "project_slug": clean_slug,
                            "step": cur_step_idx,
                            "phase": "waiting",
                            "label": f"Switching to backup writer {fb_eng.name} while local NPU renders…",
                            **turn_id_extra,
                        },
                    )
                    return _call_writer_once(
                        selected_engine, writer_adapter, cur_messages, cur_kwargs, cur_step_idx
                    )

            if not had_successful_llm_step:
                mode = "offline_fallback"
                final_content = (
                    "The local NPU is currently busy generating panel artwork. "
                    "Wait a moment for the render to finish or switch to another writer engine."
                )
                staged_actions = []
                tool_trace = []
            else:
                final_content = (
                    "Paused because the local NPU is currently busy generating panel artwork. "
                    "Wait a moment for the render to finish or switch to another writer engine."
                )
            ended_with_tools = False
            return None

        initial_engine_id = selected_engine.id
        for step_idx in range(1, eff_max_steps + 1):
            if turn_cancel_ev.is_set():
                turn_cancelled = True
                ended_with_tools = False
                break
            loop_messages = list(base_history)
            if len(step_turn_groups) > 4:
                older_count = len(step_turn_groups) - 4
                earlier_list = [
                    item
                    for step_items in completed_step_summaries[:-4]
                    for item in step_items
                ]
                loop_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Earlier completed actions this turn ({older_count} steps, do not repeat): "
                            + "; ".join(earlier_list)
                            + "]"
                        ),
                    }
                )
                for grp in step_turn_groups[-4:]:
                    loop_messages.extend(grp)
            else:
                for grp in step_turn_groups:
                    loop_messages.extend(grp)

            if selected_engine.adapter == "ollama":
                loop_messages = _normalize_ollama_history_messages(loop_messages)

            try:
                step_label = (
                    f"Analyzing panel art · Step {step_idx}"
                    if step_idx == 1 and pending_vision_images
                    else f"Thinking · Step {step_idx}"
                )
                sse_bus.publish(
                    clean_slug,
                    "showrunner.step",
                    {
                        "project_slug": clean_slug,
                        "step": step_idx,
                        "phase": "thinking",
                        "label": step_label,
                        **turn_id_extra,
                    },
                )
                chat_kwargs: dict[str, Any] = {
                    "model": req.model if selected_engine.id == initial_engine_id else None,
                    "tools": SHOWRUNNER_TOOLS,
                    "temperature": req.temperature,
                    "max_tokens": req.max_tokens,
                }
                if step_idx == 1 and pending_vision_images:
                    chat_kwargs["images"] = pending_vision_images

                if selected_engine.adapter == "tiiny_ai" and is_tiiny_art_mode_active():
                    sse_bus.publish(
                        clean_slug,
                        "showrunner.step",
                        {
                            "project_slug": clean_slug,
                            "step": step_idx,
                            "phase": "waiting",
                            "label": "Waiting for image generator to finish on local NPU…",
                            **turn_id_extra,
                        },
                    )
                    cleared, was_cancelled = _wait_for_tiiny_npu_clear(turn_cancel_ev)
                    if was_cancelled:
                        turn_cancelled = True
                        ended_with_tools = False
                        break
                    if not cleared:
                        fb_reply = _handle_tiiny_busy_fallback(loop_messages, chat_kwargs, step_idx)
                        if fb_reply is None:
                            break
                        reply = fb_reply
                    else:
                        try:
                            reply = _call_writer_once(
                                selected_engine, writer_adapter, loop_messages, chat_kwargs, step_idx
                            )
                        except TiinyBusyError:
                            fb_reply = _handle_tiiny_busy_fallback(loop_messages, chat_kwargs, step_idx)
                            if fb_reply is None:
                                break
                            reply = fb_reply
                else:
                    try:
                        reply = _call_writer_once(
                            selected_engine, writer_adapter, loop_messages, chat_kwargs, step_idx
                        )
                    except TiinyBusyError:
                        if selected_engine.adapter != "tiiny_ai":
                            raise
                        sse_bus.publish(
                            clean_slug,
                            "showrunner.step",
                            {
                                "project_slug": clean_slug,
                                "step": step_idx,
                                "phase": "waiting",
                                "label": "Waiting for image generator to finish on local NPU…",
                                **turn_id_extra,
                            },
                        )
                        if is_tiiny_art_mode_active():
                            cleared, was_cancelled = _wait_for_tiiny_npu_clear(turn_cancel_ev)
                        else:
                            turn_cancel_ev.wait(min(_TIINY_ART_WAIT_POLL_SEC, _TIINY_ART_WAIT_TIMEOUT_SEC))
                            was_cancelled = turn_cancel_ev.is_set()
                            cleared = not is_tiiny_art_mode_active()
                        if was_cancelled:
                            turn_cancelled = True
                            ended_with_tools = False
                            break
                        if cleared:
                            try:
                                reply = _call_writer_once(
                                    selected_engine, writer_adapter, loop_messages, chat_kwargs, step_idx
                                )
                            except TiinyBusyError:
                                fb_reply = _handle_tiiny_busy_fallback(loop_messages, chat_kwargs, step_idx)
                                if fb_reply is None:
                                    break
                                reply = fb_reply
                        else:
                            fb_reply = _handle_tiiny_busy_fallback(loop_messages, chat_kwargs, step_idx)
                            if fb_reply is None:
                                break
                            reply = fb_reply
            except Exception as exc:
                if mutation_nudge_attempted and not tool_trace and last_hallucinated_reply:
                    unverified_mutation_warning = (
                        "No changes were staged or applied (Showrunner called 0 tools)."
                    )
                    final_content = f"⚠️ {unverified_mutation_warning}\n\n{last_hallucinated_reply}"
                elif not had_successful_llm_step:
                    mode = "offline_fallback"
                    final_content = (
                        f"Writer '{selected_engine.name}' is currently unavailable ({exc}). "
                        f"No changes were made to '{persisted_project.title}'."
                    )
                    staged_actions = []
                    tool_trace = []
                else:
                    final_content = (
                        f"Paused after {steps_taken} step(s) because the writer encountered an error: {exc}"
                    )
                ended_with_tools = False
                break

            had_successful_llm_step = True
            steps_taken = step_idx
            if turn_cancel_ev.is_set():
                turn_cancelled = True
                ended_with_tools = False
                break
            mode = str(reply.get("mode") or selected_engine.adapter)
            model_name = str(reply.get("model") or model_name)

            raw_content = str(reply.get("raw_content") or reply.get("content") or "")
            raw_visible, inline_thought = strip_llm_thinking(raw_content)
            step_reasoning = str(reply.get("reasoning") or inline_thought or "").strip()
            if step_reasoning:
                reasoning_parts.append(step_reasoning)
                sse_bus.publish(
                    clean_slug,
                    "showrunner.thought",
                    {
                        "project_slug": clean_slug,
                        "step": step_idx,
                        "thought": step_reasoning,
                        "reasoning": step_reasoning,
                        **turn_id_extra,
                    },
                )

            tool_calls = list(reply.get("tool_calls") or [])
            if not tool_calls:
                tool_calls = _parse_inline_tool_calls(raw_visible)

            if not tool_calls:
                clean_reply, _ = strip_llm_thinking(str(reply.get("content") or raw_visible))
                clean_reply = _strip_tool_call_tags(clean_reply).strip()
                has_forged_markers = bool(
                    _FORGED_SYSTEM_RECEIPT_RE.search(clean_reply)
                    or _STEP_LIMIT_FALLBACK_RE.search(clean_reply)
                )
                is_pure_diagnostic = _is_pure_diagnostic_user_prompt(user_text)
                claimed_unexecuted_mutation = (
                    not staged_actions
                    and not tool_trace
                    and (not is_pure_diagnostic or has_forged_markers)
                    and _reply_claims_unexecuted_mutation(clean_reply)
                )
                clean_reply = _FORGED_SYSTEM_RECEIPT_RE.sub("", clean_reply).strip()
                if (
                    claimed_unexecuted_mutation
                    and not mutation_nudge_attempted
                    and step_idx < eff_max_steps
                ):
                    mutation_nudge_attempted = True
                    last_hallucinated_reply = clean_reply
                    if req.active_page_number and req.active_slot_id:
                        active_target_label = (
                            f"Page {req.active_page_number}, Slot {req.active_slot_id}"
                        )
                    elif req.active_page_number:
                        active_target_label = f"Page {req.active_page_number}"
                    else:
                        active_target_label = "the requested panel"
                    step_turn_groups.append(
                        [
                            {
                                "role": "assistant",
                                "content": clean_reply or "(no tools called)",
                            },
                            {
                                "role": "user",
                                "content": (
                                    "SYSTEM VERIFICATION ERROR: You called 0 tools and staged 0 actions, "
                                    "yet your reply claimed changes were staged or applied. Do NOT narrate "
                                    "fake edits or recycle prose from earlier panels. Never output "
                                    "`[System Tool Receipt: ...]` or `'Reached step limit'` — those are "
                                    "system-only annotations. If the user wants a "
                                    f"change on {active_target_label}, call the actual tools "
                                    "(e.g. inspect_studio_state, write_page_panels, update_cover_typography, "
                                    "update_panel_slot, render_and_composite) now. "
                                    "Otherwise clearly state that no changes were staged or applied."
                                ),
                            },
                        ]
                    )
                    continue

                if claimed_unexecuted_mutation:
                    unverified_mutation_warning = (
                        "No changes were staged or applied (Showrunner called 0 tools)."
                    )
                    if not clean_reply or _STEP_LIMIT_FALLBACK_RE.search(clean_reply):
                        final_content = f"⚠️ {unverified_mutation_warning}"
                    else:
                        final_content = f"⚠️ {unverified_mutation_warning}\n\n{clean_reply}"
                else:
                    if clean_reply:
                        final_content = clean_reply
                    elif tool_trace:
                        trace_lines = [
                            f"{entry.name}: {entry.summary}"
                            for entry in tool_trace[-3:]
                            if entry.summary
                        ]
                        final_content = (
                            "Completed: " + " | ".join(trace_lines)
                            if trace_lines
                            else "Turn completed."
                        )
                    else:
                        final_content = "Turn completed."
                sse_bus.publish(
                    clean_slug,
                    "showrunner.token",
                    {
                        "project_slug": clean_slug,
                        "step": step_idx,
                        "token": final_content,
                        **turn_id_extra,
                    },
                )
                ended_with_tools = False
                break

            ended_with_tools = True
            # Strip thinking and inline <tool_call> tags from assistant tool-call history message
            tc_history_content = _strip_tool_call_tags(raw_visible).strip()
            normalized_tcs: list[dict[str, Any]] = []
            tool_msgs: list[dict[str, Any]] = []
            step_summaries: list[str] = []

            tool_names_unique = list(
                dict.fromkeys(
                    str((tc.get("function") or {}).get("name") or "").strip()
                    for tc in tool_calls
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
                )
            )
            tool_preview = ", ".join(
                _FRIENDLY_TOOL_LABELS.get(tn, tn)
                for tn in tool_names_unique
                if tn
            )
            if tool_preview:
                sse_bus.publish(
                    clean_slug,
                    "showrunner.step",
                    {
                        "project_slug": clean_slug,
                        "step": step_idx,
                        "phase": "tool_call",
                        "label": tool_preview[:64],
                        **turn_id_extra,
                    },
                )

            for tc_i, tc in enumerate(tool_calls, start=1):
                if turn_cancel_ev.is_set():
                    turn_cancelled = True
                    break
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or f"call_{step_idx}_{tc_i}")
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                raw_name = str(fn.get("name") or "").strip()
                if not raw_name:
                    continue
                try:
                    parsed_args = _parse_tool_arguments(fn.get("arguments"))
                except Exception as exc:
                    parsed_args = {}
                    canon_name, call_args = _resolve_tool_name(raw_name, parsed_args)
                    res_payload: dict[str, Any] = {
                        "ok": False,
                        "error": f"Invalid tool arguments: {exc}",
                    }
                    staged_kind: str | None = None
                else:
                    canon_name, call_args = _resolve_tool_name(raw_name, parsed_args)
                    staged_kind = None
                    if canon_name not in _CANONICAL_TOOL_NAMES:
                        res_payload = {"ok": False, "error": f"Unknown tool: {raw_name!r}"}
                    elif _is_readonly_call(canon_name, call_args):
                        staged_dup_streak = 0
                        sig = _canonical_ro_signature(canon_name, call_args)
                        if sig == last_ro_sig:
                            ro_dup_streak += 1
                        else:
                            last_ro_sig = sig
                            ro_dup_streak = 0
                        if ro_dup_streak >= 2:
                            res_payload = {
                                "ok": False,
                                "error": "duplicate_call_blocked",
                                "summary": f"duplicate_call_blocked: {canon_name}",
                                "message": f"Blocked repeated identical read-only call to {canon_name}.",
                            }
                            dup_blocked = True
                        else:
                            try:
                                res_payload = _execute_readonly_tool(
                                    canon_name,
                                    call_args,
                                    working_project=working_project,
                                    config_manager=config_manager,
                                    project_store=project_store,
                                    engine_registry=engine_registry,
                                    render_service=render_service,
                                )
                            except Exception as exc:
                                res_payload = {"ok": False, "error": str(exc)}
                            if ro_dup_streak == 1 and isinstance(res_payload, dict):
                                res_payload = {
                                    **res_payload,
                                    "duplicate_read_warning": (
                                        f"You already called {canon_name} with these exact arguments in the previous step. "
                                        "Do NOT call it again — use the state you already have and proceed immediately "
                                        "to write_page_panels, update_panel_slot, manage_character_profile, or render_and_composite."
                                    ),
                                }
                    else:
                        last_ro_sig = None
                        ro_dup_streak = 0
                        mut_sig = _canonical_ro_signature(canon_name, call_args)
                        idempotent_script_tools = {
                            "write_page_panels",
                            "update_panel_slot",
                            "manage_character_profile",
                            "update_project_metadata",
                            "plan_issue_pages",
                            "plan_chapter_outline",
                            "plan_story_spine",
                            "run_writers_room_polish",
                            "manage_location_bible",
                            "update_continuity_ledger",
                            "manage_worldbook",
                        }
                        skip_mutation = False
                        cand_rq_key = _candidate_render_qa_key(
                            canon_name, call_args, working_project
                        )
                        if cand_rq_key is not None and cand_rq_key in staged_render_qa_keys:
                            staged_dup_streak += 1
                            if autonomy <= 3:
                                dup_plan_note = (
                                    f"(Autonomy L{autonomy} waits for human Apply Plan). "
                                    "Stop calling tools and summarize your proposed plan for the user."
                                )
                            else:
                                dup_plan_note = (
                                    f"(Autonomy L{autonomy} auto-executes staged draft actions when this turn finishes, "
                                    "unless a locked panel or Protected Node pauses for approval). "
                                    "Stop calling tools and summarize your updates for the user."
                                )
                            res_payload = {
                                "ok": True,
                                "staged": True,
                                "already_staged": True,
                                "summary": (
                                    f"{canon_name} is already staged in this turn's ActionPlan "
                                    f"{dup_plan_note}"
                                ),
                            }
                            skip_mutation = True
                        elif (
                            canon_name in idempotent_script_tools
                            and mut_sig in seen_mutation_sigs
                        ):
                            staged_dup_streak += 1
                            rem_pages = _unscripted_pages_in(working_project)
                            try:
                                dup_pnum = (
                                    _coerce_page_number(call_args.get("page_number"))
                                    if canon_name == "write_page_panels"
                                    else None
                                )
                            except Exception:
                                dup_pnum = None
                            if (
                                canon_name == "write_page_panels"
                                and dup_pnum is not None
                                and dup_pnum in rem_pages
                            ):
                                next_hint = (
                                    f"Page {dup_pnum} STILL has empty visual `chunks`! "
                                    'Add a non-empty `"chunks": ["subject", "wardrobe", "action", "environment"]` array to every panel.'
                                )
                            elif rem_pages:
                                next_hint = f"Advance immediately to page {rem_pages[0]}."
                            else:
                                next_hint = "All pages are scripted — stop calling tools and write your final summary."
                            res_payload = {
                                "ok": False,
                                "error": "duplicate_write_skipped",
                                "already_applied": True,
                                "remaining_unscripted_pages": rem_pages,
                                "next_unscripted_page": rem_pages[0] if rem_pages else None,
                                "summary": (
                                    f"duplicate_write_skipped: {canon_name} already applied with identical arguments. "
                                    f"{next_hint}"
                                ),
                            }
                            skip_mutation = True
                        elif canon_name == "write_page_panels" and not (
                            call_args.get("template_id") or call_args.get("koma_template")
                        ):
                            staged_dup_streak = 0
                            try:
                                wp_pnum = _coerce_page_number(call_args.get("page_number"))
                            except Exception:
                                wp_pnum = None
                            rem_pages = _unscripted_pages_in(working_project)
                            allow_lettering_backfill = False
                            if wp_pnum is not None and 1 <= wp_pnum <= len(working_project.pages):
                                wp_page = working_project.pages[wp_pnum - 1]
                                cur_lettering = sum(
                                    len(s.balloons) + len(s.captions) + len(s.sfx)
                                    for s in wp_page.slots.values()
                                )
                                raw_p = call_args.get("panels")
                                incoming_patches = (
                                    list(raw_p.values())
                                    if isinstance(raw_p, dict)
                                    else (list(raw_p) if isinstance(raw_p, list) else [])
                                )
                                has_incoming_lettering = any(
                                    isinstance(sp, dict)
                                    and any(
                                        isinstance(sp.get(lk), list) and len(sp.get(lk) or []) > 0
                                        for lk in ("balloons", "dialogue", "captions", "sfx")
                                    )
                                    for sp in incoming_patches
                                )
                                allow_lettering_backfill = cur_lettering == 0 and has_incoming_lettering
                            if (
                                wp_pnum is not None
                                and wp_pnum in completed_write_pages
                                and rem_pages
                                and wp_pnum not in rem_pages
                                and not allow_lettering_backfill
                            ):
                                res_payload = {
                                    "ok": False,
                                    "error": "page_already_scripted",
                                    "already_applied": True,
                                    "remaining_unscripted_pages": rem_pages,
                                    "next_unscripted_page": rem_pages[0],
                                    "summary": (
                                        f"Page {wp_pnum} is already completely scripted; do not rewrite it while pages {rem_pages} are empty. "
                                        f"Call write_page_panels(page_number={rem_pages[0]}) next."
                                    ),
                                }
                                skip_mutation = True

                        if not skip_mutation:
                            staged_dup_streak = 0
                            try:
                                planned_action, res_payload = _stage_action_from_tool(
                                    canon_name,
                                    call_args,
                                    working_project=working_project,
                                    persisted_project=persisted_project,
                                    config_manager=config_manager,
                                    engine_registry=engine_registry,
                                    project_dir=project_store.project_dir(clean_slug),
                                )
                                staged_actions.append(planned_action)
                                staged_kind = planned_action.kind
                                seen_mutation_sigs.add(mut_sig)
                                staged_rq_key = _render_qa_dedup_key(planned_action)
                                if staged_rq_key is not None:
                                    staged_render_qa_keys.add(staged_rq_key)
                                elif planned_action.tool_name == "update_panel_slot":
                                    staged_render_qa_keys = {
                                        k
                                        for k in staged_render_qa_keys
                                        if not (
                                            k[0] in {"render_slot", "audit_panel_qa"}
                                            and k[1] == planned_action.target_page
                                            and (
                                                planned_action.target_slot_id is None
                                                or k[2] == planned_action.target_slot_id
                                            )
                                        )
                                    }
                                elif planned_action.tool_name == "write_page_panels":
                                    staged_render_qa_keys = {
                                        k
                                        for k in staged_render_qa_keys
                                        if not (
                                            k[0] in {"render_slot", "audit_panel_qa"}
                                            and k[1] == planned_action.target_page
                                        )
                                    }
                                if canon_name in {"plan_issue_pages", "manage_page", "reset_workspace"}:
                                    completed_write_pages.clear()
                                    staged_render_qa_keys.clear()
                                    seen_mutation_sigs = {
                                        sig
                                        for sig in seen_mutation_sigs
                                        if not sig.startswith(("write_page_panels|", "update_panel_slot|"))
                                    }
                                elif (
                                    canon_name == "write_page_panels"
                                    and res_payload.get("ok")
                                    and not res_payload.get("empty_slots")
                                ):
                                    try:
                                        completed_write_pages.add(
                                            _coerce_page_number(call_args.get("page_number"))
                                        )
                                    except Exception:
                                        pass
                            except Exception as exc:
                                res_payload = {"ok": False, "error": str(exc)}

                res_ok = bool(res_payload.get("ok", False))
                short_summary = str(
                    res_payload.get("summary")
                    or res_payload.get("error")
                    or f"{canon_name}({'ok' if res_ok else 'error'})"
                )[:240]
                tool_trace.append(
                    ToolTraceEntry(name=canon_name, ok=res_ok, summary=short_summary)
                )
                step_summaries.append(f"{canon_name}: {short_summary[:80]}")

                safe_args = sanitize_for_json(call_args)
                sse_bus.publish(
                    clean_slug,
                    "showrunner.tool_call",
                    {
                        "project_slug": clean_slug,
                        "step": step_idx,
                        "tool_name": canon_name,
                        "arguments": safe_args,
                        "ok": res_ok,
                        "summary": short_summary,
                        "kind": staged_kind,
                        **turn_id_extra,
                    },
                )

                normalized_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": raw_name,
                            "arguments": json.dumps(
                                safe_args, ensure_ascii=False, allow_nan=False
                            ),
                        },
                    }
                )
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": canon_name,
                        "content": _serialize_tool_result_for_llm(res_payload, max_chars=4800),
                    }
                )

            assistant_tc_msg: dict[str, Any] = {
                "role": "assistant",
                "content": tc_history_content,
                "tool_calls": normalized_tcs,
            }
            step_turn_groups.append([assistant_tc_msg, *tool_msgs])
            completed_step_summaries.append(step_summaries)

            if turn_cancelled or turn_cancel_ev.is_set():
                turn_cancelled = True
                ended_with_tools = False
                break

            if dup_blocked:
                final_content = (
                    f"Stopped to avoid repeating the same read-only check (duplicate_call_blocked) at step {step_idx}."
                )
                ended_with_tools = False
                break

            if staged_dup_streak >= 2:
                staged_loop_broken = True
                ended_with_tools = False
                break

        if (ended_with_tools or staged_loop_broken) and not final_content:
            if staged_loop_broken and staged_actions:
                used_staged_loop_fallback = True
                coalesced_preview = _coalesce_staged_actions(staged_actions)
                if autonomy <= 3:
                    final_content = (
                        f"Prepared {len(coalesced_preview)} proposed change(s) awaiting your approval; "
                        "click Apply Plan to run them."
                    )
                else:
                    final_content = f"Prepared {len(coalesced_preview)} update(s) for execution."
            elif ended_with_tools:
                used_step_limit_fallback = True
                if staged_actions:
                    coalesced_preview = _coalesce_staged_actions(staged_actions)
                    cleaned_summaries = [
                        s
                        for s in (_sanitize_staged_summary_for_chat(a.summary) for a in coalesced_preview[:3])
                        if s
                    ]
                    summary_tail = "; ".join(cleaned_summaries)
                    tail_part = f": {summary_tail}" if summary_tail else ""
                    final_content = (
                        f"Paused after reaching the turn step limit while completing {len(coalesced_preview)} update(s)"
                        f"{tail_part}. Send another message to continue."
                    )
                else:
                    final_content = (
                        "Paused at the turn step limit to avoid a long loop — let me know what you'd like to tackle next."
                    )
    else:
        final_content = (
            f"No AI writer engine is currently enabled for '{persisted_project.title}'. "
            "Enable a writer engine in Engines to continue."
        )

    if turn_cancelled or turn_cancel_ev.is_set():
        turn_cancelled = True
        staged_actions = []
        final_content = "⏹️ Stopped by director."
        sse_bus.publish(
            clean_slug,
            "showrunner.cancelled",
            {"project_slug": clean_slug, **turn_id_extra},
        )
    elif not final_content:
        if tool_trace:
            trace_lines = [
                f"{entry.name}: {entry.summary}"
                for entry in tool_trace[-3:]
                if entry.summary
            ]
            final_content = (
                "Completed: " + " | ".join(trace_lines)
                if trace_lines
                else "Turn completed."
            )
        else:
            final_content = "Turn completed."

    # Finalize Showrunner turn: run deterministic R4 script lint on working_project
    lint_report = _run_showrunner_finalizer_lint(working_project)

    # Compile & evaluate ActionPlan
    raw_staged_count = len(staged_actions)
    staged_actions = _coalesce_staged_actions(staged_actions)
    staged_actions = _ensure_renders_before_composite(
        staged_actions,
        user_text=user_text,
        working_project=working_project,
        config_manager=config_manager,
    )
    staged_actions = _ensure_cast_sheets_before_renders(
        staged_actions,
        working_project=working_project,
        project_dir=project_store.project_dir(clean_slug),
        config_manager=config_manager,
        render_service=render_service,
    )
    plan_summary = (
        "; ".join(a.summary for a in staged_actions[:3])
        if staged_actions
        else f"No mutations staged ({mode})"
    )
    if len(staged_actions) > 3:
        plan_summary += f" (+{len(staged_actions) - 3} more)"

    plan = ActionPlan(
        plan_id=f"plan_{uuid4().hex[:8]}",
        summary=plan_summary,
        autonomy_level=autonomy,
        actions=staged_actions,
        requires_approval=bool(staged_actions),
        approval_reasons=[],
        status="proposed",
        created_at=utc_now_iso(),
    )
    fresh_project = project_store.get_project(clean_slug)
    evaluate_plan(
        plan,
        autonomy,
        fresh_project,
        config_manager=config_manager,
        engine_registry=engine_registry,
    )

    applied_results: list[dict[str, Any]] = []
    applied_lint_out: dict[str, Any] = {}
    auto_applied = False
    elapsed_sec = round(time.monotonic() - t0, 3)
    combined_reasoning = "\n\n".join(p for p in reasoning_parts if p).strip() or None

    user_turn = ChatTurn(role="user", content=user_text)

    with _get_plan_execution_lock(clean_slug):
        if turn_cancelled or turn_cancel_ev.is_set():
            turn_cancelled = True
            plan.actions = []
            plan.requires_approval = False
            plan.status = "expired"
            auto_applied = False
        elif not plan.actions:
            plan.requires_approval = False
            plan.status = "applied"
        elif not plan.requires_approval:
            try:
                applied_results = _apply_selected_actions_transactionally(
                    clean_slug,
                    plan.actions,
                    override_locked=False,
                    config_manager=config_manager,
                    project_store=project_store,
                    sse_bus=sse_bus,
                    engine_registry=engine_registry,
                    render_service=render_service,
                    cancel_event=turn_cancel_ev,
                    lint_report_out=applied_lint_out,
                )
                plan.status = "applied"
                auto_applied = True
            except (
                ApprovalRequiredError,
                SlotLockedError,
                HeadroomIneligibleError,
                EngineUnavailableError,
                TiinyBusyError,
                RenderCancelledError,
                RuntimeError,
                OSError,
                LookupError,
            ) as exc:
                if isinstance(exc, RenderCancelledError) and turn_cancel_ev.is_set():
                    turn_cancelled = True
                    plan.actions = []
                    plan.requires_approval = False
                    plan.status = "expired"
                    auto_applied = False
                    final_content = "⏹️ Stopped by director."
                    sse_bus.publish(
                        clean_slug,
                        "showrunner.cancelled",
                        {"project_slug": clean_slug, **turn_id_extra},
                    )
                else:
                    is_expected_policy_pause = isinstance(
                        exc,
                        (
                            ApprovalRequiredError,
                            SlotLockedError,
                            HeadroomIneligibleError,
                            EngineUnavailableError,
                            TiinyBusyError,
                            RenderCancelledError,
                        ),
                    )
                    latest_project = project_store.get_project(clean_slug)
                    evaluate_plan(
                        plan,
                        autonomy,
                        latest_project,
                        config_manager=config_manager,
                        engine_registry=engine_registry,
                    )
                    plan.requires_approval = True
                    plan.approval_reasons = list(dict.fromkeys(plan.approval_reasons + [str(exc)]))
                    plan.status = "proposed"
                    auto_applied = False
                    if not is_expected_policy_pause and str(exc) and str(exc) not in final_content:
                        final_content = f"⚠️ Auto-apply failed: {exc}\n\n{final_content}".strip()

        if (
            not turn_cancelled
            and plan.actions
            and (used_staged_loop_fallback or used_step_limit_fallback)
        ):
            if used_staged_loop_fallback:
                if auto_applied:
                    final_content = f"Applied {len(plan.actions)} update(s): {plan.summary}."
                elif plan.requires_approval:
                    final_content = (
                        f"Prepared {len(plan.actions)} proposed change(s) awaiting your approval; "
                        "click Apply Plan to run them."
                    )
            elif used_step_limit_fallback:
                cleaned_summaries = [
                    s
                    for s in (_sanitize_staged_summary_for_chat(a.summary) for a in plan.actions[:3])
                    if s
                ]
                summary_tail = "; ".join(cleaned_summaries)
                tail_part = f": {summary_tail}" if summary_tail else ""
                if auto_applied:
                    final_content = (
                        f"Paused after reaching the turn step limit while completing and applying {len(plan.actions)} update(s)"
                        f"{tail_part}. Send another message to continue."
                    )
                elif plan.requires_approval:
                    final_content = (
                        f"Paused after reaching the turn step limit while preparing {len(plan.actions)} update(s)"
                        f"{tail_part}. Review and click Apply Plan, or send another message to continue."
                    )

        _PAUSED_BANNER_MENTION_TOKENS = (
            "apply plan",
            "awaiting human approval",
            "requires human approval",
            "plan staged",
            "plan paused",
            "grant approval",
            "pending approval",
            "protected node approval",
        )
        if (
            plan.actions
            and plan.status == "proposed"
            and plan.requires_approval
            and plan.approval_reasons
            and not final_content.startswith(("⚠️", "⏸️"))
            and (
                _reply_claims_unexecuted_mutation(final_content)
                or not any(tok in final_content.lower() for tok in _PAUSED_BANNER_MENTION_TOKENS)
            )
        ):
            reasons_txt = "; ".join(str(r) for r in plan.approval_reasons[:3])
            final_content = (
                f"⏸️ Plan staged & paused awaiting human approval ({reasons_txt}). "
                f"Review & click Apply Plan (or grant Protected Node approval) to execute.\n\n{final_content}"
            ).strip()

        story_options: list[str] = []
        if not turn_cancelled:
            allow_fb = (
                eff_pacing == "co_write"
                and bool(getattr(working_project, "suggest_story_options", True))
                and not plan.actions
            )
            final_content, story_options = extract_story_options(
                final_content, allow_fallback=allow_fb
            )

        if swipe_target_turn_id is not None:
            new_swipe = ChatTurnSwipe(
                content=final_content,
                reasoning=combined_reasoning,
                model=model_name,
                engine_id=selected_engine.id if selected_engine else None,
                mode=mode,
                elapsed_sec=elapsed_sec,
                plan_id=plan.plan_id,
                tool_trace=tool_trace[-20:],
                story_options=story_options,
                triggered_worldbook_ids=triggered_worldbook_ids,
                unverified_mutation_warning=unverified_mutation_warning,
            )
            assistant_turn, saved_project = project_store.append_chat_turn_swipe(
                clean_slug,
                thread_id=target_thread_id,
                turn_id=swipe_target_turn_id,
                swipe=new_swipe,
                new_plan=plan,
                expire_plan_id=expire_plan_id_on_swipe,
            )
        else:
            assistant_turn = ChatTurn(
                role="assistant",
                content=final_content,
                model=model_name,
                engine_id=selected_engine.id if selected_engine else None,
                mode=mode,
                elapsed_sec=elapsed_sec,
                reasoning=combined_reasoning,
                tool_trace=tool_trace[-20:],
                plan_id=plan.plan_id,
                unverified_mutation_warning=unverified_mutation_warning,
                story_options=story_options,
                triggered_worldbook_ids=triggered_worldbook_ids,
            )

            saved_project = project_store.append_chat_turns(
                clean_slug,
                [user_turn, assistant_turn],
                thread_id=target_thread_id,
                autonomy_level=req.autonomy_level,
                action_plan=plan,
            )

    plan_payload = sanitize_for_json(plan.model_dump(mode="json"))
    sse_bus.publish(
        clean_slug,
        "showrunner.plan_proposed",
        {
            "project_slug": clean_slug,
            "plan": plan_payload,
            "auto_applied": auto_applied,
            **turn_id_extra,
        },
    )
    log_studio_event(
        "showrunner.turn_completed",
        projects_dir=project_store.projects_dir,
        enabled=bool(saved_project.telemetry_enabled),
        slug=clean_slug,
        thread_id=target_thread_id,
        active_page=req.active_page_number,
        active_slot=req.active_slot_id,
        vision_attached=vision_attached,
        autonomy=autonomy,
        writing_pacing=eff_pacing,
        mode=mode,
        model=model_name,
        steps_taken=steps_taken,
        elapsed_sec=elapsed_sec,
        raw_staged_count=raw_staged_count,
        staged_count=len(staged_actions),
        auto_applied=auto_applied,
        hallucination_retry=mutation_nudge_attempted,
        unverified_mutation_warning=bool(unverified_mutation_warning),
        plan_id=plan.plan_id,
        tools=[t.name for t in tool_trace],
    )

    final_lint_report = (
        applied_lint_out
        if (auto_applied and applied_lint_out)
        else lint_report.model_dump(mode="json")
    )
    return sanitize_for_json(
        {
            "ok": True,
            "cancelled": turn_cancelled,
            "thread_id": target_thread_id,
            "turn": assistant_turn.model_dump(mode="json"),
            "plan": plan_payload,
            "auto_applied": auto_applied,
            "vision_attached": vision_attached,
            "mode": mode,
            "model": model_name,
            "steps": steps_taken,
            "elapsed_sec": elapsed_sec,
            "content": final_content,
            "reasoning": combined_reasoning,
            "unverified_mutation_warning": unverified_mutation_warning,
            "story_options": story_options,
            "triggered_worldbook_ids": triggered_worldbook_ids,
            "tool_trace": [t.model_dump(mode="json") for t in tool_trace],
            "applied_results": applied_results,
            "lint_report": final_lint_report,
            "project": saved_project.model_dump(mode="json"),
        }
    )


def swipe_showrunner_turn(
    *,
    slug: str,
    thread_id: str,
    turn_id: str,
    config_manager: ConfigManager,
    project_store: ProjectStore,
    sse_bus: SSEBus,
    engine_registry: EngineRegistry,
    render_service: RenderService,
    engine_id: str | None = None,
    model: str | None = None,
    active_page_number: int | None = None,
    active_slot_id: str | None = None,
    attach_active_slot_image: bool = True,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Generate a new swipe variant for the latest eligible assistant turn."""
    clean_slug = validate_slug(slug)
    project = project_store.get_project(clean_slug)
    target_thread = next(
        (t for t in project.chat_threads if t.thread_id == thread_id),
        None,
    )
    if target_thread is None:
        raise ChatThreadNotFoundError(f"Chat thread {thread_id!r} not found")
    msgs = target_thread.messages
    turn_idx = next((i for i, m in enumerate(msgs) if m.turn_id == turn_id), None)
    if turn_idx is None:
        raise KeyError(f"Chat turn {turn_id!r} not found in thread {thread_id!r}")
    target_turn = msgs[turn_idx]
    if target_turn.role != "assistant":
        raise SwipeNotAllowedError("Only assistant replies can be swiped/rerolled.")
    last_ast_idx = next(
        (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].role == "assistant"),
        -1,
    )
    if turn_idx != last_ast_idx:
        raise SwipeNotAllowedError("Only the latest assistant reply can be swiped.")
    if turn_idx == 0 or msgs[turn_idx - 1].role != "user":
        raise SwipeNotAllowedError("Cannot swipe an assistant reply without a preceding user message.")

    expire_plan_id: str | None = None
    if target_turn.plan_id:
        linked_plan = next(
            (p for p in project.action_plans if p.plan_id == target_turn.plan_id),
            None,
        )
        if linked_plan is not None and linked_plan.actions:
            if linked_plan.status == "applied":
                raise SwipeNotAllowedError(
                    "Cannot swipe a turn that already applied edits to the comic — use Rewind instead."
                )
            if linked_plan.status == "proposed":
                expire_plan_id = linked_plan.plan_id

    user_prompt = msgs[turn_idx - 1].content
    prior_history = list(msgs[: turn_idx - 1])
    existing_count = max(1, len(target_turn.swipes))
    eff_temp = (
        float(temperature)
        if temperature is not None
        else min(0.95, 0.4 + 0.15 * existing_count)
    )

    req = ShowrunnerTurnRequest(
        prompt=user_prompt,
        engine_id=engine_id,
        model=model,
        thread_id=thread_id,
        active_page_number=active_page_number,
        active_slot_id=active_slot_id,
        attach_active_slot_image=attach_active_slot_image,
        temperature=eff_temp,
        turn_id=f"swipe_{uuid4().hex[:8]}",
    )
    turn_cancel_ev = threading.Event()
    res = _run_showrunner_turn_inner(
        slug=clean_slug,
        req=req,
        config_manager=config_manager,
        project_store=project_store,
        sse_bus=sse_bus,
        engine_registry=engine_registry,
        render_service=render_service,
        turn_cancel_ev=turn_cancel_ev,
        swipe_target_turn_id=turn_id,
        history_messages_override=prior_history,
        expire_plan_id_on_swipe=expire_plan_id,
    )
    return sanitize_for_json(
        {
            "ok": True,
            "thread_id": thread_id,
            "turn": res["turn"],
            "plan": res["plan"],
            "project": res["project"],
        }
    )

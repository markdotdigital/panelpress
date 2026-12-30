"""Pydantic v2 domain, config, and API request/response schemas (schema_version=1)."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from panelpress.templates_meta import KOMA_TEMPLATES, resolve_template_id

SCHEMA_VERSION: Literal[1] = 1

UNIVERSAL_NEGATIVE = (
    "worst quality, low quality, worst detail, sketch, simple background, "
    "transparent background, bad anatomy, bad hands, deformed fingers, extra fingers, "
    "missing fingers, fused fingers, mutated hands, watermark, text, signature"
)

KomaTemplateId = Literal[
    "establishing_5panel",
    "turning_point_4panel",
    "escalation_hero_insets",
    "climax_resolution_spread",
    "chapter_cover_splash",
    "dialogue_duel_5panel",
    "domino_contagion_insets",
    "harem_ensemble_spread",
    "front_cover_hero",
    "back_cover_dossier",
    "widescreen_3tier_cinema",
    "splash_hero_2beat",
    "asymmetric_6panel_grid",
    "vertical_drop_3panel",
    "silent_decompression_4panel",
    "inset_bleed_reveal_3panel",
    "full_bleed_splash_1panel",
    "manga_4koma_strip",
    "diagonal_shonen_clash_5panel",
    "cinematic_9panel_grid",
    "l_shape_anchor_4panel",
    "panorama_and_beats_5panel",
    "dual_parallel_split_6panel",
    "spotlight_center_5panel",
    "manga_action_slash_4panel",
    "character_spotlight_3panel",
    "dramatic_reveal_triptych_3panel",
    "kinetic_shatter_6panel",
    "golden_spiral_5panel",
    "cinematic_flashback_4panel",
    "cinema_anamorphic_4tier",
    "radial_impact_5panel",
]

PanelType = Literal["character", "environment"]
RenderMode = Literal["color", "bw_manga"]
ReadingDirection = Literal["ltr", "rtl"]
BalloonStyle = Literal["speech", "thought", "shout", "whisper"]
SfxStyle = Literal["auto", "impact_burst", "kinetic_slant", "whisper_float", "neon_glow", "noir_ink"]
CastSheetLayout = Literal["auto", "portrait", "square", "turnaround"]
CastSheetPosePreset = Literal["a_pose", "relaxed_standing", "dynamic"]
ShotScale = Literal[
    "wide_shot",
    "medium_shot",
    "medium_close_up",
    "close_up",
    "extreme_close_up",
]
SlotApprovalState = Literal["draft", "approved"]
ApprovalScope = Literal["none", "panel", "batch", "window"]
AutonomyLevel = Literal[1, 2, 3, 4, 5]
WritingPacingMode = Literal["co_write", "full_issue"]

EngineRole = Literal["image", "writer", "both", "tts"]
AdapterType = Literal[
    "blueprint",
    "draw_things_grpc",
    "comfyui",
    "tiiny_ai",
    "openai_image",
    "runpod_serverless",
    "fal_ai",
    "gemini_image",
    "lm_studio",
    "ollama",
    "openai_compat",
    "openrouter",
    "mlx_local",
    "kokoro_tts",
    "qwen3_tts",
    "openai_tts",
    "elevenlabs_tts",
    "gemini_tts",
]
EngineStatus = Literal["online", "degraded", "offline", "approval_needed", "wedged", "unknown"]

ActionKind = Literal[
    "edit_metadata",
    "edit_cast",
    "edit_text_prompt",
    "edit_layout",
    "render_empty_or_draft",
    "reroll_render",
    "batch_multi_page",
    "vlm_auto_reroll",
    "manage_engine_model",
]
ActionPlanStatus = Literal["proposed", "approved", "applied", "rejected", "expired"]

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?$")
_HEX_RRGGBB_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
_ENGINE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_RENDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SLOT_ID_RE = re.compile(r"^s[1-9]$")

_SHOT_SCALE_ALIASES = {
    "wide": "wide_shot",
    "medium": "medium_shot",
    "mcu": "medium_close_up",
    "closeup": "close_up",
    "close": "close_up",
    "ecu": "extreme_close_up",
}


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _validate_norm_point(v: Any) -> tuple[float, float]:
    if not isinstance(v, (tuple, list)) or len(v) != 2:
        raise ValueError("Normalized point must be a 2-element [x, y] sequence")
    x, y = float(v[0]), float(v[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Normalized point coordinates must be finite")
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("Normalized point coordinates must be in [0.0, 1.0]")
    return (round(x, 4), round(y, 4))


def _validate_norm_rect(v: Any) -> tuple[float, float, float, float]:
    if not isinstance(v, (tuple, list)) or len(v) != 4:
        raise ValueError("Normalized rect must be a 4-element [x0, y0, x1, y1] sequence")
    x0, y0, x1, y1 = float(v[0]), float(v[1]), float(v[2]), float(v[3])
    if not all(math.isfinite(val) for val in (x0, y0, x1, y1)):
        raise ValueError("Normalized rect coordinates must be finite")
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("Normalized rect must satisfy 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0")
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def validate_region_box(raw: Any, *, label: str = "region_box") -> list[float]:
    """Validate a normalized inpaint box [x0, y0, x1, y1] (0 <= x0 < x1 <= 1, 0 <= y0 < y1 <= 1).

    Single source of truth shared by the REST ``InpaintRequest.region`` validator and the MCP
    ``region_box`` argument. Strict: exactly four real, finite, non-bool numbers.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"{label} must be an array of exactly 4 numbers [x0, y0, x1, y1]")
    vals: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{label} values must be finite numbers")
        vals.append(float(v))
    x0, y0, x1, y1 = vals
    if not all(0.0 <= v <= 1.0 for v in vals):
        raise ValueError(
            f"{label} values must be normalized to 0..1 of the active render (got {vals})"
        )
    if not (x0 < x1 and y0 < y1):
        raise ValueError(
            f"{label} must satisfy x0 < x1 and y0 < y1 (got x0={x0}, x1={x1}, y0={y0}, y1={y1})"
        )
    return vals


def _validate_hex_color(v: str) -> str:
    if not isinstance(v, str) or not _HEX_COLOR_RE.fullmatch(v.strip()):
        raise ValueError(f"Invalid hex color: {v!r}")
    return v.strip()


def _validate_rrggbb_color(v: str) -> str:
    if not isinstance(v, str) or not _HEX_RRGGBB_RE.fullmatch(v.strip()):
        raise ValueError(f"Invalid #RRGGBB hex color: {v!r}")
    return v.strip()


def _validate_64px_dim(v: int) -> int:
    iv = int(v)
    if iv < 64 or iv % 64 != 0:
        raise ValueError(f"Dimension must be >= 64 and divisible by 64, got {iv}")
    return iv


# ---------------------------------------------------------------------------
# Lettering Models
# ---------------------------------------------------------------------------


class Balloon(BaseModel):
    id: str = Field(default_factory=lambda: f"bal_{uuid4().hex[:8]}", min_length=1)
    speaker: str = "Character"
    text: str = Field(min_length=1)
    style: BalloonStyle = "speech"
    position: str = "auto"
    coords: tuple[float, float, float, float] | None = None
    lock_coords: bool = False
    tail_target: tuple[float, float] | None = None
    linked_to: str | None = None
    cross_gutter: bool = False

    @field_validator("linked_to", mode="before")
    @classmethod
    def _clean_linked_to(cls, v: Any) -> str | None:
        s = str(v or "").strip()
        return s or None

    @field_validator("style", mode="before")
    @classmethod
    def _clean_style(cls, v: Any) -> str:
        low = str(v or "speech").strip().lower()
        return low if low in {"speech", "thought", "shout", "whisper"} else "speech"

    @field_validator("speaker", mode="before")
    @classmethod
    def _clean_speaker(cls, v: Any) -> str:
        s = str(v or "Character").strip()
        return s or "Character"

    @field_validator("coords")
    @classmethod
    def _check_coords(cls, v: Any) -> tuple[float, float, float, float] | None:
        if v is None:
            return None
        return _validate_norm_rect(v)

    @field_validator("tail_target")
    @classmethod
    def _check_tail(cls, v: Any) -> tuple[float, float] | None:
        if v is None:
            return None
        return _validate_norm_point(v)

    @model_validator(mode="after")
    def _pin_when_coords_supplied(self) -> Balloon:
        # The compositor only honors coords when lock_coords is truthy. Supplying coords
        # without saying anything about lock_coords means "put it here": auto-pin. An explicit
        # lock_coords (True or False), including persisted JSON, is left untouched.
        if self.coords is not None and "lock_coords" not in self.model_fields_set:
            self.lock_coords = True
        return self


class Caption(BaseModel):
    id: str = Field(default_factory=lambda: f"cap_{uuid4().hex[:8]}", min_length=1)
    text: str = Field(min_length=1)
    position: str = "auto"
    coords: tuple[float, float, float, float] | None = None
    lock_coords: bool = False
    cross_gutter: bool = False

    @field_validator("coords")
    @classmethod
    def _check_coords(cls, v: Any) -> tuple[float, float, float, float] | None:
        if v is None:
            return None
        return _validate_norm_rect(v)

    @model_validator(mode="after")
    def _pin_when_coords_supplied(self) -> Caption:
        if self.coords is not None and "lock_coords" not in self.model_fields_set:
            self.lock_coords = True
        return self


class SfxItem(BaseModel):
    id: str = Field(default_factory=lambda: f"sfx_{uuid4().hex[:8]}", min_length=1)
    text: str = Field(min_length=1)
    position: str = "auto"
    coords: tuple[float, float] | None = None
    color: str = "#fd79a8"
    outline_color: str = "#10131a"
    angle: float | None = Field(default=None, ge=-45.0, le=45.0)
    sfx_style: SfxStyle = "auto"
    scale: float = Field(default=1.0, ge=0.5, le=2.0)
    curve: float = Field(default=0.0, ge=-1.0, le=1.0)
    cross_gutter: bool = False

    @field_validator("curve", mode="before")
    @classmethod
    def _clean_curve(cls, v: Any) -> float:
        if v is None or v == "":
            return 0.0
        return float(v)

    @field_validator("coords")
    @classmethod
    def _check_coords(cls, v: Any) -> tuple[float, float] | None:
        if v is None:
            return None
        return _validate_norm_point(v)

    @field_validator("color", "outline_color")
    @classmethod
    def _check_colors(cls, v: str) -> str:
        return _validate_hex_color(v)

    @field_validator("sfx_style", mode="before")
    @classmethod
    def _clean_sfx_style(cls, v: Any) -> str:
        low = str(v or "auto").strip().lower()
        valid = {"auto", "impact_burst", "kinetic_slant", "whisper_float", "neon_glow", "noir_ink"}
        return low if low in valid else "auto"


# ---------------------------------------------------------------------------
# QA, Render, Slot, Cover, Snapshot, Page, Cast, Chat & Project Models
# ---------------------------------------------------------------------------


class VlmQaReport(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    passed: bool = Field(default=True, alias="pass")
    score: int = Field(default=92, ge=0, le=100)
    vlm_mode: str = "deterministic_local"
    vlm_model: str | None = None
    vlm_warning: str | None = None
    finger_anatomy_ok: bool = True
    facial_coherence_ok: bool = True
    prompt_adherence_ok: bool = True
    identity_match_ok: bool = True
    width: int = Field(default=512, ge=64)
    height: int = Field(default=512, ge=64)
    latent_aligned_64px: bool = True
    mean_luma: float = 0.0
    std_luma: float = 0.0
    edge_energy: float = 0.0
    face_bbox: tuple[float, float, float, float] | None = None
    eye_band_bbox: tuple[float, float, float, float] | None = None
    all_face_bboxes: list[tuple[float, float, float, float]] = Field(default_factory=list)
    all_eye_band_bboxes: list[tuple[float, float, float, float]] = Field(default_factory=list)
    speaker_face_bboxes: dict[str, tuple[float, float, float, float]] = Field(default_factory=dict)
    tail_target: tuple[float, float] | None = None
    face_detection_method: str | None = None
    face_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    recommended_crop_center: tuple[float, float] = (0.5, 0.35)
    ocr_baked_text_detected: bool = False
    ocr_detected_texts: list[str] = Field(default_factory=list)
    ocr_boxes: list[tuple[float, float, float, float]] = Field(default_factory=list)
    ocr_model: str | None = None
    defects: list[str] = Field(default_factory=list)
    reroll_recommended: bool = False
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("face_bbox", "eye_band_bbox")
    @classmethod
    def _check_opt_rect(cls, v: Any) -> tuple[float, float, float, float] | None:
        if v is None:
            return None
        return _validate_norm_rect(v)

    @field_validator("all_face_bboxes", "all_eye_band_bboxes", "ocr_boxes")
    @classmethod
    def _check_rect_list(cls, v: list[Any]) -> list[tuple[float, float, float, float]]:
        return [_validate_norm_rect(item) for item in v]

    @field_validator("speaker_face_bboxes")
    @classmethod
    def _check_speaker_rect_map(
        cls, v: dict[str, Any]
    ) -> dict[str, tuple[float, float, float, float]]:
        out: dict[str, tuple[float, float, float, float]] = {}
        for k, raw_rect in (v or {}).items():
            clean_k = str(k or "").strip()
            if clean_k:
                out[clean_k] = _validate_norm_rect(raw_rect)
        return out

    @field_validator("tail_target")
    @classmethod
    def _check_opt_point(cls, v: Any) -> tuple[float, float] | None:
        if v is None:
            return None
        return _validate_norm_point(v)

    @field_validator("recommended_crop_center")
    @classmethod
    def _check_crop_center(cls, v: Any) -> tuple[float, float]:
        return _validate_norm_point(v)

    @model_validator(mode="after")
    def enforce_qa_invariants(self) -> VlmQaReport:
        if not self.finger_anatomy_ok:
            self.passed = False
            if "finger_anatomy_defect" not in self.defects:
                self.defects.append("finger_anatomy_defect")
        if not self.facial_coherence_ok:
            self.passed = False
            if "facial_coherence_defect" not in self.defects:
                self.defects.append("facial_coherence_defect")
        if not self.prompt_adherence_ok:
            self.passed = False
            self.score = min(self.score, 45)
        if not self.identity_match_ok:
            self.passed = False
            self.score = min(self.score, 55)
        if not self.latent_aligned_64px:
            self.passed = False
        return self


class DossierField(BaseModel):
    label: str
    value: str

    @field_validator("label", mode="before")
    @classmethod
    def _norm_label(cls, v: Any) -> str:
        s = str(v or "").strip().upper()
        return s or "FIELD"

    @field_validator("value", mode="before")
    @classmethod
    def _norm_value(cls, v: Any) -> str:
        s = str(v or "").strip()
        return s or "--"


def _default_dossier_fields() -> list[DossierField]:
    return [
        DossierField(label="EDITION", value="B5 TANKOBON PRINT MASTER"),
        DossierField(label="CONTINUITY", value="LOCKED MULTI-SCENE ARC"),
        DossierField(label="FORMAT", value="300 DPI FULL COLOR"),
        DossierField(label="ARCHIVE ID", value="PP-STUDIO-001"),
    ]


class CoverMeta(BaseModel):
    cover_title: str = ""
    cover_subtitle: str = ""
    issue_badge: str = "ISSUE #01"
    tagline: str = ""
    credits: str = "PANELPRESS STUDIO  •  B5 TANKOBON EDITION"
    synopsis: str = (
        "An atmospheric graphic-novel mystery unfolds across shifting allegiances, "
        "high-stakes tension, and precision visual storytelling."
    )
    dossier_subject: str = "ARCHIVE DOSSIER // PRODUCTION FILE"
    dossier_fields: list[DossierField] = Field(default_factory=_default_dossier_fields)
    colophon: str = "PANELPRESS TANKOBON PRESS  •  300 DPI PRINT EDITION"
    barcode_code: str = "978-4-08-882026-1"
    accent_color: str = "#E5484D"
    hide_inset: bool = False

    @field_validator("dossier_fields", mode="before")
    @classmethod
    def _normalize_dossier_fields(cls, raw: Any) -> list[Any]:
        if raw is None:
            return _default_dossier_fields()
        if isinstance(raw, dict):
            return [DossierField(label=str(k), value=str(v)) for k, v in list(raw.items())[:6]]
        if isinstance(raw, str):
            items: list[DossierField] = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                if ":" in line:
                    k, v = line.split(":", 1)
                    items.append(DossierField(label=k, value=v))
                else:
                    items.append(DossierField(label="NOTE", value=line))
            return items[:6] if items else _default_dossier_fields()
        if isinstance(raw, list):
            out: list[DossierField] = []
            for entry in raw[:6]:
                if isinstance(entry, DossierField):
                    out.append(entry)
                elif isinstance(entry, dict):
                    out.append(DossierField(label=entry.get("label", "FIELD"), value=entry.get("value", "--")))
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    out.append(DossierField(label=entry[0], value=entry[1]))
                elif isinstance(entry, str):
                    if ":" in entry:
                        k, v = entry.split(":", 1)
                        out.append(DossierField(label=k, value=v))
                    else:
                        out.append(DossierField(label="NOTE", value=entry))
            return out
        return _default_dossier_fields()

    @field_validator("accent_color")
    @classmethod
    def _check_accent(cls, v: str) -> str:
        return _validate_hex_color(v)


class PanelRender(BaseModel):
    render_id: str
    image_path: str
    crop_512_path: str | None = None
    width: int
    height: int
    seed: int
    engine_id: str
    model: str = ""
    sampler: str = "DPM++ 2M AYS"
    steps: int = Field(default=24, ge=1)
    cfg_scale: float = Field(default=5.5, ge=0.0)
    is_inpaint: bool = False
    qa_report: VlmQaReport | None = None
    resolved_cast_ids: list[str] = Field(default_factory=list)
    reference_images_used: list[str] = Field(default_factory=list)
    compiled_prompt: str = ""
    compiled_negative_prompt: str = ""
    used_reference_labels: list[str] = Field(default_factory=list)
    cast_wardrobe_override_mode: dict[str, str] = Field(default_factory=dict)
    style_preset: str | None = None
    shootout_label: str | None = None
    derived_from: str | None = None
    postprocess: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("render_id")
    @classmethod
    def _check_render_id(cls, v: str) -> str:
        if not isinstance(v, str) or not _RENDER_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid render_id {v!r}; expected [A-Za-z0-9_-]+")
        return v

    @field_validator("width", "height")
    @classmethod
    def _check_dims(cls, v: int) -> int:
        return _validate_64px_dim(v)


class LoraSpec(BaseModel):
    file: str = Field(min_length=1, max_length=256)
    weight: float = Field(default=0.75, ge=-2.0, le=2.0)
    mode: Literal["all", "base", "refiner"] = "all"


class Slot(BaseModel):
    slot_id: str
    panel_id: str = ""
    panel_type: PanelType = "character"
    shot_scale: ShotScale = "medium_shot"
    chunks: list[str] = Field(default_factory=lambda: ["", "", "", ""])
    negative_prompt: str = UNIVERSAL_NEGATIVE
    character_profile_ids: list[str] = Field(default_factory=list)
    character_states: dict[str, str] = Field(default_factory=dict)
    reference_images: list[str] = Field(default_factory=list)
    lora_name: str | None = None
    lora_strength: float = Field(default=0.75, ge=0.0, le=2.0)
    loras: list[LoraSpec] = Field(default_factory=list)
    crop_center: tuple[float, float] = (0.5, 0.35)
    location_id: str | None = None
    approval_state: SlotApprovalState = "draft"
    locked: bool = False
    active_render_id: str | None = None
    renders: list[PanelRender] = Field(default_factory=list)
    balloons: list[Balloon] = Field(default_factory=list)
    captions: list[Caption] = Field(default_factory=list)
    sfx: list[SfxItem] = Field(default_factory=list)
    breakout_edges: list[Literal["top", "bottom", "left", "right"]] = Field(default_factory=list)
    breakout_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    breakout_mask_path: str | None = None

    seed: int | None = None
    engine_id: str | None = None
    model: str | None = None
    sampler: str | None = None
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    clip_skip: int | None = Field(default=None, ge=1, le=12)
    shift: float | None = Field(default=None, ge=0.1, le=20.0)

    @field_validator("slot_id")
    @classmethod
    def _check_slot_id(cls, v: str) -> str:
        if not _SLOT_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid slot_id {v!r}; expected s1..s9")
        return v

    @field_validator("shot_scale", mode="before")
    @classmethod
    def _norm_shot_scale(cls, v: Any) -> Any:
        if isinstance(v, str):
            low = v.strip().lower()
            return _SHOT_SCALE_ALIASES.get(low, low)
        return v

    @field_validator("chunks", mode="before")
    @classmethod
    def _check_chunks(cls, v: Any) -> list[str]:
        if isinstance(v, tuple):
            v = list(v)
        if not isinstance(v, list) or len(v) != 4:
            raise ValueError("chunks must be a 4-element sequence [Identity, Wardrobe, Acc/POV, Environment]")
        return [str(item) if item is not None else "" for item in v]

    @field_validator("crop_center")
    @classmethod
    def _check_crop_center(cls, v: Any) -> tuple[float, float]:
        return _validate_norm_point(v)

    @model_validator(mode="after")
    def _enforce_environment_lora_rule(self) -> Slot:
        if self.panel_type == "environment":
            self.lora_name = None
            self.lora_strength = 0.0
            self.loras = []
        return self


class PageSnapshot(BaseModel):
    snapshot_id: str = Field(default_factory=lambda: f"snap_{uuid4().hex[:10]}")
    created_at: str = Field(default_factory=utc_now_iso)
    reason: Literal["template_switch", "manual", "slot_batch_edit", "showrunner_apply", "auto_polish"] = "template_switch"
    template_id: KomaTemplateId
    scene_header: str = ""
    cover_meta: CoverMeta | None = None
    slots: dict[str, Slot]


class PageCriticIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"] = "warning"
    slot_id: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class Waiver(BaseModel):
    """Intentional-finding waiver for Page Critic or script-lint issues.

    A waiver matches an issue when ``code`` is equal AND every optional constraint that is
    set (``page_number``, ``slot_id``, ``match``) also matches. ``match`` is a
    case-insensitive substring tested against the issue message / details / before-text.
    ``non_ascii_leak`` lint findings can never be waived (model token-leak guard).
    """

    id: str = Field(default_factory=lambda: f"wvr_{uuid4().hex[:10]}")
    scope: Literal["critic", "lint"]
    code: str
    page_number: int | None = Field(default=None, ge=1)
    slot_id: str | None = None
    match: str | None = None
    reason: str
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("code", "reason", mode="before")
    @classmethod
    def _require_nonempty(cls, v: Any, info: Any) -> str:
        text = str(v if v is not None else "").strip()
        if not text:
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return text

    @field_validator("slot_id", "match", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> str | None:
        if v is None:
            return None
        text = str(v).strip()
        return text or None


class PageCriticReport(BaseModel):
    passed: bool = True
    score: int = Field(default=95, ge=0, le=100)
    mode: str = "deterministic_local"
    vlm_model: str | None = None
    balloon_face_ok: bool = True
    tail_starburst_bounds_ok: bool = True
    reading_order_ok: bool = True
    sfx_spelling_ok: bool = True
    cross_panel_consistency_ok: bool = True
    issues: list[PageCriticIssue] = Field(default_factory=list)
    waived_issues: list[PageCriticIssue] = Field(default_factory=list)
    waived_count: int = 0
    notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class Page(BaseModel):
    page_number: int = Field(ge=1)
    template_id: KomaTemplateId = "escalation_hero_insets"
    scene_header: str = ""
    music_theme: str | None = None
    cover_meta: CoverMeta | None = None
    composite_path: str | None = None
    critic_report: PageCriticReport | None = None
    dynamic_gutter_crossing: bool = False
    slots: dict[str, Slot] = Field(default_factory=dict)
    snapshots: list[PageSnapshot] = Field(default_factory=list)

    @field_validator("music_theme", mode="before")
    @classmethod
    def _clean_page_music_theme(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s or s.lower() == "auto":
            return None
        from panelpress.score_synth import normalize_music_theme

        return normalize_music_theme(s)

    @field_validator("snapshots")
    @classmethod
    def _cap_snapshots(cls, v: list[PageSnapshot]) -> list[PageSnapshot]:
        return v[-20:]

    @model_validator(mode="after")
    def _validate_slots_against_template(self) -> Page:
        expected_ids = KOMA_TEMPLATES[self.template_id]["slot_ids"]
        if not self.slots:
            self.slots = {
                sid: Slot(slot_id=sid, panel_id=f"p{self.page_number}_{sid}")
                for sid in expected_ids
            }
            return self
        if set(self.slots.keys()) != set(expected_ids):
            raise ValueError(
                f"Page {self.page_number} template {self.template_id!r} requires slots "
                f"{expected_ids}, got {sorted(self.slots.keys())}"
            )
        return self


class CastSheetQaReport(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    passed: bool = True
    score: int = Field(default=90, ge=0, le=100)
    vlm_mode: str = "deterministic_local"
    vlm_model: str | None = None
    vlm_warning: str | None = None
    effective_layout: str | None = None
    figure_count: int | None = None
    row_count: int | None = None
    cv_figure_count: int | None = None
    cv_row_count: int | None = None
    layout_ok: bool = True
    studio_background_ok: bool = True
    full_body_ok: bool = True
    trait_adherence_ok: bool = True
    hair_lock_ok: bool = True
    palette_lock_ok: bool = True
    artifact_blotch_free_ok: bool = True
    trait_checklist: dict[str, bool] = Field(default_factory=dict)
    view_consistency_ok: bool = True
    art_quality_ok: bool = True
    width: int = Field(default=512, ge=64)
    height: int = Field(default=512, ge=64)
    studio_bg_cv_ok: bool = True
    defects: list[str] = Field(default_factory=list)
    reroll_recommended: bool = False
    notes: str = ""
    sheet_path: str | None = None
    auto_healed: bool = False
    heal_action: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class CastWardrobeState(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1)
    wardrobe: str = ""
    accessories: str = ""
    sheet_notes: str = ""
    sheet_paths: list[str] = Field(default_factory=list)
    latest_sheet_qa: CastSheetQaReport | None = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        stripped = v.strip()
        if not _ENGINE_ID_RE.fullmatch(stripped):
            raise ValueError(f"Invalid wardrobe state id {v!r}")
        return stripped

    @field_validator("label")
    @classmethod
    def _check_label(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Wardrobe state label cannot be blank")
        return stripped


def _validate_wardrobe_states_map(
    v: dict[str, CastWardrobeState],
) -> dict[str, CastWardrobeState]:
    out: dict[str, CastWardrobeState] = {}
    for raw_key, state in (v or {}).items():
        key = str(raw_key or "").strip()
        if not _ENGINE_ID_RE.fullmatch(key):
            raise ValueError(f"Invalid wardrobe state id {raw_key!r}")
        if key != state.id:
            raise ValueError(
                f"Wardrobe state key {key!r} must match state.id {state.id!r}"
            )
        out[key] = state
    return out


class CastMember(BaseModel):
    id: str
    name: str = Field(min_length=1)
    canonical_hair_lock: str = ""
    palette_locks: list[str] = Field(default_factory=list)
    negative_hair_bans: list[str] = Field(default_factory=list)
    default_wardrobe: str = ""
    accessories: str = ""
    voice_description: str = ""
    voice_id: str | None = None
    voice_speed: float = Field(default=1.0, ge=0.7, le=1.4)
    voice_engine_id: str | None = None
    voice_exaggeration: float = Field(default=0.5, ge=0.25, le=2.0)
    voice_cfg_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    voice_ref_audio_path: str | None = None
    voice_ref_text: str = ""
    archetype: str = ""
    personality: str = ""
    speech_style: str = ""
    cadence: str = ""
    subtext_avoidance: str = ""
    verbal_habits: list[str] = Field(default_factory=list)
    never_says: list[str] = Field(default_factory=list)
    sample_lines: list[str] = Field(default_factory=list)
    relationships: str = ""
    lora_name: str | None = None
    lora_strength: float = Field(default=0.75, ge=0.0, le=2.0)
    art_style: str = ""
    sheet_layout: CastSheetLayout = "auto"
    sheet_pose: CastSheetPosePreset = "relaxed_standing"
    sheet_notes: str = ""
    sheet_engine_id: str | None = None
    sheet_model: str | None = None
    sheet_generation_count: int = Field(default=0, ge=0)
    sheet_paths: list[str] = Field(default_factory=list)
    variant_sheets: dict[str, list[str]] = Field(default_factory=dict)
    wardrobe_states: dict[str, CastWardrobeState] = Field(default_factory=dict)
    latest_sheet_qa: CastSheetQaReport | None = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not _ENGINE_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid cast id {v!r}")
        return v

    @field_validator("wardrobe_states")
    @classmethod
    def _check_wardrobe_states(
        cls, v: dict[str, CastWardrobeState]
    ) -> dict[str, CastWardrobeState]:
        return _validate_wardrobe_states_map(v)

    @field_validator("archetype", mode="before")
    @classmethod
    def _cap_archetype(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:200]

    @field_validator("personality", "relationships", mode="before")
    @classmethod
    def _cap_persona_long(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:600]

    @field_validator("speech_style", "cadence", "subtext_avoidance", mode="before")
    @classmethod
    def _cap_speech_style(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:400]

    @field_validator("verbal_habits", "never_says", "sample_lines", mode="before")
    @classmethod
    def _clean_voice_lists(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            items = [part.strip() for part in v.split(",") if part.strip()]
            return [item[:180] for item in items[:8]]
        if isinstance(v, (list, tuple)):
            return [str(item).strip()[:180] for item in v if str(item or "").strip()][:8]
        return []


class CastMemberUpsertRequest(BaseModel):
    name: str | None = None
    canonical_hair_lock: str | None = None
    palette_locks: list[str] | None = None
    negative_hair_bans: list[str] | None = None
    default_wardrobe: str | None = None
    accessories: str | None = None
    voice_description: str | None = None
    voice_id: str | None = None
    voice_speed: float | None = Field(default=None, ge=0.7, le=1.4)
    voice_engine_id: str | None = None
    voice_exaggeration: float | None = Field(default=None, ge=0.25, le=2.0)
    voice_cfg_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    voice_ref_audio_path: str | None = None
    voice_ref_text: str | None = None
    archetype: str | None = None
    personality: str | None = None
    speech_style: str | None = None
    cadence: str | None = None
    subtext_avoidance: str | None = None
    verbal_habits: list[str] | None = None
    never_says: list[str] | None = None
    sample_lines: list[str] | None = None
    relationships: str | None = None
    lora_name: str | None = None
    lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)
    art_style: str | None = None
    sheet_layout: CastSheetLayout | None = None
    sheet_pose: CastSheetPosePreset | None = None
    sheet_notes: str | None = None
    sheet_engine_id: str | None = None
    sheet_model: str | None = None
    wardrobe_states: dict[str, CastWardrobeState] | None = None

    @field_validator("wardrobe_states")
    @classmethod
    def _check_wardrobe_states(
        cls, v: dict[str, CastWardrobeState] | None
    ) -> dict[str, CastWardrobeState] | None:
        if v is None:
            return None
        return _validate_wardrobe_states_map(v)


class LocationProfile(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1)
    visual_description: str = ""
    lighting_mood: str = ""
    ambient_mood: str = ""
    art_style: str = ""
    sheet_paths: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("id")
    @classmethod
    def _check_location_id(cls, v: str) -> str:
        if not _ENGINE_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid location id {v!r}")
        return v


ChapterPacingMode = Literal["decompressed", "dialogue", "action", "montage", "splash"]


class ChapterSceneBeat(BaseModel):
    scene_id: str = Field(default_factory=lambda: f"sc_{uuid4().hex[:6]}")
    act: int = Field(default=1, ge=1, le=5)
    title: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    location_id: str | None = None
    character_ids: list[str] = Field(default_factory=list)
    dramatic_goal: str = ""
    pacing_mode: ChapterPacingMode = "decompressed"
    beat_summary: str = ""

    @model_validator(mode="after")
    def _check_page_range(self) -> ChapterSceneBeat:
        if self.page_end < self.page_start:
            raise ValueError(
                f"Scene {self.scene_id!r} page_end ({self.page_end}) cannot be less than page_start ({self.page_start})"
            )
        return self


class ContinuityState(BaseModel):
    current_time_of_day: str = ""
    weather: str = ""
    active_location_id: str | None = None
    character_states: dict[str, str] = Field(default_factory=dict)
    plot_facts: list[str] = Field(default_factory=list)
    last_updated_page: int = Field(default=1, ge=1)

    @field_validator("plot_facts")
    @classmethod
    def _cap_plot_facts(cls, v: list[str]) -> list[str]:
        cleaned = [str(item).strip() for item in v if str(item or "").strip()]
        return cleaned[-40:]


class ScriptLintIssue(BaseModel):
    code: str
    severity: Literal["blocking", "warning", "cleaned"]
    location: str
    message: str
    auto_cleaned: bool = False
    before: str | None = None
    after: str | None = None


class WaivedScriptLintIssue(ScriptLintIssue):
    """A lint finding exempted by a project ``Waiver`` (never counted toward totals)."""

    waiver_id: str


class ScriptLintReport(BaseModel):
    passed: bool = True
    auto_cleaned_count: int = 0
    blocking_count: int = 0
    warning_count: int = 0
    issues: list[ScriptLintIssue] = Field(default_factory=list)
    waived_issues: list[WaivedScriptLintIssue] = Field(default_factory=list)
    waived_count: int = 0


PageChromeBorderStyle = Literal[
    "clean_ink",
    "noir_heavy",
    "neon_tech",
    "sleek_editorial",
    "rough_heavy",
    "storybook_frame",
    "rounded_thin",
    "european_clean",
    "woodblock_double",
    "riso_offset",
    "vintage_ink",
    "gallery_matte",
    "brush_raw",
    "nouveau_gilded",
    "pixel_bevel",
    "shadowbox_cut",
    "stained_glass_lead",
    "cyanotype_grid",
    "woodcut_carved",
    "clay_diorama",
    "art_deco_gilded",
    "charcoal_deckle",
    "vaporwave_chrome",
    "codex_filigree",
]

PrintFinishMode = Literal[
    "none",
    "auto",
    "bw_screentone",
    "risograph_overprint",
    "vintage_ben_day",
    "retro_ova_halation",
    "ukiyoe_washi",
    "sumie_ink_wash",
    "gouache_canvas",
    "pixel_crisp",
    "cathedral_glow",
    "cyanotype_print",
    "woodcut_relief",
    "miniature_tiltshift",
    "gold_foil_emboss",
    "charcoal_vellum",
    "vhs_chromatic_bloom",
    "gilded_parchment",
]


class PageChromeConfig(BaseModel):
    header_accent_color: str = "#E5484D"
    header_bg_color: str = "#10131A"
    border_color: str = "#10131A"
    gutter_color: str = "#F4F5F8"
    border_width: int = Field(default=4, ge=1, le=12)
    border_style: PageChromeBorderStyle = "clean_ink"
    print_finish: PrintFinishMode = "none"

    @field_validator(
        "header_accent_color",
        "header_bg_color",
        "border_color",
        "gutter_color",
    )
    @classmethod
    def _check_chrome_colors(cls, v: str) -> str:
        return _validate_rrggbb_color(v)


ChapterJobStage = Literal[
    "idle",
    "writers_room",
    "cast_sheets",
    "location_sheets",
    "greenlight_checkpoint",
    "render_pages",
    "qa_and_autofix",
    "composite_pages",
    "page_critic",
    "synthesize_audio",
    "export_pdf",
    "completed",
]
ChapterJobStatus = Literal[
    "idle",
    "running",
    "paused",
    "paused_approval",
    "paused_greenlight",
    "completed",
    "failed",
    "cancelled",
]


class ChapterProductionJob(BaseModel):
    job_id: str = Field(default_factory=lambda: f"chjob_{uuid4().hex[:10]}")
    slug: str
    status: ChapterJobStatus = "idle"
    stage: ChapterJobStage = "idle"
    routing_mode: Literal["hybrid", "project_default"] = "hybrid"
    engine_id: str | None = None
    cast_sheet_model: str | None = None
    greenlight_checkpoint: bool = False
    greenlight_approved: bool = False
    auto_clean_script: bool = True
    strict_lint: bool = False
    audit_existing_cast_sheets: bool | None = None
    pipeline_mode: Literal["overlapped", "sequential"] = "overlapped"
    run_writers_room: bool = False
    writers_room_engine_id: str | None = None
    run_qa: bool = True
    max_autofix_per_slot: int = Field(default=1, ge=0, le=2)
    run_audio: bool = True
    export_pdf: bool = True
    force_rerender: bool = False
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    total_steps: int = Field(default=0, ge=0)
    completed_steps: int = Field(default=0, ge=0)
    current_page: int | None = None
    current_slot_id: str | None = None
    current_model: str | None = None
    current_message: str = ""
    completed_slots: list[str] = Field(default_factory=list)
    qa_audited_slots: list[str] = Field(default_factory=list)
    qa_autofixed_slots: list[str] = Field(default_factory=list)
    qa_warnings: list[str] = Field(default_factory=list)
    pipelined_qa_count: int = Field(default=0, ge=0)
    hot_vram_autofix_count: int = Field(default=0, ge=0)
    pipelined_tts_count: int = Field(default=0, ge=0)
    lint_warnings: list[str] = Field(default_factory=list)
    page_critic_reports: dict[int, PageCriticReport] = Field(default_factory=dict)
    paused_reason: str | None = None
    paused_engine_id: str | None = None
    error: str | None = None
    started_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None


class ToolTraceEntry(BaseModel):
    name: str
    ok: bool = True
    summary: str = ""

    @field_validator("summary", mode="before")
    @classmethod
    def _truncate_summary(cls, v: Any) -> str:
        return str(v or "")[:240]


WorldbookCategory = Literal[
    "world_rule", "faction", "location", "relationship", "prop", "tone"
]


def _normalize_worldbook_keywords(v: Any) -> list[str]:
    if v is None:
        return []
    raw_items: list[Any]
    if isinstance(v, str):
        raw_items = [part for part in v.split(",")]
    elif isinstance(v, (list, tuple, set)):
        raw_items = list(v)
    else:
        raise ValueError("keywords must be a list of strings or comma-separated string")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        kw = str(item or "").strip()
        if not kw:
            continue
        low = kw.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(kw[:80])
        if len(out) >= 30:
            break
    return out


class WorldbookEntry(BaseModel):
    id: str = Field(default_factory=lambda: f"wb_{uuid4().hex[:8]}", min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    category: WorldbookCategory = "world_rule"
    keywords: list[str] = Field(default_factory=list)
    always_on: bool = False
    enabled: bool = True
    priority: int = Field(default=50, ge=0, le=100)
    content: str = Field(default="", max_length=1500)

    @field_validator("id", mode="before")
    @classmethod
    def _check_wb_id(cls, v: Any) -> str:
        s = str(v or f"wb_{uuid4().hex[:8]}").strip()
        if not _ENGINE_ID_RE.fullmatch(s):
            raise ValueError(f"Invalid worldbook entry id {v!r}")
        return s

    @field_validator("title", mode="before")
    @classmethod
    def _clean_wb_title(cls, v: Any) -> str:
        s = str(v or "").strip()
        if not s:
            raise ValueError("Worldbook entry title cannot be blank")
        return s[:120]

    @field_validator("keywords", mode="before")
    @classmethod
    def _clean_wb_keywords(cls, v: Any) -> list[str]:
        return _normalize_worldbook_keywords(v)

    @field_validator("content", mode="before")
    @classmethod
    def _clean_wb_content(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:1500]


class AuthorsNoteConfig(BaseModel):
    content: str = Field(default="", max_length=2000)
    enabled: bool = True
    depth: int = Field(default=1, ge=0, le=6)
    plain_text_only: bool = False

    @field_validator("content", mode="before")
    @classmethod
    def _clean_an_content(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()[:2000]


def _clean_story_options(v: Any) -> list[str]:
    if not v:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in v:
        txt = str(item or "").strip()
        if not txt:
            continue
        key = txt.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(txt[:220])
        if len(out) >= 4:
            break
    return out


def _dedupe_ids(v: Any) -> list[str]:
    if not v:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in v:
        s = str(item or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


class ChatTurnSwipe(BaseModel):
    content: str
    reasoning: str | None = None
    model: str | None = None
    engine_id: str | None = None
    mode: str | None = None
    elapsed_sec: float | None = None
    plan_id: str | None = None
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    story_options: list[str] = Field(default_factory=list)
    triggered_worldbook_ids: list[str] = Field(default_factory=list)
    unverified_mutation_warning: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("tool_trace")
    @classmethod
    def _cap_swipe_tool_trace(cls, v: list[ToolTraceEntry]) -> list[ToolTraceEntry]:
        return v[-20:]

    @field_validator("story_options", mode="before")
    @classmethod
    def _clean_swipe_options(cls, v: Any) -> list[str]:
        return _clean_story_options(v)

    @field_validator("triggered_worldbook_ids", mode="before")
    @classmethod
    def _clean_swipe_wb_ids(cls, v: Any) -> list[str]:
        return _dedupe_ids(v)


class ChatTurn(BaseModel):
    turn_id: str = Field(default_factory=lambda: f"turn_{uuid4().hex[:10]}")
    role: Literal["user", "assistant", "system"]
    content: str
    model: str | None = None
    engine_id: str | None = None
    mode: str | None = None
    elapsed_sec: float | None = None
    reasoning: str | None = None
    tool_trace: list[ToolTraceEntry] = Field(default_factory=list)
    plan_id: str | None = None
    unverified_mutation_warning: str | None = None
    story_options: list[str] = Field(default_factory=list)
    triggered_worldbook_ids: list[str] = Field(default_factory=list)
    swipes: list[ChatTurnSwipe] = Field(default_factory=list)
    active_swipe_index: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("tool_trace")
    @classmethod
    def _cap_tool_trace(cls, v: list[ToolTraceEntry]) -> list[ToolTraceEntry]:
        return v[-20:]

    @field_validator("story_options", mode="before")
    @classmethod
    def _clean_turn_options(cls, v: Any) -> list[str]:
        return _clean_story_options(v)

    @field_validator("triggered_worldbook_ids", mode="before")
    @classmethod
    def _clean_turn_wb_ids(cls, v: Any) -> list[str]:
        return _dedupe_ids(v)

    @field_validator("swipes")
    @classmethod
    def _cap_swipes(cls, v: list[ChatTurnSwipe]) -> list[ChatTurnSwipe]:
        return v[-5:]


class ChatThread(BaseModel):
    thread_id: str = Field(default_factory=lambda: f"thr_{uuid4().hex[:8]}")
    title: str = Field(default="Main", min_length=1, max_length=120)
    messages: list[ChatTurn] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("title", mode="before")
    @classmethod
    def _clean_title(cls, v: Any) -> str:
        s = str(v or "Thread").strip()
        return (s or "Thread")[:120]

    @field_validator("messages")
    @classmethod
    def _cap_messages(cls, v: list[ChatTurn]) -> list[ChatTurn]:
        return v[-60:]


class PlannedAction(BaseModel):
    action_id: str
    kind: ActionKind
    target_page: int | None = None
    target_slot_id: str | None = None
    targets_locked_or_approved: bool = False
    requires_protected_node: bool = False
    summary: str
    diff_preview: dict[str, Any] = Field(default_factory=dict)
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)


class ActionPlan(BaseModel):
    plan_id: str
    summary: str
    autonomy_level: AutonomyLevel
    actions: list[PlannedAction] = Field(default_factory=list)
    requires_approval: bool = True
    approval_reasons: list[str] = Field(default_factory=list)
    status: ActionPlanStatus = "proposed"
    created_at: str = Field(default_factory=utc_now_iso)


class SetupPayoffBeat(BaseModel):
    element: str = ""
    setup_page: int = Field(default=1, ge=1)
    payoff_page: int = Field(default=1, ge=1)
    how: str = ""

    @field_validator("setup_page", "payoff_page", mode="before")
    @classmethod
    def _coerce_page_int(cls, v: Any) -> int:
        if isinstance(v, int) and not isinstance(v, bool):
            return max(1, v)
        m = re.search(r"\d+", str(v or ""))
        return max(1, int(m.group(0))) if m else 1


class StorySpine(BaseModel):
    """Durable Pass-1 narrative spine grounding stakes, motives, and setup/payoff."""

    model_config = ConfigDict(extra="ignore")

    premise: str = ""
    concrete_stakes: str = ""
    human_conflict: str = ""
    protagonist_goal: str = ""
    protagonist_flaw: str = ""
    antagonist_logic: str = ""
    antagonist_plan: str = ""
    irreversible_turn: str = ""
    climax_mechanism: str = ""
    ending_resonance: str = ""
    setup_payoff_chain: list[SetupPayoffBeat] = Field(default_factory=list)
    banned_cliches: list[str] = Field(default_factory=list)

    @field_validator("setup_payoff_chain", mode="before")
    @classmethod
    def _coerce_setup_payoff(cls, v: Any) -> list[Any]:
        if not isinstance(v, list):
            return []
        out: list[Any] = []
        for item in v[:12]:
            if isinstance(item, (SetupPayoffBeat, dict)):
                out.append(item)
            elif isinstance(item, str) and item.strip():
                out.append({"element": item.strip(), "setup_page": 1, "payoff_page": 1, "how": ""})
        return out


class SlotBeatSpec(BaseModel):
    """Durable Pass-2 per-slot dramatic function and silent-first layout plan."""

    model_config = ConfigDict(extra="ignore")

    page_number: int = Field(default=1, ge=1)
    slot_id: str = ""
    silent: bool = False
    dramatic_function: str = ""
    visual_story_beat: str = ""
    must_convey: str = ""
    emotional_subtext: str = ""
    visible_speakers: list[str] = Field(default_factory=list)
    cross_gutter_lettering: bool = False
    breakout_edges: list[str] = Field(default_factory=list)


class PageCausalBeat(BaseModel):
    """Durable Pass-2 per-page causal bridge preventing unexplained scene teleports."""

    model_config = ConfigDict(extra="ignore")

    page_number: int = Field(ge=1)
    scene_location: str = ""
    entering_from: str = ""
    page_goal: str = ""
    conflict_turn: str = ""
    exiting_to: str = ""
    slot_beats: dict[str, SlotBeatSpec] = Field(default_factory=dict)


class ColdReaderAudit(BaseModel):
    """Structured Cold-Reader Blind Table Read verdict scoring clarity and dialogue naturalness."""

    model_config = ConfigDict(extra="ignore")

    cold_reader_summary: str = ""
    scores: dict[str, int] = Field(default_factory=dict)
    clarity_score: int = Field(default=0, ge=0, le=100)
    naturalness_score: int = Field(default=0, ge=0, le=100)
    llm_score: int = Field(default=0, ge=0, le=100)
    confusions: list[str] = Field(default_factory=list)
    naturalness_issues: list[str] = Field(default_factory=list)
    panel_defects: list[dict[str, Any]] = Field(default_factory=list)
    verdict: str = ""
    passed: bool = False


class ProjectState(BaseModel):
    schema_version: Literal[1] = 1
    slug: str
    title: str = "UNTITLED COMIC"
    subtitle: str = ""
    issue_badge: str = "ISSUE #01"
    synopsis: str = ""
    autonomy_level: AutonomyLevel = 2
    writing_pacing: WritingPacingMode = "co_write"
    default_image_engine_id: str | None = "blueprint-local"
    default_writer_engine_id: str | None = None
    default_tts_engine_id: str | None = None
    default_music_theme: str | None = None
    cast_sheet_engine_id: str | None = None
    cast_sheet_model: str | None = None
    cast: dict[str, CastMember] = Field(default_factory=dict)
    locations: dict[str, LocationProfile] = Field(default_factory=dict)
    chapter_outline: list[ChapterSceneBeat] = Field(default_factory=list)
    story_spine: StorySpine | None = None
    page_beats: list[PageCausalBeat] = Field(default_factory=list)
    latest_story_audit: dict[str, Any] | None = None
    continuity: ContinuityState = Field(default_factory=ContinuityState)
    pages: list[Page] = Field(min_length=1)
    director_notes: str = ""
    worldbook: list[WorldbookEntry] = Field(default_factory=list)
    worldbook_max_chars: int = Field(default=3000, ge=500, le=12000)
    authors_note: AuthorsNoteConfig = Field(default_factory=AuthorsNoteConfig)
    suggest_story_options: bool = True
    render_mode: RenderMode = "color"
    reading_direction: ReadingDirection = "ltr"
    narrator_voice_description: str = ""
    telemetry_enabled: bool = True
    dialogue_font: str = "comic_neue"
    sfx_font: str = "luckiest_guy"
    title_font: str = "bangers"
    style_preset: str | None = None
    page_chrome: PageChromeConfig = Field(default_factory=PageChromeConfig)
    tone_harmonization: bool = True
    parent_project_slug: str | None = None
    series_chapter_number: int = Field(default=1, ge=1)
    chat_history: list[ChatTurn] = Field(default_factory=list)
    chat_threads: list[ChatThread] = Field(default_factory=list)
    active_thread_id: str | None = None
    action_plans: list[ActionPlan] = Field(default_factory=list)
    waivers: list[Waiver] = Field(default_factory=list)
    pdf_path: str | None = None
    cbz_path: str | None = None
    webtoon_zip_path: str | None = None
    webtoon_slice_paths: list[str] = Field(default_factory=list)
    continuity_sheet_path: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, v: str) -> str:
        low = v.strip().lower()
        if not _SLUG_RE.fullmatch(low):
            raise ValueError(f"Invalid project slug {v!r}")
        return low

    @field_validator("director_notes", mode="before")
    @classmethod
    def _cap_director_notes(cls, v: Any) -> str:
        if v is None:
            return ""
        return str(v).strip()[:4000]

    @field_validator("worldbook")
    @classmethod
    def _cap_and_dedupe_worldbook(cls, v: list[WorldbookEntry]) -> list[WorldbookEntry]:
        out: list[WorldbookEntry] = []
        seen: set[str] = set()
        for entry in v or []:
            if entry.id in seen:
                raise ValueError(f"Duplicate worldbook entry id: {entry.id!r}")
            seen.add(entry.id)
            out.append(entry)
        return out[:60]

    @field_validator("dialogue_font", mode="before")
    @classmethod
    def _norm_dialogue_font(cls, v: Any) -> str:
        from panelpress.compositor.fonts import DEFAULT_DIALOGUE_FONT, normalize_font_id

        return normalize_font_id(
            None if v is None else str(v), default=DEFAULT_DIALOGUE_FONT, strict=False
        )

    @field_validator("sfx_font", mode="before")
    @classmethod
    def _norm_sfx_font(cls, v: Any) -> str:
        from panelpress.compositor.fonts import DEFAULT_SFX_FONT, normalize_font_id

        return normalize_font_id(
            None if v is None else str(v), default=DEFAULT_SFX_FONT, strict=False
        )

    @field_validator("title_font", mode="before")
    @classmethod
    def _norm_title_font(cls, v: Any) -> str:
        from panelpress.compositor.fonts import DEFAULT_TITLE_FONT, normalize_font_id

        return normalize_font_id(
            None if v is None else str(v), default=DEFAULT_TITLE_FONT, strict=False
        )

    @field_validator("chat_history")
    @classmethod
    def _cap_chat_history(cls, v: list[ChatTurn]) -> list[ChatTurn]:
        return v[-60:]

    @field_validator("chat_threads")
    @classmethod
    def _cap_chat_threads(cls, v: list[ChatThread]) -> list[ChatThread]:
        return v[-30:]

    @field_validator("action_plans")
    @classmethod
    def _cap_action_plans(cls, v: list[ActionPlan]) -> list[ActionPlan]:
        return v[-40:]

    @model_validator(mode="after")
    def _sync_chat_threads(self) -> ProjectState:
        if not self.chat_threads:
            self.chat_threads = [
                ChatThread(
                    thread_id="thr_main",
                    title="Main",
                    messages=list(self.chat_history)[-60:],
                )
            ]
            self.active_thread_id = "thr_main"
        active = next(
            (t for t in self.chat_threads if t.thread_id == self.active_thread_id),
            None,
        )
        if active is None:
            active = self.chat_threads[0]
            self.active_thread_id = active.thread_id
        if len(self.chat_threads) == 1 and self.chat_history and not active.messages:
            active.messages = list(self.chat_history)[-60:]
        else:
            self.chat_history = list(active.messages)[-60:]
        return self


# ---------------------------------------------------------------------------
# Config, Engine Registry & Protected Node Gate Models
# ---------------------------------------------------------------------------


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8090, ge=1, le=65535)
    projects_dir: str = "./projects"
    # Cost guard for POST /api/projects/{slug}/vlm/ask (ask_vlm_about_image): max accepted calls
    # per project per rolling 60 minutes. 0 = unlimited. Env: PANELPRESS_VLM_ASK_HOURLY_LIMIT.
    vlm_ask_hourly_limit: int = Field(default=30, ge=0, le=1_000_000)


class DeviceLimits(BaseModel):
    downscale_qwen: bool = False
    use_cooldown: bool = False
    max_kontext_pixels: int = Field(default=360_000, ge=65_536)
    allow_arp_fallback: bool = False


class GuardPolicy(BaseModel):
    headroom_url: str | None = None
    min_free_gb: float = Field(default=6.0, ge=0.0)
    safety_margin_gb: float = Field(default=6.0, ge=0.0)
    require_ac: bool = True
    require_lid_open: bool = True
    reject_large_llm_gb: float = Field(default=4.0, ge=0.0)
    require_human_approval: bool = True
    max_lease_minutes: int = Field(default=1440, ge=1, le=1440)

    @field_validator("headroom_url")
    @classmethod
    def _check_headroom_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if not (s.startswith("http://") or s.startswith("https://")):
            raise ValueError("headroom_url must start with http:// or https://")
        return s


def _validate_non_empty_name(v: str) -> str:
    if not isinstance(v, str):
        raise ValueError("Engine name must be a string")
    stripped = v.strip()
    if not stripped:
        raise ValueError("Engine name cannot be empty or whitespace-only")
    return stripped


class EngineConfig(BaseModel):
    id: str
    name: str = Field(min_length=1)
    role: EngineRole
    adapter: AdapterType
    enabled: bool = True
    endpoint: str | None = None
    secret_env: str | None = None
    api_key_env: str | None = None
    default_model: str | None = None
    npu_cap_pct: int = Field(default=88, ge=1, le=100)
    device_limits: DeviceLimits | None = None
    guard_policy: GuardPolicy | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _check_engine_id(cls, v: str) -> str:
        if not _ENGINE_ID_RE.fullmatch(v):
            raise ValueError(f"Invalid engine id {v!r}")
        return v

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return _validate_non_empty_name(v)

    @model_validator(mode="after")
    def _validate_adapter_constraints(self) -> EngineConfig:
        if (
            self.adapter
            in {
                "blueprint",
                "draw_things_grpc",
                "comfyui",
                "openai_image",
                "runpod_serverless",
                "fal_ai",
                "gemini_image",
            }
            and self.role != "image"
        ):
            raise ValueError(f"Adapter {self.adapter!r} requires role='image'")
        if (
            self.adapter in {"lm_studio", "ollama", "openai_compat", "openrouter", "mlx_local"}
            and self.role != "writer"
        ):
            raise ValueError(f"Adapter {self.adapter!r} requires role='writer'")
        if self.adapter in {"kokoro_tts", "qwen3_tts", "openai_tts", "elevenlabs_tts", "gemini_tts"} and self.role != "tts":
            raise ValueError(f"Adapter {self.adapter!r} requires role='tts'")
        if self.adapter == "openrouter" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://openrouter.ai/api/v1"
        elif self.adapter == "mlx_local" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "local://mlx"
        elif self.adapter == "kokoro_tts" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "local://kokoro-82m"
        elif self.adapter == "qwen3_tts" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "local://qwen3-tts"
        elif self.adapter == "openai_tts" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://api.openai.com/v1"
        elif self.adapter == "elevenlabs_tts" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://api.elevenlabs.io/v1"
        elif self.adapter == "gemini_tts" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://generativelanguage.googleapis.com/v1beta"
        elif self.adapter == "fal_ai" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://queue.fal.run"
        elif self.adapter == "gemini_image" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://generativelanguage.googleapis.com/v1beta"
        elif self.adapter == "openai_image" and (not self.endpoint or not self.endpoint.strip()):
            self.endpoint = "https://api.openai.com/v1"
        elif self.adapter != "blueprint" and (not self.endpoint or not self.endpoint.strip()):
            raise ValueError(f"Adapter {self.adapter!r} requires a non-empty endpoint")
        if self.adapter == "openai_tts" and not (self.api_key_env or "").strip():
            from urllib.parse import urlparse as _urlparse

            _ep_parsed = _urlparse((self.endpoint or "").strip())
            if _ep_parsed.scheme.lower() == "https" and (_ep_parsed.hostname or "").lower() == "api.openai.com":
                self.api_key_env = "OPENAI_API_KEY"
        if self.adapter == "elevenlabs_tts" and not (self.api_key_env or "").strip():
            self.api_key_env = "ELEVENLABS_API_KEY"
        if self.adapter == "gemini_tts" and not (self.api_key_env or "").strip():
            self.api_key_env = "GEMINI_API_KEY"
        if self.adapter in {"fal_ai", "gemini_image", "gemini_tts"}:
            ep_norm = (self.endpoint or "").strip()
            if not (ep_norm.startswith("http://") or ep_norm.startswith("https://")):
                raise ValueError(
                    f"Adapter {self.adapter!r} endpoint must start with http:// or https://"
                )
            self.endpoint = ep_norm
        return self


class StudioConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    engines: list[EngineConfig] = Field(default_factory=list)
    model_registry_overrides: list[dict[str, Any]] | dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _enforce_unique_engine_ids(self) -> StudioConfig:
        seen: set[str] = set()
        for eng in self.engines:
            if eng.id in seen:
                raise ValueError(f"Duplicate engine id: {eng.id!r}")
            seen.add(eng.id)
        return self


class ApprovalState(BaseModel):
    approved: bool = False
    scope: ApprovalScope = "none"
    panel_id: str | None = None
    job_id: str | None = None
    expires_at: float | None = None
    granted_at: float | None = None
    granted_by: str | None = None
    revoked_at: float | None = None
    revoked_reason: str = ""
    seconds_remaining: int | None = None
    cancelled_streams: int | None = None


class HeadroomEvaluation(BaseModel):
    eligible: bool
    reasons: list[str] = Field(default_factory=list)
    reason: str = ""
    online: bool = False
    protocol: str | None = None
    url: str | None = None
    model: str | None = None
    wedged: bool = False
    wedged_reason: str = ""
    headroom_reachable: bool = False
    headroom_url: str | None = None
    power_source: str = "unknown"
    battery_pct: float | None = None
    lid_closed: bool = False
    total_ram_gb: float | None = None
    memory_free_pct: float | None = None
    memory_available_gb: float | None = None
    expected_footprint_gb: float = 0.0
    safety_margin_gb: float = 6.0
    remaining_after_render_gb: float | None = None
    lmstudio_loaded_models: list[dict[str, Any]] = Field(default_factory=list)
    approval: ApprovalState | None = None


# ---------------------------------------------------------------------------
# REST Request Models
# ---------------------------------------------------------------------------


class EngineCreateRequest(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    role: EngineRole
    adapter: AdapterType
    enabled: bool = True
    endpoint: str | None = None
    secret_env: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    default_model: str | None = None
    npu_cap_pct: int = Field(default=88, ge=1, le=100)
    device_limits: DeviceLimits | None = None
    guard_policy: GuardPolicy | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    source: str | None = None
    from_tool: bool = False
    human_confirmed: bool = True

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        return _validate_non_empty_name(v)


class EnginePatchRequest(BaseModel):
    name: str | None = None
    role: EngineRole | None = None
    adapter: AdapterType | None = None
    enabled: bool | None = None
    endpoint: str | None = None
    secret_env: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    default_model: str | None = None
    npu_cap_pct: int | None = Field(default=None, ge=1, le=100)
    device_limits: DeviceLimits | None = None
    guard_policy: GuardPolicy | None = None
    extra: dict[str, Any] | None = None
    source: str | None = None
    from_tool: bool = False
    human_confirmed: bool = True

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _validate_non_empty_name(v)


class ApprovalRequest(BaseModel):
    action: Literal["grant", "revoke", "extend"] = "grant"
    scope: Literal["panel", "batch", "window"] = "window"
    duration_minutes: float | None = Field(default=None, ge=0.05, le=1440.0)
    panel_id: str | None = None
    job_id: str | None = None
    extend: bool | None = None
    reason: str | None = None
    source: str | None = None
    from_tool: bool = False
    human_confirmed: bool = True
    granted_by: str = "human_ui"


class ProjectCreateRequest(BaseModel):
    slug: str | None = None
    title: str = Field(default="UNTITLED COMIC", min_length=1)
    subtitle: str = ""
    issue_badge: str = "ISSUE #01"
    synopsis: str = ""
    autonomy_level: AutonomyLevel = 2
    writing_pacing: WritingPacingMode = "co_write"
    default_image_engine_id: str | None = None
    default_writer_engine_id: str | None = None
    default_tts_engine_id: str | None = None
    default_music_theme: str | None = None
    cast_sheet_engine_id: str | None = None
    cast_sheet_model: str | None = None
    initial_template: str = "escalation_hero_insets"
    page_count: int = Field(default=1, ge=1, le=64)
    include_covers: bool = False
    render_mode: RenderMode = "color"
    reading_direction: ReadingDirection = "ltr"
    narrator_voice_description: str = ""
    telemetry_enabled: bool = True
    dialogue_font: str = "comic_neue"
    sfx_font: str = "luckiest_guy"
    title_font: str = "bangers"
    style_preset: str | None = None
    page_chrome: PageChromeConfig | dict[str, Any] | None = None
    tone_harmonization: bool = True

    @field_validator("page_chrome", mode="before")
    @classmethod
    def _validate_create_page_chrome(cls, v: Any) -> PageChromeConfig | None:
        if v is None:
            return None
        return PageChromeConfig.model_validate(v)

    @field_validator("initial_template")
    @classmethod
    def _check_initial_template(cls, v: str) -> str:
        return resolve_template_id(v)

    @field_validator("dialogue_font")
    @classmethod
    def _check_create_dialogue_font(cls, v: str) -> str:
        from panelpress.compositor.fonts import DEFAULT_DIALOGUE_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_DIALOGUE_FONT, strict=True)

    @field_validator("sfx_font")
    @classmethod
    def _check_create_sfx_font(cls, v: str) -> str:
        from panelpress.compositor.fonts import DEFAULT_SFX_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_SFX_FONT, strict=True)

    @field_validator("title_font")
    @classmethod
    def _check_create_title_font(cls, v: str) -> str:
        from panelpress.compositor.fonts import DEFAULT_TITLE_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_TITLE_FONT, strict=True)


class ProjectPatchRequest(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    issue_badge: str | None = None
    synopsis: str | None = None
    autonomy_level: AutonomyLevel | None = None
    writing_pacing: WritingPacingMode | None = None
    default_image_engine_id: str | None = None
    default_writer_engine_id: str | None = None
    default_tts_engine_id: str | None = None
    default_music_theme: str | None = None
    cast_sheet_engine_id: str | None = None
    cast_sheet_model: str | None = None
    cast: dict[str, CastMember] | None = None
    director_notes: str | None = None
    worldbook: list[WorldbookEntry] | None = None
    worldbook_max_chars: int | None = Field(default=None, ge=500, le=12000)
    authors_note: AuthorsNoteConfig | dict[str, Any] | None = None
    suggest_story_options: bool | None = None
    render_mode: RenderMode | None = None
    reading_direction: ReadingDirection | None = None
    narrator_voice_description: str | None = None
    telemetry_enabled: bool | None = None
    dialogue_font: str | None = None
    sfx_font: str | None = None
    title_font: str | None = None
    style_preset: str | None = None
    page_chrome: PageChromeConfig | dict[str, Any] | None = None
    tone_harmonization: bool | None = None
    active_thread_id: str | None = None

    @field_validator("page_chrome", mode="before")
    @classmethod
    def _validate_patch_page_chrome(cls, v: Any) -> PageChromeConfig | None:
        if v is None:
            return None
        return PageChromeConfig.model_validate(v)

    @field_validator("authors_note", mode="before")
    @classmethod
    def _validate_patch_authors_note(cls, v: Any) -> AuthorsNoteConfig | None:
        if v is None:
            return None
        return AuthorsNoteConfig.model_validate(v)

    @field_validator("dialogue_font")
    @classmethod
    def _check_patch_dialogue_font(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from panelpress.compositor.fonts import DEFAULT_DIALOGUE_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_DIALOGUE_FONT, strict=True)

    @field_validator("sfx_font")
    @classmethod
    def _check_patch_sfx_font(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from panelpress.compositor.fonts import DEFAULT_SFX_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_SFX_FONT, strict=True)

    @field_validator("title_font")
    @classmethod
    def _check_patch_title_font(cls, v: str | None) -> str | None:
        if v is None:
            return None
        from panelpress.compositor.fonts import DEFAULT_TITLE_FONT, normalize_font_id

        return normalize_font_id(v, default=DEFAULT_TITLE_FONT, strict=True)


class CloneNextChapterRequest(BaseModel):
    new_slug: str | None = None
    title: str | None = None
    subtitle: str = ""
    issue_badge: str | None = None
    synopsis: str = ""
    page_count: int = Field(default=1, ge=1, le=64)
    include_covers: bool = False
    initial_template: str = "establishing_5panel"
    carry_character_states: bool = True
    wardrobe_updates: dict[str, str] = Field(default_factory=dict)

    @field_validator("initial_template")
    @classmethod
    def _check_clone_initial_template(cls, v: str) -> str:
        return resolve_template_id(v)


class PageCreateRequest(BaseModel):
    template_id: str = "escalation_hero_insets"
    scene_header: str = ""
    music_theme: str | None = None
    insert_at: int | None = Field(default=None, ge=1)
    clone_from_page: int | None = Field(default=None, ge=1)
    cover_meta: CoverMeta | None = None

    @field_validator("music_theme", mode="before")
    @classmethod
    def _validate_create_music_theme(cls, v: Any) -> str | None:
        from panelpress.score_synth import validate_page_music_theme

        return validate_page_music_theme(v)


class PagePatchRequest(BaseModel):
    template_id: str | None = None
    scene_header: str | None = None
    music_theme: str | None = None
    cover_meta: CoverMeta | dict[str, Any] | None = None
    dynamic_gutter_crossing: bool | None = None
    new_order: list[int] | None = None
    move_to: int | None = Field(default=None, ge=1)
    slots: dict[str, dict[str, Any]] | None = None

    @field_validator("music_theme", mode="before")
    @classmethod
    def _validate_patch_music_theme(cls, v: Any) -> str | None:
        from panelpress.score_synth import validate_page_music_theme

        return validate_page_music_theme(v)


class RenderRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    engine_id: str | None = None
    model: str | None = None
    seed: int | None = None
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    sampler: str | None = None
    clip_skip: int | None = Field(default=None, ge=1, le=12)
    shift: float | None = Field(default=None, ge=0.1, le=20.0)
    hires_fix: bool = False
    upscaler: str | None = None
    loras: list[dict[str, Any]] | None = None
    override_locked: bool = False
    job_id: str | None = None
    priority: Literal["interactive", "background"] = "interactive"
    run_qa: bool = False
    force_raw_knobs: bool = False
    require_prompt: bool = False
    ensure_cast_sheets: bool = True
    async_mode: bool = False


class InpaintRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    engine_id: str | None = None
    mask_b64: str | None = None
    mask_path: str | None = None
    region: str | tuple[float, float, float, float] | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    strength: float = Field(default=0.42, gt=0.0, le=1.0)
    seed: int | None = None
    model: str | None = None
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    sampler: str | None = None
    clip_skip: int | None = Field(default=None, ge=1, le=12)
    shift: float | None = Field(default=None, ge=0.1, le=20.0)
    auto_align: bool = False
    override_locked: bool = False
    job_id: str | None = None
    force_raw_knobs: bool = False
    async_mode: bool = False

    @field_validator("region", mode="before")
    @classmethod
    def _check_region_box(cls, v: Any) -> Any:
        # Named regions (str) pass through; explicit boxes must be finite, in 0..1 and
        # non-inverted (same rule as the MCP region_box argument).
        if isinstance(v, (list, tuple)):
            return tuple(validate_region_box(v, label="region"))
        return v


class CompositeRequest(BaseModel):
    save_snapshot: bool = False


class SlotLockRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    locked: bool | None = None
    approval_state: SlotApprovalState | None = None


class CropRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    crop_center: tuple[float, float] = (0.5, 0.35)
    render_id: str | None = None

    @field_validator("crop_center")
    @classmethod
    def _check_crop_center(cls, v: Any) -> tuple[float, float]:
        return _validate_norm_point(v)


class DirectorChatRequest(BaseModel):
    messages: list[dict[str, str]] = Field(default_factory=list)
    prompt: str | None = None
    engine_id: str | None = None
    model: str | None = None
    thread_id: str | None = None
    active_page_number: int | None = Field(default=None, ge=1)
    active_slot_id: str | None = None
    autonomy_level: AutonomyLevel | None = None
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64, le=16384)


def _clamp_int_input(v: Any, *, default: int, lo: int, hi: int, field_name: str) -> int:
    if v is None:
        return default
    if isinstance(v, bool):
        raise ValueError(f"{field_name} must be an integer, not bool")
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError(f"{field_name} must be finite")
    try:
        parsed = int(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be an integer") from exc
    return max(lo, min(hi, parsed))


class ShowrunnerTurnRequest(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    prompt: str | None = None
    engine_id: str | None = None
    model: str | None = None
    thread_id: str | None = None
    autonomy_level: AutonomyLevel | None = None
    writing_pacing: WritingPacingMode | None = None
    active_page_number: int | None = Field(default=None, ge=1)
    active_slot_id: str | None = None
    attach_active_slot_image: bool = True
    turn_id: str | None = None
    max_steps: int = 14
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=64, le=16384)

    @field_validator("max_steps", mode="before")
    @classmethod
    def _clamp_max_steps(cls, v: Any) -> int:
        return _clamp_int_input(v, default=14, lo=1, hi=18, field_name="max_steps")


class ActionPlanApproveRequest(BaseModel):
    action_ids: list[str] | None = None
    override_locked: bool = False
    edited_actions: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ActionPlanRejectRequest(BaseModel):
    reason: str | None = None


class SlotQaRequest(BaseModel):
    page_number: int | None = Field(default=None, ge=1)
    render_id: str | None = None
    use_vlm: bool = True
    vlm_model: str | None = None
    engine_id: str | None = None
    auto_reroll: bool = False
    max_rerolls: int = 2
    seed_bump: int = Field(default=17, ge=1, le=100000)
    override_locked: bool = False

    @field_validator("max_rerolls", mode="before")
    @classmethod
    def _clamp_max_rerolls(cls, v: Any) -> int:
        return _clamp_int_input(v, default=2, lo=0, hi=3, field_name="max_rerolls")


class EngineModelLoadRequest(BaseModel):
    model: str = Field(min_length=1, max_length=256)
    persist_default: bool = True
    prewarm: bool = True
    project_slug: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    slot_id: str | None = None


class EngineModelUnloadRequest(BaseModel):
    model: str | None = None
    reason: str | None = None
    clear_default: bool = False


class EngineModelDownloadRequest(BaseModel):
    model: str = Field(min_length=1, max_length=256)
    download_url: str | None = None
    sha256: str | None = None
    set_as_default: bool = False
    async_download: bool = False
    include_companions: bool = True


class ChatThreadCreateRequest(BaseModel):
    title: str = Field(default="New Thread", min_length=1, max_length=120)
    switch: bool = True


class ChatThreadPatchRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    activate: bool | None = None


class ChatClearRequest(BaseModel):
    thread_id: str | None = None
    turn_id: str | None = None
    expire_pending_plans: bool = True


class ChatDistillRequest(BaseModel):
    engine_id: str | None = None
    model: str | None = None
    append: bool = True


class WorldbookPreviewRequest(BaseModel):
    prompt: str = ""
    page_number: int | None = Field(default=None, ge=1)
    thread_id: str | None = None


class ChatSwipeCreateRequest(BaseModel):
    engine_id: str | None = None
    model: str | None = None
    active_page_number: int | None = Field(default=None, ge=1)
    active_slot_id: str | None = None
    attach_active_slot_image: bool = True
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ChatSwipeSelectRequest(BaseModel):
    swipe_index: int = Field(ge=0)


class CastSheetRequest(BaseModel):
    image_path: str | None = None
    generate: bool = False
    state_id: str | None = None
    engine_id: str | None = None
    model: str | None = None
    use_qwen_charsheet: bool = False
    seed: int | None = None
    sheet_layout: CastSheetLayout | None = None
    pose_preset: CastSheetPosePreset | None = None
    use_pose_controlnet: bool | None = None
    allow_insufficient_override: bool = False
    art_style: str | None = None
    sheet_notes: str | None = None
    custom_prompt: str | None = None
    custom_negative: str | None = None
    width: int | None = Field(default=None, ge=512, le=1536)
    height: int | None = Field(default=None, ge=512, le=1536)
    reference_image_path: str | None = None
    member_override: dict[str, Any] | None = None
    auto_qa: bool = True
    auto_heal: bool = True
    max_heal_attempts: int = Field(default=2, ge=0, le=3)
    use_vlm_qa: bool = True
    async_mode: bool = False
    job_id: str | None = None

    @field_validator("width", "height")
    @classmethod
    def _check_opt_dims(cls, v: int | None) -> int | None:
        if v is None:
            return None
        return _validate_64px_dim(v)


class CastTurnaroundRequest(BaseModel):
    hero_image_path: str | None = None
    engine_id: str | None = None
    model: str | None = None
    art_style: str | None = None
    sheet_notes: str | None = None
    pose_preset: CastSheetPosePreset | None = None
    seed: int | None = None
    allow_insufficient_override: bool = False


class CastSheetQaRequest(BaseModel):
    sheet_path: str | None = None
    use_vlm: bool = True
    engine_id: str | None = None
    vlm_model: str | None = None
    sheet_layout: str | None = None
    state_id: str | None = None


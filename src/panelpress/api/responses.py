"""Typed Pydantic v2 OpenAPI response schemas matching exact live wire contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from panelpress.models import (
    ActionPlan,
    ApprovalState,
    CastMember,
    CastSheetQaReport,
    ChapterProductionJob,
    ChapterSceneBeat,
    ChatThread,
    ChatTurn,
    ContinuityState,
    EngineConfig,
    HeadroomEvaluation,
    LocationProfile,
    Page,
    PageCriticReport,
    PanelRender,
    ProjectState,
    ScriptLintReport,
    Slot,
    VlmQaReport,
    Waiver,
)


class FlexibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


# ---------------------------------------------------------------------------
# Shared 202 Responses
# ---------------------------------------------------------------------------


class ApprovalRequiredResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = False
    status: Literal["approval_needed"] = "approval_needed"
    approval_needed: bool = True
    engine_id: str
    panel_id: str = ""
    job_id: str | None = None
    scope: str = "panel"
    error: str = ""
    headroom: HeadroomEvaluation | None = None
    approval: ApprovalState | None = None


class AsyncJobQueuedResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    status: str = "running"
    job_id: str
    slug: str
    engine_id: str
    poll_url: str
    slot_id: str | None = None
    page_number: int | None = None
    profile_id: str | None = None
    location_id: str | None = None


class AsyncJobOrApprovalResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool
    status: str
    job_id: str | None = None
    engine_id: str
    approval_needed: bool | None = None
    poll_url: str | None = None
    slug: str | None = None
    slot_id: str | None = None
    page_number: int | None = None
    profile_id: str | None = None
    location_id: str | None = None
    panel_id: str | None = None
    scope: str | None = None
    error: str | None = None
    headroom: HeadroomEvaluation | None = None
    approval: ApprovalState | None = None


# ---------------------------------------------------------------------------
# Health, Telemetry & Fonts
# ---------------------------------------------------------------------------


class HealthEngineEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    role: str
    adapter: str
    enabled: bool
    status: str
    online: bool
    active_model: str | None = None
    secret_env: str | None = None
    secret_configured: bool | None = None
    requires_human_approval: bool
    approval: ApprovalState | None = None
    active_render: FlexibleModel | None = None


class HealthCapabilities(BaseModel):
    model_config = ConfigDict(extra="allow")

    qwen_charsheet_model: str
    script_lint: bool
    page_critic: bool
    style_presets: bool
    audio_drama_dsp: bool
    series_clone: bool


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    version: str
    schema_version: int
    dot_status: str
    engines: list[HealthEngineEntry]
    koma_templates: dict[str, Any]
    template_aliases: dict[str, str]
    capabilities: HealthCapabilities


class TelemetryRecentResponse(BaseModel):
    ok: bool = True
    events: list[FlexibleModel]
    count: int


class TelemetryClearResponse(BaseModel):
    ok: bool = True
    slug: str
    removed: int


class FontsListResponse(BaseModel):
    ok: bool = True
    fonts: list[FlexibleModel]
    defaults: dict[str, str]


# ---------------------------------------------------------------------------
# Engines, Models & Onboarding
# ---------------------------------------------------------------------------


class EngineListEntry(EngineConfig):
    model_config = ConfigDict(extra="allow")

    last_probe: FlexibleModel | None = None
    approval: ApprovalState | None = None
    active_render: FlexibleModel | None = None
    secret_env: str | None = None
    secret_configured: bool | None = None
    max_refs: int | None = None
    requires_human_approval: bool = False


class EnginesListResponse(BaseModel):
    ok: bool = True
    engines: list[EngineListEntry]


class EngineResponse(BaseModel):
    ok: bool = True
    engine: EngineConfig


class EngineDeleteResponse(BaseModel):
    ok: bool = True
    deleted_id: str


class EngineProbeResultOut(FlexibleModel):
    engine_id: str
    adapter: str
    status: str
    online: bool


class EngineProbeResponse(BaseModel):
    ok: bool = True
    probe: EngineProbeResultOut


class EngineResetWedgedResponse(BaseModel):
    ok: bool = True
    engine_id: str
    wedged: bool
    probe: EngineProbeResultOut


class EngineApprovalResponse(BaseModel):
    ok: bool = True
    engine_id: str
    approval: ApprovalState
    headroom: HeadroomEvaluation | None = None
    lifecycle: FlexibleModel | None = None


class EngineApprovalRevokeResponse(BaseModel):
    ok: bool = True
    engine_id: str
    approval: ApprovalState
    lifecycle: FlexibleModel | None = None


class ModelRegistryResponse(BaseModel):
    ok: bool = True
    count: int
    models: list[FlexibleModel]


class ModelRecommendResponse(BaseModel):
    ok: bool = True
    genre: str | None = None
    vram_gb: float | None = None
    runtime: str | None = None
    engine_id: str | None = None
    recommendations: list[FlexibleModel]


class EngineModelsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    engine_id: str
    adapter: str
    status: str
    online: bool
    active_model: str | None = None
    default_model: str | None = None
    node_agent_configured: bool = False
    installed_count: int = 0
    catalog_count: int = 0
    models: list[FlexibleModel] = Field(default_factory=list)
    loras: list[FlexibleModel] = Field(default_factory=list)
    support_assets: list[FlexibleModel] = Field(default_factory=list)
    lora_installed_count: int = 0
    lora_catalog_count: int = 0
    support_count: int = 0
    catalog_source: str = "probe"
    active_downloads: list[FlexibleModel] = Field(default_factory=list)


class EngineModelDownloadsResponse(BaseModel):
    ok: bool = True
    engine_id: str
    downloads: list[FlexibleModel]


class EngineModelLoadResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    engine_id: str
    model: str
    load_mode: str
    persisted_default: bool
    note: str = ""
    npu_used: int | None = None


class EngineModelUnloadResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    engine_id: str
    unload_mode: str
    cleared_default: bool
    unloaded: list[str]
    note: str = ""
    npu_used: int | None = None


class EngineModelDownloadResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    job_id: str
    engine_id: str
    model: str
    asset_kind: str | None = None
    status: str | None = None
    queued: bool | None = None
    via: str | None = None
    bytes: int | None = None
    sha256: str | None = None
    upload: FlexibleModel | None = None
    set_as_default: bool | None = None
    companion_files: list[str] | None = None
    companions_installed: list[str] | None = None


class OnboardingProbeResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    host: FlexibleModel
    recommended_profile: str
    needs_onboarding: bool
    existing_engine_ids: list[str]
    detected_services: dict[str, FlexibleModel]
    env_keys: dict[str, FlexibleModel]
    profiles: list[FlexibleModel]


class OnboardingApplyResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    profile: str
    applied_engine_ids: list[str]
    probes: dict[str, FlexibleModel]
    project_defaults_updated: bool
    default_image_engine_id: str | None = None
    default_writer_engine_id: str | None = None


# ---------------------------------------------------------------------------
# Projects, Cast, Pages, Chat & Showrunner
# ---------------------------------------------------------------------------


class StylePresetsResponse(BaseModel):
    ok: bool = True
    presets: list[FlexibleModel]


class ProjectSummaryItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    slug: str
    title: str
    subtitle: str = ""
    issue_badge: str = "ISSUE #01"
    page_count: int
    autonomy_level: int
    updated_at: str
    created_at: str


class ProjectListResponse(BaseModel):
    ok: bool = True
    projects: list[ProjectSummaryItem]


class ProjectResponse(BaseModel):
    ok: bool = True
    project: ProjectState


class SampleProjectResponse(BaseModel):
    ok: bool = True
    created: bool
    project: ProjectState


class ProjectDeleteResponse(BaseModel):
    ok: bool = True
    deleted_slug: str


class CastMemberUpsertResponse(BaseModel):
    ok: bool = True
    profile_id: str
    cast_member: CastMember
    project: ProjectState


class PageProjectResponse(BaseModel):
    ok: bool = True
    page: Page
    project: ProjectState


class PageDeleteResponse(BaseModel):
    ok: bool = True
    deleted_page: int
    project: ProjectState


class SlotLockResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot: Slot


class DirectorChatResponse(BaseModel):
    ok: bool = True
    turn: ChatTurn
    mode: str
    model: str
    content: str
    reasoning: str | None = None
    plan_preview: ActionPlan
    project: ProjectState


class ShowrunnerTurnResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    cancelled: bool = False
    thread_id: str
    turn: ChatTurn
    plan: ActionPlan
    auto_applied: bool
    vision_attached: bool = False
    mode: str
    model: str
    steps: int
    elapsed_sec: float
    content: str
    reasoning: str | None = None
    unverified_mutation_warning: str | None = None
    story_options: list[str] = Field(default_factory=list)
    triggered_worldbook_ids: list[str] = Field(default_factory=list)
    tool_trace: list[FlexibleModel] = Field(default_factory=list)
    applied_results: list[FlexibleModel] = Field(default_factory=list)
    lint_report: FlexibleModel | None = None
    project: ProjectState


class ShowrunnerCancelResponse(BaseModel):
    ok: bool = True
    cancelled: bool
    cancelled_count: int


class ActionPlanListResponse(BaseModel):
    ok: bool = True
    plans: list[ActionPlan]


class ApprovePlanResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    plan: ActionPlan
    results: list[FlexibleModel]
    lint_report: FlexibleModel | None = None
    project: ProjectState


class RejectPlanResponse(BaseModel):
    ok: bool = True
    plan: ActionPlan
    project: ProjectState


class CancelPlanResponse(BaseModel):
    ok: bool = True
    plan_id: str
    cancelled: bool


class ChatThreadsListResponse(BaseModel):
    ok: bool = True
    threads: list[ChatThread]
    active_thread_id: str | None = None
    director_notes: str = ""


class ChatThreadResponse(BaseModel):
    ok: bool = True
    thread: ChatThread
    project: ProjectState


class ChatThreadDeleteResponse(BaseModel):
    ok: bool = True
    deleted_thread_id: str
    project: ProjectState


class ChatClearResponse(BaseModel):
    ok: bool = True
    thread_id: str
    cleared_turns: int
    expired_plan_ids: list[str]
    remaining_turns: int
    project: ProjectState


class ChatDistillResponse(BaseModel):
    ok: bool = True
    thread_id: str
    mode: str
    distilled: str
    director_notes: str
    project: ProjectState


class WorldbookPreviewResponse(BaseModel):
    ok: bool = True
    matched_entries: list[FlexibleModel] = Field(default_factory=list)
    matched_ids: list[str] = Field(default_factory=list)
    used_chars: int = 0
    max_chars: int = 3000


class ChatTurnSwipeResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    thread_id: str
    turn: ChatTurn
    plan: ActionPlan | None = None
    project: ProjectState


class CastSheetPreviewResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    profile_id: str
    engine_id: str
    engine_name: str
    model: str | None = None
    model_family: str
    sufficiency: str
    sufficiency_reason: str
    supports_reference: bool
    supports_pose_controlnet: bool
    pose_controlnet_file: str | None = None
    use_pose_controlnet: bool
    width: int
    height: int
    seed: int
    sheet_layout: str
    pose_preset: str
    art_style: str
    positive_prompt: str
    negative_prompt: str
    raw_prompt_override: bool
    reference_image_path: str | None = None
    source_fields: FlexibleModel
    warnings: list[str] = Field(default_factory=list)


class CastTurnaroundResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    profile_id: str
    engine_id: str
    model: str | None = None
    sheet_path: str
    views: list[str]
    width: int
    height: int
    warnings: list[str] = Field(default_factory=list)
    cast_member: CastMember
    project: ProjectState


class CastSheetResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    profile_id: str
    sheet_path: str
    cast_member: CastMember
    project: ProjectState
    engine_id: str | None = None
    model: str | None = None
    model_family: str | None = None
    sufficiency: str | None = None
    sufficiency_reason: str | None = None
    pose_preset: str | None = None
    pose_controlnet_used: str | None = None
    warnings: list[str] | None = None
    width: int | None = None
    height: int | None = None
    seed: int | None = None
    sheet_layout: str | None = None
    art_style: str | None = None
    positive_prompt: str | None = None
    negative_prompt: str | None = None
    qa_report: CastSheetQaReport | None = None
    auto_healed: bool | None = None
    heal_action: str | None = None


class CastSheetQaResponse(BaseModel):
    ok: bool = True
    profile_id: str
    sheet_path: str
    qa_report: CastSheetQaReport
    cast_member: CastMember
    project: ProjectState


class ScriptLintResponse(BaseModel):
    ok: bool = True
    report: ScriptLintReport
    project: ProjectState


class CloneChapterResponse(BaseModel):
    ok: bool = True
    source_slug: str
    project: ProjectState


# ---------------------------------------------------------------------------
# Pages, Exports, Jobs, Render & QA
# ---------------------------------------------------------------------------


class PageCompositeResponse(BaseModel):
    ok: bool = True
    page_number: int
    composite_path: str
    composite_url: str
    page_url: str
    panel_count: int
    panel_lettering: list[FlexibleModel]
    critic_report: PageCriticReport
    page: Page


class PageCriticResponse(BaseModel):
    ok: bool = True
    page_number: int
    critic_report: PageCriticReport
    page: Page


class PageAutoPolishResponse(BaseModel):
    ok: bool = True
    page_number: int
    before_score: int
    after_score: int
    fixes_applied: list[FlexibleModel] = Field(default_factory=list)
    snapshot_id: str | None = None
    composite_path: str
    composite_url: str
    critic_report: PageCriticReport
    page: Page


class SlotCropResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot_id: str
    panel_id: str
    render_id: str
    crop_center: list[float]
    crop_512_path: str
    crop_url: str
    slot: Slot


class LetteringNudgeResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot_id: str
    panel_id: str
    kind: Literal["balloon", "caption", "sfx"]
    item: dict[str, Any]
    previous_coords: list[float] | None = None
    base_source: str
    hint: str


class SlotsSwapResponse(BaseModel):
    ok: bool = True
    page_number: int
    swapped: list[str]
    slots: dict[str, Slot]
    aspect_warnings: list[dict[str, Any]] = Field(default_factory=list)
    composite_stale: bool = True
    snapshot_id: str | None = None
    hint: str


class SceneToneGroupReport(BaseModel):
    character_id: str
    scene_bucket: str
    panels: list[str]
    target: Literal["reference", "median"]
    reference_panel: str | None = None
    before: dict[str, Any]
    after: dict[str, Any]
    graded: bool = False
    resolved: bool | None = None
    tripped_after: list[str] = Field(default_factory=list)
    hint: str | None = None
    rejected_after: dict[str, Any] | None = None


class SceneToneSlotReport(BaseModel):
    panel: str
    page_number: int
    slot_id: str
    old_render_id: str | None = None
    new_render_id: str | None = None
    status: Literal["created", "would_create", "skipped"]
    skipped_reason: str | None = None
    group: str | None = None


class SceneToneMatchResponse(BaseModel):
    ok: bool = True
    slug: str
    dry_run: bool
    strength: float
    color_space: str
    groups: list[SceneToneGroupReport]
    unresolved_groups: int = 0
    slots: list[SceneToneSlotReport]
    created_count: int
    would_create_count: int
    skipped_count: int
    recomposited_pages: list[int]
    updated_at: str | None = None
    reminder: str


class ExportPdfResponse(BaseModel):
    ok: bool = True
    slug: str
    page_count: int
    pdf_path: str
    pdf_url: str
    page_urls: list[str]
    project: ProjectState


class ExportCbzResponse(BaseModel):
    ok: bool = True
    slug: str
    page_count: int
    cbz_path: str
    cbz_url: str
    comic_info_xml_valid: bool
    project: ProjectState


class ExportWebtoonResponse(BaseModel):
    ok: bool = True
    slug: str
    mode: str
    width: int
    slice_height: int
    total_height: int
    slice_count: int
    webtoon_zip_path: str
    webtoon_zip_url: str
    slice_paths: list[str]
    slice_urls: list[str]
    project: ProjectState


class ExportContinuityResponse(BaseModel):
    ok: bool = True
    slug: str
    panel_count: int
    rendered_panel_count: int
    continuity_sheet_path: str
    continuity_sheet_url: str
    project: ProjectState


class ActiveRenderResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot: Slot
    render: PanelRender
    recomposited: bool
    composite_url: str | None = None
    project: ProjectState


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    job_id: str
    kind: str
    status: str
    slug: str = ""
    slot_id: str | None = None
    panel_id: str | None = None
    page_number: int | None = None
    profile_id: str | None = None
    location_id: str | None = None
    engine_id: str | None = None
    elapsed_s: float = 0.0
    progress_pct: float = 0.0
    stage: str = "queued"
    detail: str = ""
    approval_needed: bool = False
    result: FlexibleModel | None = None
    error: str | None = None


class JobCancelResponse(BaseModel):
    ok: bool = True
    job_id: str
    status: str | None = None
    cancelled: bool
    cancelled_streams: int


class SlotRenderResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot: Slot
    render: PanelRender
    generated_cast_sheets: list[FlexibleModel] = Field(default_factory=list)


class SlotInpaintResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot: Slot
    render: PanelRender


class InpaintPreviewResponse(BaseModel):
    """Read-only inpaint mask dry run (``POST .../inpaint/preview``): nothing rendered or queued."""

    ok: bool = True
    dry_run: bool = True
    slot_id: str
    panel_id: str
    page_number: int
    render_id: str
    image_path: str
    image_size: list[int]
    aligned_size: list[int]
    masked: bool
    mask_source: str
    region_resolved: Any = None
    region_requested: Any = None
    mask_size: list[int] | None = None
    mask_active_pixels: int
    mask_bbox_px: list[int] | None = None
    would_pass_directive5: bool
    directive5_error: str | None = None
    slot_locked: bool = False
    requires_override_locked: bool = False
    mask_png_b64: str | None = None


class WaiverResponse(BaseModel):
    ok: bool = True
    waiver: Waiver


class WaiverListResponse(BaseModel):
    ok: bool = True
    waivers: list[Waiver]


class WaiverDeleteResponse(BaseModel):
    ok: bool = True
    removed: Waiver


class SlotQaResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot_id: str
    render_id: str
    qa_report: VlmQaReport
    rerolled: bool
    attempts: int
    reroll_history: list[FlexibleModel] = Field(default_factory=list)
    slot: Slot
    project: ProjectState


class SlotAutofixResponse(BaseModel):
    ok: bool = True
    page_number: int
    slot_id: str
    kept_candidate: bool
    previous_score: int
    new_score: int
    previous_render_id: str | None = None
    candidate_render_id: str | None = None
    final_render_id: str | None = None
    applied_fixes: list[str] = Field(default_factory=list)
    qa_report: VlmQaReport
    slot: Slot
    project: ProjectState


# ---------------------------------------------------------------------------
# Longform Chapters & Locations
# ---------------------------------------------------------------------------


class ChapterStatusResponse(BaseModel):
    ok: bool = True
    slug: str
    job: ChapterProductionJob | None = None


class ChapterJobResponse(BaseModel):
    ok: bool = True
    slug: str
    job: ChapterProductionJob


class ChapterStartResponse(BaseModel):
    ok: bool = True
    slug: str
    job: ChapterProductionJob
    lint_report: ScriptLintReport | None = None


class LocationsListResponse(BaseModel):
    ok: bool = True
    slug: str
    locations: dict[str, LocationProfile]


class LocationUpsertResponse(BaseModel):
    ok: bool = True
    slug: str
    location: LocationProfile
    project: ProjectState


class LocationDeleteResponse(BaseModel):
    ok: bool = True
    slug: str
    deleted_location_id: str
    project: ProjectState


class LocationSheetResponse(BaseModel):
    ok: bool = True
    location_id: str
    engine_id: str
    model: str | None = None
    image_path: str
    width: int
    height: int
    project: ProjectState


class ChapterOutlineResponse(BaseModel):
    ok: bool = True
    slug: str
    chapter_outline: list[ChapterSceneBeat]


class ChapterOutlinePutResponse(BaseModel):
    ok: bool = True
    slug: str
    chapter_outline: list[ChapterSceneBeat]
    project: ProjectState


class ContinuityResponse(BaseModel):
    ok: bool = True
    slug: str
    continuity: ContinuityState


class ContinuityPutResponse(BaseModel):
    ok: bool = True
    slug: str
    continuity: ContinuityState
    project: ProjectState


# ---------------------------------------------------------------------------
# Audio Drama Playback
# ---------------------------------------------------------------------------


class PlaybackScriptResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    title: str
    voice_mode: str
    reading_direction: str
    tts_model: str | None = None
    tts_engine_id: str | None = None
    beat_count: int
    spoken_count: int
    cached_count: int
    estimated_duration_sec: float
    default_music_theme: str | None = None
    ambient_beds: dict[str, FlexibleModel | str] = Field(default_factory=dict)
    music_beds: dict[str, FlexibleModel | str] = Field(default_factory=dict)
    beats: list[FlexibleModel] = Field(default_factory=list)


class PlaybackSynthesizeResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    beat_id: str
    audio_url: str | None = None
    ambient_bed_url: str | None = None
    music_bed_url: str | None = None
    cache_key: str | None = None
    duration_sec: float | None = None
    cached: bool | None = None
    engine_id: str | None = None
    model: str | None = None
    voice: str | None = None
    fallback_mode: str | None = None
    warning: str | None = None
    results: list[FlexibleModel] = Field(default_factory=list)


class VoicePreviewResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    cache_key: str
    style: str
    audio_url: str | None = None
    duration_sec: float | None = None
    cached: bool
    engine_id: str | None = None
    model: str | None = None
    voice: str | None = None
    fallback_mode: str | None = None
    warning: str | None = None


class AutoCastVoicesResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    narrator_voice_description: str = ""
    cast_voices: dict[str, str] = Field(default_factory=dict)
    cast_voice_ids: dict[str, str] = Field(default_factory=dict)
    model: str | None = None
    project: ProjectState


class ExportAudioDramaResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    audio_path: str
    audio_url: str
    duration_sec: float
    beat_count: int
    spoken_count: int
    sfx_count: int
    sample_rate: int = 24000
    channels: int = 2
    stereo: bool = True
    reverb_amount: float = 0.18
    include_music: bool = False
    music_gain: float = 0.0
    music_theme: str | None = None
    spatial_panned_beats: int = 0
    page_numbers: list[int] | None = None
    mix_analysis: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class ExportMotionComicResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    video_path: str
    video_url: str
    poster_path: str | None = None
    poster_url: str | None = None
    srt_path: str | None = None
    srt_url: str | None = None
    vtt_path: str | None = None
    vtt_url: str | None = None
    subtitle_cue_count: int = 0
    page_numbers: list[int] | None = None
    audio_path: str
    audio_url: str
    duration_sec: float
    width: int
    height: int
    fps: int
    frame_count: int
    size_bytes: int
    aspect_ratio: str
    burn_subtitles: bool = False
    include_title_card: bool = False
    title_card_sec: float = 0.0
    beat_count: int
    spoken_count: int
    sfx_count: int
    stereo: bool = True
    reverb_amount: float = 0.18
    include_music: bool = False
    music_gain: float = 0.0
    music_theme: str | None = None
    mix_analysis: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)


class ExportEpisodeReelResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    chapter_slugs: list[str] = Field(default_factory=list)
    chapter_count: int
    chapters: list[FlexibleModel] = Field(default_factory=list)
    video_path: str
    video_url: str
    poster_path: str | None = None
    poster_url: str | None = None
    srt_path: str | None = None
    srt_url: str | None = None
    vtt_path: str | None = None
    vtt_url: str | None = None
    subtitle_cue_count: int = 0
    duration_sec: float
    width: int
    height: int
    fps: int
    size_bytes: int
    aspect_ratio: str
    include_chapter_bumpers: bool = True
    include_music: bool = True
    mix_analysis: dict[str, Any] | None = None


class AudioCatalogResponse(BaseModel):
    ok: bool = True
    sfx_categories: list[str] = Field(default_factory=list)
    ambient_beds: list[str] = Field(default_factory=list)
    music_themes: list[FlexibleModel] = Field(default_factory=list)
    lyria_available: bool = False
    lyria_models: list[str] = Field(default_factory=list)


class LyriaScoreTrackResult(BaseModel):
    ok: bool = True
    page_number: int | None = None
    theme: str
    rel_path: str
    audio_url: str
    duration_sec: float = 0.0
    cached: bool = False
    model: str
    source: str = "lyria"
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None


class GenerateLyriaScoreResponse(BaseModel):
    ok: bool = True
    slug: str
    model: str
    generated_count: int = 0
    skipped_cached_count: int = 0
    tracks: list[LyriaScoreTrackResult] = Field(default_factory=list)


class StoryboardBuildResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    dry_run: bool = False
    applied_style_preset: str | None = None
    pages_storyboarded: int
    pages: list[FlexibleModel] = Field(default_factory=list)
    storyboard_warnings: list[str] = Field(default_factory=list)
    honored_story_spine: bool = False
    honored_page_beats: int = 0
    silent_slot_count: int = 0
    project: ProjectState | None = None


class IssueAutoPolishResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    pages_polished: int
    page_numbers: list[int] = Field(default_factory=list)
    total_fixes: int = 0
    total_ocr_fixes: int = 0
    all_passed: bool = False
    min_score: int = 0
    avg_score: float = 0.0
    pages: list[FlexibleModel] = Field(default_factory=list)
    project: ProjectState


class ExportAllIssueResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    page_count: int
    formats_exported: list[str] = Field(default_factory=list)
    pdf: dict[str, Any] | None = None
    cbz: dict[str, Any] | None = None
    webtoon: dict[str, Any] | None = None
    continuity: dict[str, Any] | None = None
    audio_drama: dict[str, Any] | None = None
    motion_comic: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    project: ProjectState


class ProjectDiagnosticsResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    title: str
    subtitle: str = ""
    render_mode: str = "color"
    reading_direction: str = "ltr"
    style_preset: str | None = None
    autonomy_level: int = 2
    telemetry_enabled: bool = True
    readiness_score: int = 0
    status: str = "draft"
    cast_sheets: str = "0/0"
    location_sheets: str = "0/0"
    slots_rendered: str = "0/0"
    slots_qa_passed: str = "0/0"
    ocr_warning_count: int = 0
    cast: dict[str, Any] = Field(default_factory=dict)
    locations: dict[str, Any] = Field(default_factory=dict)
    pages: list[FlexibleModel] = Field(default_factory=list)
    continuity: dict[str, Any] = Field(default_factory=dict)
    audio: dict[str, Any] | None = None
    active_jobs: list[FlexibleModel] = Field(default_factory=list)
    exports: dict[str, Any] = Field(default_factory=dict)
    issues_total: int = 0
    issues: list[FlexibleModel] = Field(default_factory=list)


class SlotShootoutResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    page_number: int
    slot_id: str
    panel_id: str
    shared_seed: int
    candidate_count: int
    succeeded_count: int
    recommended_winner_render_id: str | None = None
    candidates: list[FlexibleModel] = Field(default_factory=list)
    slot: Slot
    project: ProjectState


class SlotShootoutPromoteResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    page_number: int
    slot_id: str
    render: PanelRender
    applied_style_preset: str | None = None
    pinned_model: str | None = None
    composite_url: str
    slot: Slot
    project: ProjectState


class CastVoiceRefResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    cast_id: str
    voice_ref_audio_path: str | None = None
    voice_ref_audio_url: str | None = None
    voice_ref_text: str = ""
    size_bytes: int = 0
    content_type: str | None = None
    project: ProjectState


class WritersRoomSlopAuditData(BaseModel):
    model_config = ConfigDict(extra="allow")

    passed: bool = True
    slop_issue_count: int = 0
    balloon_count: int = 0
    caption_count: int = 0
    interior_slot_count: int = 0
    silent_slot_count: int = 0
    silent_panel_pct: float = 0.0
    median_words_per_balloon: float = 0.0
    mean_words_per_balloon: float = 0.0
    issues: list[FlexibleModel] = Field(default_factory=list)


class WritersRoomSlopAuditResponse(BaseModel):
    ok: bool = True
    slug: str
    audit: WritersRoomSlopAuditData


class WritersRoomStoryAuditResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    used_llm: bool = False
    engine_id: str | None = None
    model: str | None = None
    combined_score: int = 0
    clarity_score: int | None = None
    naturalness_score: int | None = None
    passed: bool = False
    deterministic: FlexibleModel
    cold_reader: FlexibleModel | None = None
    story_spine: FlexibleModel | None = None
    page_beats: list[FlexibleModel] = Field(default_factory=list)


class WritersRoomSpineResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    generated_by_llm: bool = False
    dry_run: bool = False
    engine_id: str | None = None
    model: str | None = None
    story_spine: FlexibleModel | None = None
    page_beats: list[FlexibleModel] = Field(default_factory=list)
    project: ProjectState | None = None


class WritersRoomRewriteResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool = True
    slug: str
    dry_run: bool = False
    deterministic_only: bool = False
    pipeline_mode: str = "standard"
    fast_local: bool = False
    passes_executed: list[str] = Field(default_factory=list)
    engine_id: str | None = None
    model: str | None = None
    editor_passes_run: int = 0
    updated_slots: int = 0
    merged_ellipsis_splits: int = 0
    converted_narrator_leaks: int = 0
    before: WritersRoomSlopAuditData
    after: WritersRoomSlopAuditData
    coherence_before: FlexibleModel | None = None
    coherence_after: FlexibleModel | None = None
    cold_reader_after: FlexibleModel | None = None
    story_spine: FlexibleModel | None = None
    page_beats: list[FlexibleModel] | None = None
    proposed_pages: list[FlexibleModel] | None = None
    project: ProjectState | None = None


# ---------------------------------------------------------------------------
# MCP Discovery
# ---------------------------------------------------------------------------


class McpDiscoveryResponse(BaseModel):
    ok: bool = True
    protocol: str
    transport: str
    endpoint: str
    llms_txt: str
    version: str
    tools_count: int
    tools: list[str]

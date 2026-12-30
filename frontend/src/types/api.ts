export type KomaTemplateId =
  | "establishing_5panel"
  | "turning_point_4panel"
  | "escalation_hero_insets"
  | "climax_resolution_spread"
  | "chapter_cover_splash"
  | "dialogue_duel_5panel"
  | "domino_contagion_insets"
  | "harem_ensemble_spread"
  | "front_cover_hero"
  | "back_cover_dossier"
  | "widescreen_3tier_cinema"
  | "splash_hero_2beat"
  | "asymmetric_6panel_grid"
  | "vertical_drop_3panel"
  | "silent_decompression_4panel"
  | "inset_bleed_reveal_3panel"
  | "full_bleed_splash_1panel"
  | "manga_4koma_strip"
  | "diagonal_shonen_clash_5panel"
  | "cinematic_9panel_grid"
  | "l_shape_anchor_4panel"
  | "panorama_and_beats_5panel"
  | "dual_parallel_split_6panel"
  | "spotlight_center_5panel"
  | "manga_action_slash_4panel"
  | "character_spotlight_3panel"
  | "dramatic_reveal_triptych_3panel"
  | "kinetic_shatter_6panel"
  | "golden_spiral_5panel"
  | "cinematic_flashback_4panel"
  | "cinema_anamorphic_4tier"
  | "radial_impact_5panel";

export type PanelType = "character" | "environment";
export type ShotScale =
  | "wide_shot"
  | "medium_shot"
  | "medium_close_up"
  | "close_up"
  | "extreme_close_up";

export type SlotApprovalState = "draft" | "approved";
export type ApprovalScope = "none" | "panel" | "batch" | "window";
export type AutonomyLevel = 1 | 2 | 3 | 4 | 5;
export type WritingPacingMode = "co_write" | "full_issue";
export type EngineRole = "image" | "writer" | "both" | "tts";
export type AdapterType =
  | "blueprint"
  | "draw_things_grpc"
  | "comfyui"
  | "tiiny_ai"
  | "openai_image"
  | "runpod_serverless"
  | "fal_ai"
  | "gemini_image"
  | "lm_studio"
  | "ollama"
  | "openai_compat"
  | "openrouter"
  | "mlx_local"
  | "kokoro_tts"
  | "qwen3_tts"
  | "openai_tts"
  | "elevenlabs_tts"
  | "gemini_tts";

export type EngineStatus =
  | "online"
  | "degraded"
  | "offline"
  | "approval_needed"
  | "wedged"
  | "unknown";

export type DotStatus = "online" | "degraded" | "offline" | "approval_needed";

export type CanvasMode = "view" | "letter" | "mask";
export type StudioView = "canvas" | "director";
export type RenderMode = "color" | "bw_manga";
export type ReadingDirection = "ltr" | "rtl";
export type BalloonStyle = "speech" | "thought" | "shout" | "whisper";

export type NormPoint = [number, number];
export type NormRect = [number, number, number, number];

export interface Balloon {
  id: string;
  speaker: string;
  text: string;
  style?: BalloonStyle;
  position: string;
  coords: NormRect | null;
  lock_coords: boolean;
  tail_target: NormPoint | null;
  linked_to?: string | null;
  cross_gutter?: boolean;
}

export interface Caption {
  id: string;
  text: string;
  position: string;
  coords: NormRect | null;
  lock_coords: boolean;
  cross_gutter?: boolean;
}

export type SfxStyle =
  | "auto"
  | "classic_burst"
  | "impact_burst"
  | "kinetic_slant"
  | "neon_glow"
  | "noir_ink"
  | "whisper_float";

export interface SfxItem {
  id: string;
  text: string;
  position: string;
  coords: NormPoint | null;
  color: string;
  outline_color: string;
  angle?: number;
  sfx_style?: SfxStyle;
  scale?: number;
  curve?: number;
  cross_gutter?: boolean;
}

export interface VlmQaReport {
  passed?: boolean;
  pass?: boolean;
  score: number;
  vlm_mode: string;
  vlm_model: string | null;
  vlm_warning: string | null;
  finger_anatomy_ok: boolean;
  facial_coherence_ok: boolean;
  prompt_adherence_ok: boolean;
  identity_match_ok: boolean;
  width: number;
  height: number;
  latent_aligned_64px: boolean;
  mean_luma: number;
  std_luma: number;
  edge_energy: number;
  face_bbox: NormRect | null;
  eye_band_bbox: NormRect | null;
  all_face_bboxes: NormRect[];
  all_eye_band_bboxes: NormRect[];
  tail_target: NormPoint | null;
  face_detection_method: string | null;
  face_confidence: number | null;
  recommended_crop_center: NormPoint;
  ocr_baked_text_detected?: boolean;
  ocr_detected_texts?: string[];
  ocr_boxes?: NormRect[];
  ocr_model?: string | null;
  defects: string[];
  reroll_recommended: boolean;
  notes: string;
  created_at?: string;
}

export function isQaPassed(qa: VlmQaReport | null | undefined): boolean {
  return Boolean(qa && (qa.passed ?? qa.pass ?? false));
}

export function isVlmAudited(qa: VlmQaReport | null | undefined): boolean {
  if (!qa) return false;
  if (qa.vlm_mode === "deterministic_local") return false;
  if (qa.vlm_mode === "vision_critic") return true;
  return Boolean(qa.vlm_model && qa.vlm_model.trim().length > 0);
}

export interface DossierField {
  label: string;
  value: string;
}

export interface CoverMeta {
  cover_title: string;
  cover_subtitle: string;
  issue_badge: string;
  tagline: string;
  credits: string;
  synopsis: string;
  dossier_subject: string;
  dossier_fields: DossierField[];
  colophon: string;
  barcode_code: string;
  accent_color: string;
  hide_inset: boolean;
}

export interface PanelRender {
  render_id: string;
  image_path: string;
  crop_512_path: string | null;
  width: number;
  height: number;
  seed: number;
  engine_id: string;
  model: string;
  sampler: string;
  steps: number;
  cfg_scale: number;
  is_inpaint: boolean;
  qa_report: VlmQaReport | null;
  resolved_cast_ids?: string[];
  reference_images_used?: string[];
  compiled_prompt?: string;
  compiled_negative_prompt?: string;
  used_reference_labels?: string[];
  cast_wardrobe_override_mode?: Record<string, string>;
  style_preset?: string | null;
  shootout_label?: string | null;
  derived_from?: string | null;
  postprocess?: string | null;
  created_at: string;
}

export interface LoraSpec {
  file: string;
  weight: number;
  mode?: "all" | "base" | "refiner";
}

export interface Slot {
  slot_id: string;
  panel_id: string;
  panel_type: PanelType;
  shot_scale: ShotScale;
  chunks: [string, string, string, string];
  negative_prompt: string;
  character_profile_ids: string[];
  character_states?: Record<string, string>;
  reference_images: string[];
  lora_name: string | null;
  lora_strength: number;
  loras?: LoraSpec[];
  crop_center: NormPoint;
  location_id?: string | null;
  approval_state: SlotApprovalState;
  locked: boolean;
  active_render_id: string | null;
  renders: PanelRender[];
  balloons: Balloon[];
  captions: Caption[];
  sfx: SfxItem[];
  breakout_edges?: Array<"top" | "bottom" | "left" | "right">;
  breakout_strength?: number;
  breakout_mask_path?: string | null;
  seed: number | null;
  engine_id: string | null;
  model: string | null;
  sampler: string | null;
  steps: number | null;
  cfg_scale: number | null;
  clip_skip: number | null;
  shift: number | null;
}

export interface PageSnapshot {
  snapshot_id: string;
  created_at: string;
  reason: "template_switch" | "manual" | "slot_batch_edit" | "showrunner_apply";
  template_id: KomaTemplateId;
  scene_header: string;
  cover_meta: CoverMeta | null;
  slots: Record<string, Slot>;
}

export interface PageCriticIssue {
  code: string;
  severity: "error" | "warning";
  slot_id: string | null;
  message: string;
  details: Record<string, unknown>;
}

export interface PageCriticReport {
  passed: boolean;
  score: number;
  mode: string;
  vlm_model: string | null;
  balloon_face_ok: boolean;
  tail_starburst_bounds_ok: boolean;
  reading_order_ok: boolean;
  sfx_spelling_ok: boolean;
  cross_panel_consistency_ok: boolean;
  issues: PageCriticIssue[];
  notes: string;
  created_at?: string;
}

export interface Page {
  page_number: number;
  template_id: KomaTemplateId;
  scene_header: string;
  music_theme?: string | null;
  cover_meta: CoverMeta | null;
  composite_path: string | null;
  critic_report?: PageCriticReport | null;
  dynamic_gutter_crossing?: boolean;
  slots: Record<string, Slot>;
  snapshots: PageSnapshot[];
}

export type CastSheetLayout = "auto" | "portrait" | "square" | "turnaround";
export type CastSheetPosePreset = "a_pose" | "relaxed_standing" | "dynamic";

export interface CastSheetQaReport {
  passed: boolean;
  score: number;
  vlm_mode: string;
  vlm_model?: string | null;
  vlm_warning?: string | null;
  effective_layout?: string | null;
  figure_count?: number | null;
  row_count?: number | null;
  cv_figure_count?: number | null;
  cv_row_count?: number | null;
  layout_ok: boolean;
  studio_background_ok: boolean;
  full_body_ok: boolean;
  trait_adherence_ok: boolean;
  hair_lock_ok?: boolean;
  palette_lock_ok?: boolean;
  artifact_blotch_free_ok?: boolean;
  trait_checklist?: Record<string, boolean>;
  view_consistency_ok: boolean;
  art_quality_ok: boolean;
  width: number;
  height: number;
  studio_bg_cv_ok: boolean;
  defects: string[];
  reroll_recommended: boolean;
  notes: string;
  sheet_path?: string | null;
  auto_healed?: boolean;
  heal_action?: string | null;
  created_at?: string;
}

export interface CastWardrobeState {
  id: string;
  label: string;
  wardrobe: string;
  accessories: string;
  sheet_notes: string;
  sheet_paths: string[];
  latest_sheet_qa?: CastSheetQaReport | null;
}

export interface CastMember {
  id: string;
  name: string;
  canonical_hair_lock: string;
  palette_locks?: string[];
  negative_hair_bans: string[];
  default_wardrobe: string;
  accessories: string;
  voice_description?: string;
  voice_id?: string | null;
  voice_speed?: number;
  voice_engine_id?: string | null;
  voice_exaggeration?: number;
  voice_cfg_weight?: number;
  voice_ref_audio_path?: string | null;
  voice_ref_text?: string;
  archetype?: string;
  personality?: string;
  speech_style?: string;
  cadence?: string;
  subtext_avoidance?: string;
  verbal_habits?: string[];
  never_says?: string[];
  sample_lines?: string[];
  relationships?: string;
  lora_name: string | null;
  lora_strength: number;
  art_style?: string;
  sheet_layout?: CastSheetLayout;
  sheet_pose?: CastSheetPosePreset;
  sheet_notes?: string;
  sheet_engine_id?: string | null;
  sheet_model?: string | null;
  sheet_generation_count?: number;
  sheet_paths: string[];
  variant_sheets: Record<string, string[]>;
  wardrobe_states?: Record<string, CastWardrobeState>;
  latest_sheet_qa?: CastSheetQaReport | null;
}

export interface CastSheetRequest {
  image_path?: string | null;
  generate?: boolean;
  state_id?: string | null;
  engine_id?: string | null;
  model?: string | null;
  use_qwen_charsheet?: boolean;
  seed?: number | null;
  sheet_layout?: CastSheetLayout | null;
  pose_preset?: CastSheetPosePreset | null;
  use_pose_controlnet?: boolean | null;
  allow_insufficient_override?: boolean;
  art_style?: string | null;
  sheet_notes?: string | null;
  custom_prompt?: string | null;
  custom_negative?: string | null;
  width?: number | null;
  height?: number | null;
  reference_image_path?: string | null;
  member_override?: Partial<CastMember> | null;
  auto_qa?: boolean;
  auto_heal?: boolean;
  max_heal_attempts?: number;
  use_vlm_qa?: boolean;
}

export interface ToolTraceEntry {
  name: string;
  ok: boolean;
  summary: string;
}

export type WorldbookCategory =
  | "world_rule"
  | "faction"
  | "location"
  | "relationship"
  | "prop"
  | "tone";

export interface WorldbookEntry {
  id: string;
  title: string;
  category: WorldbookCategory;
  keywords: string[];
  always_on: boolean;
  enabled: boolean;
  priority: number;
  content: string;
}

export interface AuthorsNoteConfig {
  content: string;
  enabled: boolean;
  depth: number;
  plain_text_only: boolean;
}

export interface ChatTurnSwipe {
  content: string;
  reasoning: string | null;
  model: string | null;
  engine_id: string | null;
  mode: string | null;
  elapsed_sec: number | null;
  plan_id: string | null;
  tool_trace: ToolTraceEntry[];
  story_options?: string[];
  triggered_worldbook_ids?: string[];
  unverified_mutation_warning?: string | null;
  created_at: string;
}

export interface ChatTurn {
  turn_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  model: string | null;
  engine_id: string | null;
  mode: string | null;
  elapsed_sec: number | null;
  reasoning: string | null;
  tool_trace: ToolTraceEntry[];
  plan_id: string | null;
  unverified_mutation_warning?: string | null;
  story_options?: string[];
  triggered_worldbook_ids?: string[];
  swipes?: ChatTurnSwipe[];
  active_swipe_index?: number;
  created_at: string;
}

export interface ChatThread {
  thread_id: string;
  title: string;
  messages: ChatTurn[];
  created_at: string;
  updated_at: string;
}

export type ActionKind =
  | "edit_metadata"
  | "edit_cast"
  | "edit_text_prompt"
  | "edit_layout"
  | "render_empty_or_draft"
  | "reroll_render"
  | "batch_multi_page"
  | "vlm_auto_reroll"
  | "manage_engine_model";

export type ActionPlanStatus =
  | "proposed"
  | "approved"
  | "applied"
  | "rejected"
  | "expired";

export interface PlannedAction {
  action_id: string;
  kind: ActionKind;
  target_page: number | null;
  target_slot_id: string | null;
  targets_locked_or_approved: boolean;
  requires_protected_node: boolean;
  summary: string;
  diff_preview: Record<string, unknown>;
  tool_name: string;
  tool_args: Record<string, unknown>;
}

export interface ActionPlan {
  plan_id: string;
  summary: string;
  autonomy_level: AutonomyLevel;
  actions: PlannedAction[];
  requires_approval: boolean;
  approval_reasons: string[];
  status: ActionPlanStatus;
  created_at: string;
}

export type ChapterPacingMode =
  | "decompressed"
  | "dialogue"
  | "action"
  | "montage"
  | "splash";

export interface LocationProfile {
  id: string;
  name: string;
  visual_description: string;
  lighting_mood: string;
  ambient_mood?: string;
  art_style: string;
  sheet_paths: string[];
  notes: string;
}

export interface ChapterSceneBeat {
  scene_id: string;
  act: number;
  title: string;
  page_start: number;
  page_end: number;
  location_id: string | null;
  character_ids: string[];
  dramatic_goal: string;
  pacing_mode: ChapterPacingMode;
  beat_summary: string;
}

export interface ContinuityState {
  current_time_of_day: string;
  weather: string;
  active_location_id: string | null;
  character_states: Record<string, string>;
  plot_facts: string[];
  last_updated_page: number;
}

export type PageChromeBorderStyle =
  | "clean_ink"
  | "noir_heavy"
  | "neon_tech"
  | "sleek_editorial"
  | "rough_heavy"
  | "storybook_frame"
  | "rounded_thin"
  | "european_clean"
  | "woodblock_double"
  | "riso_offset"
  | "vintage_ink"
  | "gallery_matte"
  | "brush_raw"
  | "nouveau_gilded"
  | "pixel_bevel"
  | "shadowbox_cut"
  | "stained_glass_lead"
  | "cyanotype_grid"
  | "woodcut_carved"
  | "clay_diorama"
  | "art_deco_gilded"
  | "charcoal_deckle"
  | "vaporwave_chrome"
  | "codex_filigree";

export type PrintFinishMode =
  | "none"
  | "auto"
  | "bw_screentone"
  | "risograph_overprint"
  | "vintage_ben_day"
  | "retro_ova_halation"
  | "ukiyoe_washi"
  | "sumie_ink_wash"
  | "gouache_canvas"
  | "pixel_crisp"
  | "cathedral_glow"
  | "cyanotype_print"
  | "woodcut_relief"
  | "miniature_tiltshift"
  | "gold_foil_emboss"
  | "charcoal_vellum"
  | "vhs_chromatic_bloom"
  | "gilded_parchment";

export interface PageChromeConfig {
  header_accent_color: string;
  header_bg_color: string;
  border_color: string;
  gutter_color: string;
  border_width: number;
  border_style: PageChromeBorderStyle;
  print_finish?: PrintFinishMode;
}

export interface StylePreferredLora {
  file: string;
  weight: number;
  arch_group?: string;
  trigger?: string;
}

export interface StylePresetInfo {
  id: string;
  label: string;
  description: string;
  keywords: string[];
  dialogue_font: string;
  sfx_font: string;
  title_font: string;
  render_mode: RenderMode;
  reading_direction: ReadingDirection;
  page_chrome: PageChromeConfig;
  cover_accent_color: string;
  sfx_color?: string;
  sfx_outline_color?: string;
  default_sfx_style?: SfxStyle;
  paper_tint_hint?: string;
  preferred_loras?: StylePreferredLora[];
  negative_style_guard?: string;
  visual_dna: string;
}

export interface ScriptLintIssue {
  code: string;
  severity: "blocking" | "warning" | "cleaned";
  location: string;
  message: string;
  auto_cleaned: boolean;
  before: string | null;
  after: string | null;
}

export interface ScriptLintReport {
  passed: boolean;
  auto_cleaned_count: number;
  blocking_count: number;
  warning_count: number;
  issues: ScriptLintIssue[];
}

export interface CloneNextChapterRequest {
  new_slug?: string | null;
  title?: string | null;
  subtitle?: string;
  issue_badge?: string | null;
  synopsis?: string;
  page_count?: number;
  include_covers?: boolean;
  initial_template?: KomaTemplateId | string;
  carry_character_states?: boolean;
  wardrobe_updates?: Record<string, string>;
}

export type ChapterJobStage =
  | "idle"
  | "writers_room"
  | "cast_sheets"
  | "location_sheets"
  | "greenlight_checkpoint"
  | "render_pages"
  | "qa_and_autofix"
  | "composite_pages"
  | "page_critic"
  | "synthesize_audio"
  | "export_pdf"
  | "completed";

export type ChapterJobStatus =
  | "idle"
  | "running"
  | "paused"
  | "paused_approval"
  | "paused_greenlight"
  | "completed"
  | "failed"
  | "cancelled";

export interface ChapterProductionJob {
  job_id: string;
  slug: string;
  status: ChapterJobStatus;
  stage: ChapterJobStage;
  routing_mode: "hybrid" | "project_default";
  engine_id: string | null;
  cast_sheet_model?: string | null;
  greenlight_checkpoint?: boolean;
  greenlight_approved?: boolean;
  auto_clean_script?: boolean;
  strict_lint?: boolean;
  audit_existing_cast_sheets?: boolean | null;
  pipeline_mode?: "overlapped" | "sequential";
  run_writers_room?: boolean;
  writers_room_engine_id?: string | null;
  run_qa: boolean;
  max_autofix_per_slot: number;
  run_audio: boolean;
  export_pdf: boolean;
  force_rerender: boolean;
  page_start: number | null;
  page_end: number | null;
  total_steps: number;
  completed_steps: number;
  current_page: number | null;
  current_slot_id: string | null;
  current_model: string | null;
  current_message: string;
  completed_slots: string[];
  qa_audited_slots: string[];
  qa_autofixed_slots: string[];
  qa_warnings: string[];
  pipelined_qa_count?: number;
  hot_vram_autofix_count?: number;
  pipelined_tts_count?: number;
  lint_warnings?: string[];
  page_critic_reports?: Record<number, PageCriticReport>;
  paused_reason: string | null;
  paused_engine_id: string | null;
  error: string | null;
  started_at: string;
  updated_at: string;
  finished_at: string | null;
}

export interface ChapterStartRequest {
  routing_mode?: "hybrid" | "project_default";
  engine_id?: string | null;
  cast_sheet_model?: string | null;
  greenlight_checkpoint?: boolean;
  pipeline_mode?: "overlapped" | "sequential";
  auto_clean_script?: boolean;
  strict_lint?: boolean;
  audit_existing_cast_sheets?: boolean | null;
  run_writers_room?: boolean;
  writers_room_engine_id?: string | null;
  run_qa?: boolean;
  max_autofix_per_slot?: number;
  run_audio?: boolean;
  export_pdf?: boolean;
  force_rerender?: boolean;
  page_start?: number | null;
  page_end?: number | null;
}

export interface ProjectState {
  schema_version: 1;
  slug: string;
  title: string;
  subtitle: string;
  issue_badge: string;
  synopsis: string;
  autonomy_level: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  default_image_engine_id: string | null;
  default_writer_engine_id: string | null;
  default_tts_engine_id?: string | null;
  cast_sheet_engine_id?: string | null;
  cast_sheet_model?: string | null;
  cast: Record<string, CastMember>;
  locations?: Record<string, LocationProfile>;
  chapter_outline?: ChapterSceneBeat[];
  continuity?: ContinuityState;
  pages: Page[];
  director_notes?: string;
  worldbook?: WorldbookEntry[];
  worldbook_max_chars?: number;
  authors_note?: AuthorsNoteConfig;
  suggest_story_options?: boolean;
  render_mode?: RenderMode;
  reading_direction?: ReadingDirection;
  narrator_voice_description?: string;
  telemetry_enabled?: boolean;
  dialogue_font?: string;
  sfx_font?: string;
  title_font?: string;
  style_preset?: string | null;
  page_chrome?: PageChromeConfig;
  tone_harmonization?: boolean;
  parent_project_slug?: string | null;
  series_chapter_number?: number;
  chat_history: ChatTurn[];
  chat_threads?: ChatThread[];
  active_thread_id?: string | null;
  action_plans?: ActionPlan[];
  pdf_path: string | null;
  cbz_path?: string | null;
  webtoon_zip_path?: string | null;
  webtoon_slice_paths?: string[];
  continuity_sheet_path: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProjectCreateRequest {
  slug?: string;
  title: string;
  subtitle?: string;
  issue_badge?: string;
  synopsis?: string;
  autonomy_level?: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  default_image_engine_id?: string | null;
  default_writer_engine_id?: string | null;
  default_tts_engine_id?: string | null;
  cast_sheet_engine_id?: string | null;
  cast_sheet_model?: string | null;
  initial_template?: KomaTemplateId;
  page_count?: number;
  include_covers?: boolean;
  render_mode?: RenderMode;
  reading_direction?: ReadingDirection;
  narrator_voice_description?: string;
  telemetry_enabled?: boolean;
  dialogue_font?: string;
  sfx_font?: string;
  title_font?: string;
  style_preset?: string | null;
  page_chrome?: Partial<PageChromeConfig> | null;
  tone_harmonization?: boolean;
}

export interface ProjectPatchRequest {
  title?: string;
  subtitle?: string;
  issue_badge?: string;
  synopsis?: string;
  autonomy_level?: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  default_image_engine_id?: string | null;
  default_writer_engine_id?: string | null;
  default_tts_engine_id?: string | null;
  cast_sheet_engine_id?: string | null;
  cast_sheet_model?: string | null;
  director_notes?: string;
  render_mode?: RenderMode;
  reading_direction?: ReadingDirection;
  narrator_voice_description?: string;
  telemetry_enabled?: boolean;
  dialogue_font?: string;
  sfx_font?: string;
  title_font?: string;
  style_preset?: string | null;
  page_chrome?: Partial<PageChromeConfig> | null;
  tone_harmonization?: boolean;
  active_thread_id?: string;
  cast?: Record<string, CastMember>;
}

export interface ProjectSummary {
  slug: string;
  title: string;
  subtitle: string;
  issue_badge: string;
  page_count: number;
  autonomy_level: AutonomyLevel;
  updated_at: string;
  created_at: string;
}

export interface KomaSlotMeta {
  slot_id: string;
  role: string;
  bbox: [number, number, number, number];
  polygon: Array<[number, number]>;
  is_inset: boolean;
  native_size: [number, number];
}

export interface KomaTemplateMeta {
  description: string;
  is_cover: boolean;
  cover_role: "front" | "back" | null;
  slot_count: number;
  inset_slots: string[];
  slots: KomaSlotMeta[];
}

export interface DeviceLimits {
  downscale_qwen: boolean;
  use_cooldown: boolean;
  max_kontext_pixels: number;
  allow_arp_fallback: boolean;
}

export interface GuardPolicy {
  headroom_url: string | null;
  min_free_gb: number;
  safety_margin_gb: number;
  require_ac: boolean;
  require_lid_open: boolean;
  reject_large_llm_gb: number;
  require_human_approval: boolean;
  max_lease_minutes: number;
}

export interface ApprovalState {
  approved: boolean;
  scope: ApprovalScope;
  panel_id: string | null;
  job_id: string | null;
  expires_at: number | null;
  granted_at: number | null;
  granted_by: string | null;
  revoked_at: number | null;
  revoked_reason: string;
  seconds_remaining: number | null;
  cancelled_streams: number | null;
}

export interface HeadroomEvaluation {
  eligible: boolean;
  reasons: string[];
  reason: string;
  online: boolean;
  protocol: string | null;
  url: string | null;
  model: string | null;
  wedged: boolean;
  wedged_reason: string;
  headroom_reachable: boolean;
  headroom_url: string | null;
  power_source: string;
  battery_pct: number | null;
  lid_closed: boolean;
  total_ram_gb: number | null;
  memory_free_pct: number | null;
  memory_available_gb: number | null;
  expected_footprint_gb: number;
  safety_margin_gb: number;
  remaining_after_render_gb: number | null;
  lmstudio_loaded_models: Array<Record<string, unknown>>;
  approval: ApprovalState | null;
}

export interface EngineProbeResult {
  engine_id: string;
  adapter: AdapterType;
  status: EngineStatus;
  online: boolean;
  url: string | null;
  protocol: string | null;
  active_model: string | null;
  models: string[];
  vlm_models: string[];
  loaded_models: string[];
  inventory: Record<string, unknown>;
  samplers: string[];
  headroom: HeadroomEvaluation | null;
  npu_used: number | null;
  npu_cap: number | null;
  npu_headroom: number | null;
  shared_secret_missing: boolean;
  secret_env?: string | null;
  secret_configured?: boolean | null;
  wedged: boolean;
  error: string | null;
  details: Record<string, unknown>;
  probed_at: string;
}

export interface ActiveEngineRender {
  job_id: string;
  project_slug: string;
  page_number: number;
  slot_id: string;
  panel_id: string;
  model: string | null;
  started_at: number;
  elapsed_sec?: number;
  kind: "render" | "inpaint" | "cast_sheet" | string;
  profile_id?: string | null;
  profile_name?: string | null;
}

export interface EngineEntry {
  id: string;
  name: string;
  role: EngineRole;
  adapter: AdapterType;
  enabled: boolean;
  endpoint: string | null;
  secret_env: string | null;
  secret_configured?: boolean | null;
  api_key_env: string | null;
  default_model: string | null;
  max_refs?: number | null;
  requires_human_approval?: boolean;
  npu_cap_pct: number;
  device_limits: DeviceLimits | null;
  guard_policy: GuardPolicy | null;
  extra: Record<string, unknown>;
  last_probe: EngineProbeResult;
  approval: ApprovalState | null;
  active_render?: ActiveEngineRender | null;
}

export interface HealthEngineSummary {
  id: string;
  name: string;
  role: EngineRole;
  adapter: AdapterType;
  enabled: boolean;
  status: EngineStatus;
  online: boolean;
  active_model: string | null;
  requires_human_approval: boolean;
  secret_env?: string | null;
  secret_configured?: boolean | null;
  max_refs?: number | null;
  approval: ApprovalState | null;
  active_render?: ActiveEngineRender | null;
}

export interface HealthResponse {
  ok: boolean;
  version: string;
  schema_version: 1;
  dot_status: DotStatus;
  engines: HealthEngineSummary[];
  koma_templates: Record<KomaTemplateId, KomaTemplateMeta>;
  template_aliases: Record<string, KomaTemplateId>;
}

export interface DirectorChatResponse {
  ok: boolean;
  turn: ChatTurn;
  mode: string;
  model: string;
  content: string;
  reasoning: string | null;
  plan_preview: ActionPlan;
  project: ProjectState;
}

export interface ShowrunnerTurnRequest {
  prompt: string;
  messages?: Array<{ role: string; content: string }>;
  model?: string | null;
  engine_id?: string | null;
  thread_id?: string | null;
  autonomy_level?: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  active_page_number?: number | null;
  active_slot_id?: string | null;
  attach_active_slot_image?: boolean;
  turn_id?: string | null;
  max_steps?: number;
}

export interface ShowrunnerTurnResponse {
  ok: boolean;
  thread_id?: string;
  turn: ChatTurn;
  plan: ActionPlan;
  auto_applied: boolean;
  vision_attached?: boolean;
  mode: string;
  model: string;
  steps: number;
  elapsed_sec: number;
  content: string;
  reasoning: string | null;
  tool_trace: ToolTraceEntry[];
  applied_results: Array<Record<string, unknown>>;
  lint_report?: ScriptLintReport | null;
  project: ProjectState;
}

export interface ActionPlanApproveRequest {
  action_ids?: string[];
  override_locked?: boolean;
  edited_actions?: Record<string, Record<string, unknown>>;
}

export interface ActionPlanApproveResponse {
  ok: boolean;
  plan: ActionPlan;
  results: Array<Record<string, unknown>>;
  project: ProjectState;
}

export interface ActionPlanRejectRequest {
  reason?: string;
}

export interface ActionPlanRejectResponse {
  ok: boolean;
  plan: ActionPlan;
  project: ProjectState;
}

export interface SlotQaRequest {
  page_number?: number;
  use_vlm?: boolean;
  vlm_model?: string | null;
  engine_id?: string | null;
  auto_reroll?: boolean;
  max_rerolls?: number;
  seed_bump?: number;
  override_locked?: boolean;
}

export interface SlotQaResponse {
  ok: boolean;
  page_number: number;
  slot_id: string;
  render_id: string;
  qa_report: VlmQaReport;
  rerolled: boolean;
  attempts: number;
  reroll_history: Array<Record<string, unknown>>;
  slot: Slot;
  project: ProjectState;
}

export interface ApprovalRequiredPayload {
  ok?: boolean;
  status?: string;
  approval_needed?: boolean;
  approval_required?: boolean;
  engine_id?: string;
  panel_id?: string | null;
  job_id?: string | null;
  scope?: ApprovalScope;
  error?: string;
  reason?: string;
  detail?: string | Record<string, unknown>;
  headroom?: HeadroomEvaluation | null;
  approval?: ApprovalState | null;
  [k: string]: unknown;
}

export interface ShowrunnerThoughtEvent {
  project_slug: string;
  step: number;
  thought: string;
  reasoning?: string | null;
  turn_id?: string | null;
}

export interface ShowrunnerTokenEvent {
  project_slug: string;
  step: number;
  token: string;
  turn_id?: string | null;
}

export interface ShowrunnerToolCallEvent {
  project_slug?: string;
  step: number;
  tool_name: string;
  arguments?: Record<string, unknown>;
  ok: boolean;
  summary: string;
  kind?: string;
  turn_id?: string | null;
}

export interface ShowrunnerPlanProposedEvent {
  project_slug: string;
  plan: ActionPlan;
  auto_applied: boolean;
  turn_id?: string | null;
}

export interface ShowrunnerPlanProgress {
  project_slug?: string;
  plan_id: string;
  action_index: number;
  total_actions: number;
  action_id?: string;
  summary?: string;
  status: "running" | "completed" | "cancelled" | "error";
}

export interface ShowrunnerStreamState {
  active: boolean;
  currentStep: number;
  stepLabel?: string | null;
  stepPhase?: string | null;
  thoughts: Array<{ step: number; thought: string; reasoning?: string | null }>;
  tokens: string;
  toolCalls: ShowrunnerToolCallEvent[];
  latestPlan: ActionPlan | null;
  autoApplied: boolean;
}

export interface RenderProgressState {
  job_id: string;
  slot_id: string;
  panel_id?: string | null;
  page_number?: number | null;
  step: number;
  total_steps: number;
  stage: string;
  preview_b64_jpeg?: string;
  status?: "queued" | "starting" | "rendering";
  started_at?: number;
  engine_id?: string | null;
  engine_name?: string | null;
  model?: string | null;
}

export interface PageRenderBatchState {
  pageNumber: number;
  slotOrder: string[];
  completedSlots: string[];
  failedSlots: string[];
  activeSlotId: string | null;
  engineName: string;
  model: string | null;
  startedAt: number;
  stopping: boolean;
}

export interface ApprovalAlert {
  engine_id: string;
  scope: ApprovalScope;
  job_id?: string | null;
  panel_id?: string | null;
  reason: string;
  retrySlot?: {
    pageNumber: number;
    slotId: string;
    action: "render" | "inpaint";
    payload: Record<string, unknown>;
  };
  retryPlan?: {
    planId: string;
    payload: ActionPlanApproveRequest;
  };
  retryQa?: {
    pageNumber: number;
    slotId: string;
    payload: SlotQaRequest;
  };
  retryCastSheet?: {
    profileId: string;
    stateId?: string | null;
    engineId: string | null;
    model?: string | null;
    sheetLayout?: CastSheetLayout | null;
    posePreset?: CastSheetPosePreset | null;
    usePoseControlnet?: boolean | null;
    artStyle?: string | null;
    sheetNotes?: string | null;
    customPrompt?: string | null;
    customNegative?: string | null;
    seed?: number | null;
    referenceImagePath?: string | null;
  };
}

export interface EngineModelEntry {
  file: string;
  name: string;
  family: string;
  version?: string;
  asset_kind?: "checkpoint" | "lora" | "controlnet" | "upscaler" | "support" | string;
  media_type: "image" | "video" | string;
  installed: boolean;
  loaded: boolean;
  source: "installed" | "catalog" | "both" | string;
  size_gb?: number | null;
  ram_gb?: number | null;
  download_url?: string | null;
  default_steps?: number | null;
  default_cfg?: number | null;
  default_sampler?: string | null;
  companion_files?: string[];
  missing_companions?: string[];
  prefix?: string;
  protected?: boolean;
  npu_pct?: number | null;
  description?: string;
  tier?: "recommended" | "modern" | "legacy" | string;
  rank_score?: number;
  style_tags?: string[];
  recommended_for?: string;
  supports_reference?: boolean;
  compatible_with_installed?: boolean;
  min_vram_gb?: number;
  max_refs?: number;
  lora_format?: string;
  prompt_syntax?: string;
  recommended_genres?: Record<string, number> | string[];
  recommendation_score?: number;
  vram_fit?: "fits" | "tight" | "exceeds" | "cloud" | "unknown" | string;
  supports_inpaint?: boolean;
  supports_kontext?: boolean;
  supports_multi_ref?: boolean;
}

export type PromptSyntax =
  | "natural_prose"
  | "booru_tags"
  | "hybrid_sdxl"
  | "zimage_izt";

export type LoraFormat =
  | "flux"
  | "sdxl"
  | "pony_sdxl"
  | "qwen_image"
  | "z_image"
  | "none";

export type VramFit = "fits" | "tight" | "exceeds" | "cloud" | "unknown";

export interface ModelRecommendation {
  model_id: string;
  spec_id: string;
  display_name: string;
  family: string;
  arch_group: string;
  score: number;
  genre_score: number;
  vram_fit: VramFit;
  min_vram_gb: number;
  max_refs: number;
  lora_format: LoraFormat | string;
  prompt_syntax: PromptSyntax | string;
  supports_inpaint: boolean;
  supports_kontext: boolean;
  supports_multi_ref: boolean;
  installed: boolean;
  reasons: string[];
}

export interface ModelRecommendResponse {
  ok: boolean;
  genre: string | null;
  vram_gb: number | null;
  runtime: string | null;
  engine_id: string | null;
  recommendations: ModelRecommendation[];
}

export interface EngineModelDownloadEvent {
  job_id: string;
  engine_id: string;
  model: string;
  status: "started" | "downloading" | "uploading" | "completed" | "failed" | string;
  bytes_done: number;
  bytes_total: number;
  pct: number;
  message: string;
  updated_at?: string;
}

export interface EngineModelsResponse {
  ok: boolean;
  engine_id: string;
  adapter: AdapterType;
  status: EngineStatus;
  online: boolean;
  active_model: string | null;
  default_model: string | null;
  node_agent_configured: boolean;
  installed_count: number;
  catalog_count: number;
  models: EngineModelEntry[];
  loras?: EngineModelEntry[];
  support_assets?: EngineModelEntry[];
  lora_installed_count?: number;
  lora_catalog_count?: number;
  support_count?: number;
  catalog_source?: "remote" | "fallback" | "probe" | string;
  active_downloads: EngineModelDownloadEvent[];
}

export interface ToastItem {
  id: string;
  kind: "info" | "success" | "warning" | "error";
  message: string;
}

export interface FontCatalogEntry {
  id: string;
  name: string;
  category: string;
  license: string;
  recommended_roles: string[];
  regular_file: string;
  bold_file: string | null;
  regular_url: string;
  bold_url: string | null;
}

export interface FontsResponse {
  ok: boolean;
  fonts: FontCatalogEntry[];
  defaults: {
    dialogue_font: string;
    sfx_font: string;
    title_font: string;
  };
}

export interface TelemetryEvent {
  ts?: string;
  event: string;
  slug?: string;
  [k: string]: unknown;
}

export interface TelemetryRecentResponse {
  ok: boolean;
  events: TelemetryEvent[];
  count: number;
}

export interface LiveStreamEvent {
  id: string;
  event: string;
  ts: string;
  data: Record<string, unknown>;
}

export interface ProjectDiagnosticIssue {
  severity: "error" | "warning" | "info";
  code: string;
  message: string;
  page_number?: number;
  slot_id?: string;
  action_hint?: string;
}

export interface ProjectDiagnosticPage {
  page_number: number;
  template_id: string;
  scene_header?: string;
  rendered: string;
  qa_passed: string;
  slots_total: number;
  slots_rendered: number;
  slots_qa_passed: number;
  slots_locked: number;
  balloon_count: number;
  sfx_count: number;
  ocr_warnings: number;
  ocr_warning_slots: Array<{ slot_id: string; texts: string[] }>;
  composited: boolean;
  critic_score: number | null;
  critic_passed: boolean | null;
}

export interface ProjectDiagnosticJob {
  job_id: string;
  kind: string;
  status: string;
  slug: string;
  slot_id?: string | null;
  page_number?: number | null;
  engine_id?: string | null;
  elapsed_s?: number;
  progress_pct?: number;
  stage?: string;
  detail?: string;
  error?: string | null;
}

export interface ProjectDiagnosticsResponse {
  ok: boolean;
  slug: string;
  title: string;
  subtitle: string;
  render_mode: string;
  reading_direction: string;
  style_preset: string | null;
  autonomy_level: number;
  telemetry_enabled: boolean;
  readiness_score: number;
  status: "ready" | "needs_attention" | "draft" | string;
  cast_sheets: string;
  location_sheets: string;
  slots_rendered: string;
  slots_qa_passed: string;
  ocr_warning_count: number;
  cast: {
    total: number;
    with_sheets: number;
    missing_sheet_ids: string[];
    items: Array<{
      id: string;
      name: string;
      has_sheet: boolean;
      sheet_count: number;
      wardrobe_count: number;
      voice_engine_id?: string | null;
      voice_id?: string | null;
      has_voice_ref: boolean;
    }>;
  };
  locations: {
    total: number;
    with_sheets: number;
    missing_sheet_ids: string[];
    items: Array<{
      id: string;
      name: string;
      has_sheet: boolean;
      sheet_count: number;
      ambient_mood?: string;
    }>;
  };
  pages: ProjectDiagnosticPage[];
  continuity: {
    current_time_of_day: string;
    weather: string;
    active_location_id: string | null;
    character_states: Record<string, string>;
    plot_facts: string[];
    plot_facts_count: number;
    last_updated_page: number;
    chapter_outline_count: number;
  };
  audio: {
    spoken_count: number;
    cached_count: number;
    sfx_cue_count: number;
    estimated_duration_sec: number | null;
    ready_pct: number;
  } | null;
  active_jobs: ProjectDiagnosticJob[];
  exports: {
    pdf_path: string | null;
    cbz_path: string | null;
    webtoon_zip_path: string | null;
    continuity_sheet_path: string | null;
    audio_drama_path?: string | null;
    video_exports: string[];
    video_export_items?: Array<{
      filename: string;
      url: string;
      srt_url: string | null;
      vtt_url: string | null;
      is_reel: boolean;
      size_bytes: number;
      mtime: number;
    }>;
    video_exports_count: number;
  };
  issues_total?: number;
  issues: ProjectDiagnosticIssue[];
}

export type PlaybackVoiceMode = "cast" | "single";

export interface AmbientBedEntry {
  location_id: string | null;
  ambient_mood: string;
  cache_key: string;
  category: string;
  audio_url: string;
  duration_sec: number;
  cached: boolean;
}

export interface PlaybackBeat {
  beat_id: string;
  kind: "cover_title" | "cover_synopsis" | "caption" | "balloon" | "sfx" | "silent_panel" | string;
  page_number: number;
  template_id: KomaTemplateId | string;
  is_cover: boolean;
  cover_role: "front" | "back" | null;
  slot_id: string;
  panel_id: string;
  speaker: string;
  cast_id: string | null;
  style: BalloonStyle;
  text: string;
  sfx_text?: string;
  voice_instruct: string;
  cache_key: string;
  cached: boolean;
  audio_url: string | null;
  duration_sec: number;
  location_id?: string | null;
  ambient_mood?: string;
  ambient_bed_url?: string | null;
  music_theme?: string;
  music_bed_url?: string | null;
  panel_bbox: NormRect;
  item_coords: NormRect | NormPoint | null;
  pan?: number;
  page_image_url: string | null;
  panel_image_url: string | null;
}

export interface PlaybackScriptResponse {
  ok: boolean;
  slug: string;
  title: string;
  voice_mode: PlaybackVoiceMode;
  reading_direction: ReadingDirection;
  tts_model: string;
  beat_count: number;
  spoken_count: number;
  cached_count: number;
  estimated_duration_sec: number;
  default_music_theme?: string | null;
  dynamic_page_scores?: boolean;
  page_music_themes?: Record<string, string>;
  ambient_beds?: Record<string, string | AmbientBedEntry>;
  music_beds?: Record<string, { theme: string; audio_url: string; duration_sec: number; cached: boolean }>;
  beats: PlaybackBeat[];
}

export interface MusicThemeMeta {
  id: string;
  label: string;
  description: string;
  bpm: number;
  key: string;
  recommended_styles: string[];
}

export interface AudioCatalogResponse {
  ok: boolean;
  sfx_categories: string[];
  ambient_beds: string[];
  music_themes: MusicThemeMeta[];
  lyria_available?: boolean;
  lyria_models?: string[];
}

export interface LyriaScoreTrackResult {
  ok: boolean;
  page_number: number | null;
  theme: string;
  rel_path: string;
  audio_url: string;
  duration_sec: number;
  cached: boolean;
  model: string;
  source: string;
  rms_dbfs?: number | null;
  peak_dbfs?: number | null;
}

export interface GenerateLyriaScoreRequest {
  model?: string;
  page_numbers?: number[];
  themes?: Record<number, string>;
  dynamic_page_scores?: boolean;
  force?: boolean;
  custom_prompt?: string | null;
}

export interface GenerateLyriaScoreResponse {
  ok: boolean;
  slug: string;
  model: string;
  generated_count: number;
  skipped_cached_count: number;
  tracks: LyriaScoreTrackResult[];
}

export interface SynthesizeBeatResult {
  ok: boolean;
  beat_id: string;
  cache_key: string;
  audio_url: string | null;
  duration_sec: number;
  cached: boolean;
  engine_id?: string | null;
  model?: string | null;
  fallback_mode: "browser_speech" | null;
  warning?: string | null;
}

export interface AutoCastVoicesResponse {
  ok: boolean;
  slug: string;
  narrator_voice_description: string;
  cast_voices: Record<string, string>;
  model: string | null;
  project: ProjectState;
}

export interface SlotAutofixResponse {
  ok: boolean;
  page_number: number;
  slot_id: string;
  kept_candidate: boolean;
  previous_score: number;
  new_score: number;
  previous_render_id: string;
  candidate_render_id: string;
  final_render_id: string;
  applied_fixes: string[];
  qa_report: VlmQaReport;
  slot: Slot;
  project: ProjectState;
}

export interface PageAutoPolishResponse {
  ok: boolean;
  page_number: number;
  before_score: number;
  after_score: number;
  fixes_applied: Array<{
    slot_id?: string;
    action: string;
    reason?: string;
    before?: unknown;
    after?: unknown;
  }>;
  snapshot_id: string | null;
  composite_path: string;
  composite_url: string;
  critic_report: PageCriticReport;
  page: Page;
}

export interface ExportAudioDramaRequest {
  voice_mode?: PlaybackVoiceMode;
  include_sfx?: boolean;
  include_ambient?: boolean;
  include_music?: boolean;
  voice_gain?: number;
  sfx_gain?: number;
  ambient_gain?: number;
  music_gain?: number;
  music_theme?: string | null;
  dynamic_page_scores?: boolean;
  beat_gap_sec?: number;
  synthesize_missing?: boolean;
  stereo?: boolean;
  reverb_amount?: number;
  engine_id?: string | null;
}

export interface MixAnalysis {
  integrated_lufs: number;
  overall_rms_dbfs: number;
  true_peak_dbfs: number;
  clipping_samples: number;
  dialogue_rms_dbfs: number | null;
  music_under_speech_dbfs: number | null;
  music_in_gaps_dbfs: number | null;
  music_to_dialogue_db: number | null;
  dynamic_range_db: number;
  music_auto_trim_db: number;
  quality_grade: "pass" | "warn" | "fail" | string;
  diagnostics: string[];
  ebur128_integrated_lufs?: number | null;
  ebur128_true_peak_dbtp?: number | null;
  ebur128_lra_lu?: number | null;
}

export interface ExportAudioDramaResponse {
  ok: boolean;
  slug: string;
  audio_path: string;
  audio_url: string;
  sample_rate: number;
  duration_sec: number;
  beat_count: number;
  spoken_count: number;
  sfx_count: number;
  channels?: number;
  stereo?: boolean;
  reverb_amount?: number;
  include_music?: boolean;
  music_gain?: number;
  music_theme?: string | null;
  dynamic_page_scores?: boolean;
  page_music_themes?: Record<string, string>;
  score_transitions?: number;
  spatial_panned_beats?: number;
  mix_analysis?: MixAnalysis | null;
  warnings?: string[];
}

export type MotionAspectRatio = "landscape" | "portrait" | "square";

export interface ExportMotionComicRequest {
  aspect_ratio?: MotionAspectRatio;
  fps?: number;
  burn_subtitles?: boolean;
  spotlight_dim?: number;
  ken_burns_zoom?: number;
  sfx_shake?: boolean;
  include_title_card?: boolean;
  title_card_sec?: number;
  voice_mode?: PlaybackVoiceMode;
  include_sfx?: boolean;
  include_ambient?: boolean;
  include_music?: boolean;
  voice_gain?: number;
  sfx_gain?: number;
  ambient_gain?: number;
  music_gain?: number;
  music_theme?: string | null;
  dynamic_page_scores?: boolean;
  beat_gap_sec?: number;
  synthesize_missing?: boolean;
  stereo?: boolean;
  reverb_amount?: number;
  page_numbers?: number[] | null;
  engine_id?: string | null;
  async_mode?: boolean;
}

export interface ExportMotionComicResponse {
  ok: boolean;
  slug: string;
  video_path: string;
  video_url: string;
  poster_path?: string | null;
  poster_url?: string | null;
  srt_path?: string | null;
  srt_url?: string | null;
  vtt_path?: string | null;
  vtt_url?: string | null;
  subtitle_cue_count?: number;
  page_numbers?: number[] | null;
  audio_path: string;
  audio_url: string;
  duration_sec: number;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  size_bytes: number;
  aspect_ratio: MotionAspectRatio | string;
  burn_subtitles?: boolean;
  include_title_card?: boolean;
  title_card_sec?: number;
  beat_count: number;
  spoken_count: number;
  sfx_count: number;
  stereo?: boolean;
  reverb_amount?: number;
  include_music?: boolean;
  music_gain?: number;
  music_theme?: string | null;
  dynamic_page_scores?: boolean;
  page_music_themes?: Record<string, string>;
  score_transitions?: number;
  mix_analysis?: MixAnalysis | null;
  warnings?: string[];
}

export interface ExportEpisodeReelRequest {
  chapter_slugs?: string[] | null;
  aspect_ratio?: MotionAspectRatio;
  fps?: number;
  burn_subtitles?: boolean;
  include_chapter_bumpers?: boolean;
  bumper_sec?: number;
  voice_mode?: PlaybackVoiceMode;
  include_sfx?: boolean;
  include_ambient?: boolean;
  include_music?: boolean;
  voice_gain?: number;
  sfx_gain?: number;
  ambient_gain?: number;
  music_gain?: number;
  music_theme?: string | null;
  dynamic_page_scores?: boolean;
  stereo?: boolean;
  reverb_amount?: number;
  engine_id?: string | null;
  async_mode?: boolean;
}

export interface ExportEpisodeReelResponse {
  ok: boolean;
  slug: string;
  chapter_slugs: string[];
  chapter_count: number;
  chapters: Array<{
    chapter_index: number;
    slug: string;
    title: string;
    start_sec: number;
    duration_sec: number;
    beat_count: number;
    video_path: string;
  }>;
  video_path: string;
  video_url: string;
  poster_path?: string | null;
  poster_url?: string | null;
  srt_path?: string | null;
  srt_url?: string | null;
  vtt_path?: string | null;
  vtt_url?: string | null;
  subtitle_cue_count?: number;
  duration_sec: number;
  width: number;
  height: number;
  fps: number;
  size_bytes: number;
  aspect_ratio: MotionAspectRatio | string;
  include_chapter_bumpers?: boolean;
  include_music?: boolean;
  mix_analysis?: MixAnalysis | null;
}

export interface WritersRoomSlopIssue {
  code: string;
  severity: string;
  location: string;
  message: string;
  auto_cleaned?: boolean;
  before?: string | null;
  after?: string | null;
}

export interface WritersRoomSlopAudit {
  passed: boolean;
  slop_issue_count: number;
  balloon_count: number;
  caption_count: number;
  interior_slot_count: number;
  silent_slot_count: number;
  silent_panel_pct: number;
  median_words_per_balloon: number;
  mean_words_per_balloon: number;
  issues: WritersRoomSlopIssue[];
}

export interface WritersRoomSlopAuditResponse {
  ok: boolean;
  slug: string;
  audit: WritersRoomSlopAudit;
}

export interface WritersRoomSpine {
  premise?: string;
  concrete_stakes?: string;
  human_conflict?: string;
  protagonist_goal?: string;
  protagonist_flaw?: string;
  antagonist_logic?: string;
  antagonist_plan?: string;
  irreversible_turn?: string;
  climax_mechanism?: string;
  ending_resonance?: string;
  setup_payoff_chain?: Array<{
    element: string;
    setup_page: number;
    payoff_page: number;
    how: string;
  }>;
  banned_cliches?: string[];
}

export interface WritersRoomStoryCoherenceDeterministic {
  passed: boolean;
  coherence_score: number;
  issue_count: number;
  slop_issue_count: number;
  issues: WritersRoomSlopIssue[];
  slop_issues?: WritersRoomSlopIssue[];
  metrics: {
    interior_page_count: number;
    balloon_count: number;
    total_spoken_words: number;
    avg_words_per_page: number;
    median_words_per_balloon: number;
    mean_words_per_balloon: number;
    short_fragment_pct: number;
    silent_panel_pct: number;
    has_story_spine: boolean;
    has_page_beats: boolean;
    sample_line_parrots: number;
    speaker_mismatches: number;
    unbridged_jumps: number;
  };
}

export interface WritersRoomColdReaderAudit {
  cold_reader_summary?: string;
  clarity_score?: number;
  naturalness_score?: number;
  scores?: {
    clarity_and_stakes: number;
    causal_continuity: number;
    character_motivation: number;
    dialogue_naturalness: number;
    setup_and_payoff: number;
  };
  llm_score?: number;
  confusions?: string[];
  naturalness_issues?: string[];
  panel_defects?: Array<{
    page_number?: number;
    slot_id?: string;
    category?: string;
    issue?: string;
    concrete_fix?: string;
  }>;
  verdict?: string;
  passed?: boolean;
  error?: string;
}

export interface WritersRoomStoryAuditResponse {
  ok: boolean;
  slug: string;
  used_llm: boolean;
  engine_id: string | null;
  model: string | null;
  combined_score: number;
  clarity_score?: number | null;
  naturalness_score?: number | null;
  passed: boolean;
  deterministic: WritersRoomStoryCoherenceDeterministic;
  cold_reader?: WritersRoomColdReaderAudit | null;
  story_spine?: WritersRoomSpine | null;
  page_beats?: Array<Record<string, unknown>>;
}

export interface WritersRoomRewriteRequest {
  engine_id?: string | null;
  model?: string | null;
  spine?: WritersRoomSpine | null;
  max_editor_passes?: number;
  deterministic_only?: boolean;
  dry_run?: boolean;
  pipeline_mode?: "auto" | "standard" | "full_4pass";
  run_cold_reader?: boolean;
  async_mode?: boolean;
}

export interface WritersRoomRewriteResponse {
  ok: boolean;
  slug: string;
  dry_run: boolean;
  deterministic_only: boolean;
  pipeline_mode?: string;
  passes_executed?: string[];
  engine_id: string | null;
  model: string | null;
  editor_passes_run: number;
  updated_slots: number;
  merged_ellipsis_splits: number;
  converted_narrator_leaks: number;
  before: WritersRoomSlopAudit;
  after: WritersRoomSlopAudit;
  coherence_before?: WritersRoomStoryCoherenceDeterministic | null;
  coherence_after?: WritersRoomStoryCoherenceDeterministic | null;
  cold_reader_after?: Record<string, unknown> | null;
  story_spine?: WritersRoomSpine | null;
  page_beats?: Array<Record<string, unknown>> | null;
  proposed_pages?: Array<Record<string, unknown>> | null;
  project?: ProjectState | null;
}

export interface StoryboardPreviewPage {
  page_number: number;
  template_id: string;
  scene_header: string;
  slot_count: number;
  template_slot_capacity?: number;
  beats?: Array<{
    description?: string;
    speaker?: string;
    dialogue?: string;
    balloons?: Array<{ speaker?: string; text?: string; style?: string }>;
    caption?: string;
    sfx?: string | string[];
  }>;
}

export interface StoryboardBuildRequest {
  scenes?: Array<Record<string, unknown>>;
  script_text?: string;
  style_preset?: string | null;
  replace_existing_empty?: boolean;
  dry_run?: boolean;
}

export interface StoryboardBuildResponse {
  ok: boolean;
  slug: string;
  dry_run: boolean;
  applied_style_preset?: string | null;
  pages_storyboarded: number;
  pages: StoryboardPreviewPage[];
  project?: ProjectState | null;
}

export interface AsyncJobQueuedResponse {
  ok: boolean;
  status: "running";
  job_id: string;
  slug: string;
  slot_id?: string;
  page_number?: number;
  poll_url: string;
}

export interface StudioJobStatusResponse<TResult = Record<string, unknown>> {
  ok: boolean;
  job_id: string;
  kind: string;
  status: "running" | "completed" | "failed" | "approval_needed" | "cancelled";
  slug?: string;
  slot_id?: string | null;
  page_number?: number | null;
  elapsed_s?: number;
  progress_pct?: number;
  stage?: string;
  detail?: string;
  frames_rendered?: number;
  total_frames?: number;
  candidates_done?: number;
  candidates_total?: number;
  approval_needed?: boolean;
  result?: TResult | null;
  error?: string | null;
}

export interface ShootoutCandidateSpec {
  label?: string;
  style_preset?: string | null;
  model?: string | null;
  engine_id?: string | null;
  steps?: number | null;
  cfg_scale?: number | null;
  seed?: number | null;
}

export interface ShootoutCandidateResult {
  index: number;
  label: string;
  ok: boolean;
  error?: string;
  render_id?: string;
  image_path?: string;
  image_url?: string | null;
  style_preset?: string | null;
  model?: string;
  engine_id?: string;
  seed?: number;
  width?: number;
  height?: number;
  latency_s: number;
  qa_score?: number | null;
  qa_passed?: boolean | null;
  ocr_baked_text_detected?: boolean;
  defects?: string[];
}

export interface SlotShootoutRequest {
  page_number?: number;
  candidates: ShootoutCandidateSpec[];
  shared_seed?: number | null;
  run_qa?: boolean;
  override_locked?: boolean;
  async_mode?: boolean;
}

export interface SlotShootoutResponse {
  ok: boolean;
  slug: string;
  page_number: number;
  slot_id: string;
  panel_id: string;
  shared_seed: number;
  candidate_count: number;
  succeeded_count: number;
  recommended_winner_render_id: string | null;
  candidates: ShootoutCandidateResult[];
  slot: Slot;
  project: ProjectState;
}

export interface SlotShootoutPromoteRequest {
  render_id: string;
  page_number?: number;
  apply_style_to_project?: boolean;
  pin_model_to_slot?: boolean;
  override_locked?: boolean;
}

export interface SlotShootoutPromoteResponse {
  ok: boolean;
  slug: string;
  page_number: number;
  slot_id: string;
  render: PanelRender;
  applied_style_preset?: string | null;
  pinned_model?: string | null;
  composite_url: string;
  slot: Slot;
  project: ProjectState;
}

export interface CastVoiceRefResponse {
  ok: boolean;
  slug: string;
  cast_id: string;
  voice_ref_audio_path: string | null;
  voice_ref_audio_url: string | null;
  voice_ref_text: string;
  size_bytes: number;
  content_type?: string | null;
  project: ProjectState;
}

export interface IssueAutoPolishPageSummary {
  page_number: number;
  before_score: number;
  after_score: number;
  passed: boolean;
  fixes_count: number;
  ocr_fixes_count: number;
  snapshot_id?: string | null;
  composite_url?: string | null;
}

export interface IssueAutoPolishResponse {
  ok: boolean;
  slug: string;
  pages_polished: number;
  page_numbers: number[];
  total_fixes: number;
  total_ocr_fixes: number;
  all_passed: boolean;
  min_score: number;
  avg_score: number;
  pages: IssueAutoPolishPageSummary[];
  project: ProjectState;
}

export interface ExportAllIssueResponse {
  ok: boolean;
  slug: string;
  page_count: number;
  formats_exported: string[];
  pdf?: { path: string; url: string; page_count: number; size_bytes: number } | null;
  cbz?: { path: string; url: string; page_count: number; comic_info_xml_valid: boolean; size_bytes: number } | null;
  webtoon?: { path: string; url: string; slice_count: number; width: number; total_height: number; size_bytes: number } | null;
  continuity?: { path: string; url: string; panel_count: number; rendered_panel_count: number; size_bytes: number } | null;
  audio_drama?: { path: string; url: string; duration_sec: number; beat_count: number; spoken_count: number; sfx_count: number; stereo: boolean; size_bytes?: number } | null;
  motion_comic?: { path: string; url: string; poster_url?: string | null; srt_url: string; vtt_url: string; subtitle_cue_count: number; duration_sec: number; width: number; height: number; size_bytes: number } | null;
  warnings: string[];
  project: ProjectState;
}

export interface McpDiscoveryResponse {
  ok: boolean;
  protocol: string;
  transport: string;
  endpoint: string;
  llms_txt: string;
  version: string;
  tools_count: number;
  tools: string[];
}

import type {
  ActionPlan,
  ActionPlanApproveRequest,
  ActionPlanApproveResponse,
  ActionPlanRejectRequest,
  ActionPlanRejectResponse,
  AdapterType,
  ApprovalRequiredPayload,
  ApprovalScope,
  ApprovalState,
  AudioCatalogResponse,
  AutoCastVoicesResponse,
  AutonomyLevel,
  CastMember,
  CastVoiceRefResponse,
  ChapterProductionJob,
  ChapterStartRequest,
  ChatThread,
  CloneNextChapterRequest,
  CoverMeta,
  DeviceLimits,
  DirectorChatResponse,
  EngineEntry,
  EngineModelDownloadEvent,
  EngineModelsResponse,
  EngineProbeResult,
  EngineRole,
  ExportAllIssueResponse,
  ExportAudioDramaRequest,
  ExportAudioDramaResponse,
  ExportEpisodeReelRequest,
  ExportEpisodeReelResponse,
  ExportMotionComicRequest,
  ExportMotionComicResponse,
  IssueAutoPolishResponse,
  AsyncJobQueuedResponse,
  StudioJobStatusResponse,
  SlotShootoutRequest,
  SlotShootoutResponse,
  SlotShootoutPromoteRequest,
  SlotShootoutPromoteResponse,
  FontsResponse,
  GenerateLyriaScoreRequest,
  GenerateLyriaScoreResponse,
  GuardPolicy,
  HealthResponse,
  KomaTemplateId,
  McpDiscoveryResponse,
  ModelRecommendResponse,
  MotionAspectRatio,
  NormPoint,
  Page,
  PageChromeConfig,
  PageAutoPolishResponse,
  PageCriticReport,
  PlaybackScriptResponse,
  PlaybackVoiceMode,
  ProjectDiagnosticsResponse,
  ProjectState,
  ProjectSummary,
  ReadingDirection,
  RenderMode,
  ScriptLintReport,
  ShowrunnerTurnRequest,
  ShowrunnerTurnResponse,
  Slot,
  SlotApprovalState,
  SlotAutofixResponse,
  SlotQaRequest,
  SlotQaResponse,
  StoryboardBuildRequest,
  StoryboardBuildResponse,
  StylePresetInfo,
  SynthesizeBeatResult,
  TelemetryRecentResponse,
  WritingPacingMode,
  WritersRoomRewriteRequest,
  WritersRoomRewriteResponse,
  WritersRoomSlopAuditResponse,
  WritersRoomStoryAuditResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: unknown;
  isUnimplementedRoute: boolean;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.isUnimplementedRoute = status === 404 || status === 405 || status === 501;
  }
}

function extractErrorMessage(status: number, data: unknown): string {
  if (data && typeof data === "object") {
    const rec = data as Record<string, unknown>;
    if (typeof rec.detail === "string" && rec.detail.trim()) {
      return rec.detail;
    }
    if (Array.isArray(rec.detail) && rec.detail.length > 0) {
      const first = rec.detail[0] as Record<string, unknown>;
      if (first && typeof first.msg === "string") {
        return first.msg;
      }
    }
    if (rec.detail && typeof rec.detail === "object" && !Array.isArray(rec.detail)) {
      const d = rec.detail as Record<string, unknown>;
      if (typeof d.message === "string" && d.message.trim()) return d.message;
      if (typeof d.reason === "string" && d.reason.trim()) return d.reason;
      if (typeof d.error === "string" && d.error.trim()) return d.error;
    }
    if (typeof rec.message === "string" && rec.message.trim()) {
      return rec.message;
    }
    if (typeof rec.reason === "string" && rec.reason.trim()) {
      return rec.reason;
    }
    if (typeof rec.error === "string" && rec.error.trim()) {
      return rec.error;
    }
  }
  return `Request failed (${status})`;
}

export function isApprovalRequiredResponse(
  status: number,
  data: unknown
): data is ApprovalRequiredPayload {
  if (status === 202) return true;
  if (!data || typeof data !== "object") return false;
  const rec = data as Record<string, unknown>;
  return (
    rec.approval_needed === true ||
    rec.approval_required === true ||
    rec.status === "approval_needed"
  );
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<{ status: number; data: T }> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  let parsed: unknown = null;
  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      parsed = await res.json();
    } catch {
      parsed = null;
    }
  } else {
    try {
      const txt = await res.text();
      parsed = txt ? { detail: txt } : null;
    } catch {
      parsed = null;
    }
  }

  if (!res.ok) {
    throw new ApiError(res.status, extractErrorMessage(res.status, parsed), parsed);
  }

  return { status: res.status, data: parsed as T };
}

export function projectFileUrl(
  slug: string,
  relPath: string | null | undefined,
  cacheBust?: string | number
): string {
  if (!relPath) return "";
  const cleanRel = relPath.replace(/^\/+/, "");
  const encodedRel = cleanRel
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  const base = `/api/projects/${encodeURIComponent(slug)}/files/${encodedRel}`;
  return cacheBust !== undefined ? `${base}?v=${encodeURIComponent(String(cacheBust))}` : base;
}

export async function fetchHealth(probe = false): Promise<HealthResponse> {
  const { data } = await requestJson<HealthResponse>(`/api/health?probe=${probe ? "true" : "false"}`);
  return data;
}

export async function fetchMcpDiscovery(): Promise<McpDiscoveryResponse> {
  const { data } = await requestJson<McpDiscoveryResponse>("/mcp");
  return data;
}

export async function fetchEngines(): Promise<EngineEntry[]> {
  const { data } = await requestJson<{ ok: boolean; engines: EngineEntry[] }>("/api/engines");
  return data.engines;
}

export interface CreateEngineInput {
  id?: string;
  name: string;
  role: EngineRole;
  adapter: AdapterType;
  enabled?: boolean;
  endpoint?: string | null;
  secret_env?: string | null;
  api_key_env?: string | null;
  default_model?: string | null;
  npu_cap_pct?: number;
  device_limits?: DeviceLimits | null;
  guard_policy?: GuardPolicy | null;
  extra?: Record<string, unknown>;
}

export async function createEngine(payload: CreateEngineInput): Promise<EngineEntry> {
  const { data } = await requestJson<{ ok: boolean; engine: EngineEntry }>("/api/engines", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data.engine;
}

export async function patchEngine(
  engineId: string,
  payload: Partial<CreateEngineInput>
): Promise<EngineEntry> {
  const { data } = await requestJson<{ ok: boolean; engine: EngineEntry }>(
    `/api/engines/${encodeURIComponent(engineId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
  return data.engine;
}

export async function deleteEngine(engineId: string): Promise<void> {
  await requestJson<{ ok: boolean }>(`/api/engines/${encodeURIComponent(engineId)}`, {
    method: "DELETE",
  });
}

export async function probeEngine(engineId: string): Promise<EngineProbeResult> {
  const { data } = await requestJson<{ ok: boolean; probe: EngineProbeResult }>(
    `/api/engines/${encodeURIComponent(engineId)}/probe`,
    { method: "POST" }
  );
  return data.probe;
}

export async function resetEngineWedged(engineId: string): Promise<EngineProbeResult> {
  const { data } = await requestJson<{ ok: boolean; probe: EngineProbeResult }>(
    `/api/engines/${encodeURIComponent(engineId)}/reset-wedged`,
    { method: "POST" }
  );
  return data.probe;
}

export async function grantEngineApproval(
  engineId: string,
  opts: {
    scope: Exclude<ApprovalScope, "none">;
    duration_minutes?: number;
    panel_id?: string | null;
    job_id?: string | null;
    extend?: boolean;
    reason?: string;
  }
): Promise<{ approval?: ApprovalState; [k: string]: unknown }> {
  const shouldExtend = opts.extend ?? opts.scope === "window";
  const { data } = await requestJson<{ approval?: ApprovalState; [k: string]: unknown }>(
    `/api/engines/${encodeURIComponent(engineId)}/approval`,
    {
      method: "POST",
      body: JSON.stringify({
        action: shouldExtend ? "extend" : "grant",
        scope: opts.scope,
        duration_minutes: opts.duration_minutes,
        panel_id: opts.panel_id ?? null,
        job_id: opts.job_id ?? null,
        extend: shouldExtend,
        reason: opts.reason ?? "Human operator UI approval",
        source: "human_ui",
        from_tool: false,
        human_confirmed: true,
        granted_by: "human_ui",
      }),
    }
  );
  return data;
}

export async function revokeEngineApproval(engineId: string): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/engines/${encodeURIComponent(engineId)}/approval?source=human_ui&from_tool=false&human_confirmed=true`,
    {
      method: "DELETE",
    }
  );
  return data;
}

export async function listProjects(): Promise<ProjectSummary[]> {
  const { data } = await requestJson<{ ok: boolean; projects: ProjectSummary[] }>("/api/projects");
  return data.projects;
}

export interface CreateProjectInput {
  slug?: string;
  title: string;
  subtitle?: string;
  issue_badge?: string;
  synopsis?: string;
  autonomy_level?: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  default_image_engine_id?: string | null;
  default_writer_engine_id?: string | null;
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

export async function createProject(payload: CreateProjectInput): Promise<ProjectState> {
  const { data } = await requestJson<{ ok: boolean; project: ProjectState }>("/api/projects", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data.project;
}

export async function getProject(slug: string): Promise<ProjectState> {
  const { data } = await requestJson<{ ok: boolean; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}`
  );
  return data.project;
}

export interface PatchProjectInput {
  title?: string;
  subtitle?: string;
  issue_badge?: string;
  synopsis?: string;
  autonomy_level?: AutonomyLevel;
  writing_pacing?: WritingPacingMode;
  default_image_engine_id?: string | null;
  default_writer_engine_id?: string | null;
  cast_sheet_engine_id?: string | null;
  cast_sheet_model?: string | null;
  director_notes?: string;
  worldbook?: import("../types/api").WorldbookEntry[];
  worldbook_max_chars?: number;
  authors_note?: import("../types/api").AuthorsNoteConfig;
  suggest_story_options?: boolean;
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

export async function patchProject(
  slug: string,
  payload: PatchProjectInput
): Promise<ProjectState> {
  const { data } = await requestJson<{ ok: boolean; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
  return data.project;
}

export async function addOrClonePage(
  slug: string,
  pageNumber: number,
  body?: {
    template_id?: KomaTemplateId;
    scene_header?: string;
    insert_at?: number;
    clone_from_page?: number;
    cover_meta?: CoverMeta;
  }
): Promise<{ page: Page; project: ProjectState }> {
  const { data } = await requestJson<{ ok: boolean; page: Page; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}`,
    {
      method: "POST",
      body: JSON.stringify(body ?? {}),
    }
  );
  return { page: data.page, project: data.project };
}

export async function patchPage(
  slug: string,
  pageNumber: number,
  payload: {
    template_id?: KomaTemplateId;
    scene_header?: string;
    music_theme?: string | null;
    cover_meta?: Partial<CoverMeta>;
    dynamic_gutter_crossing?: boolean;
    new_order?: number[];
    move_to?: number;
    slots?: Record<string, Partial<Slot>>;
  }
): Promise<{ page: Page; project: ProjectState }> {
  const { data } = await requestJson<{ ok: boolean; page: Page; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
  return { page: data.page, project: data.project };
}

export async function deletePage(slug: string, pageNumber: number): Promise<ProjectState> {
  const { data } = await requestJson<{ ok: boolean; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}`,
    { method: "DELETE" }
  );
  return data.project;
}

export async function toggleSlotLock(
  slug: string,
  slotId: string,
  pageNumber: number,
  body?: { locked?: boolean; approval_state?: SlotApprovalState }
): Promise<{ page_number: number; slot: Slot }> {
  const { data } = await requestJson<{ ok: boolean; page_number: number; slot: Slot }>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/lock?page_number=${pageNumber}`,
    {
      method: "POST",
      body: JSON.stringify({
        page_number: pageNumber,
        ...(body ?? {}),
      }),
    }
  );
  return { page_number: data.page_number, slot: data.slot };
}

export async function compositePage(
  slug: string,
  pageNumber: number,
  saveSnapshot = false,
  opts?: { run_vlm_critic?: boolean }
): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}/composite`,
    {
      method: "POST",
      body: JSON.stringify({
        save_snapshot: saveSnapshot,
        ...(opts?.run_vlm_critic !== undefined
          ? { run_vlm_critic: opts.run_vlm_critic }
          : {}),
      }),
    }
  );
  return data;
}

export async function runPageCritic(
  slug: string,
  pageNumber: number,
  body?: { use_vlm?: boolean }
): Promise<{ ok: boolean; page_number: number; critic_report: PageCriticReport }> {
  const { data } = await requestJson<{
    ok: boolean;
    page_number: number;
    critic_report: PageCriticReport;
  }>(`/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}/critic`, {
    method: "POST",
    body: JSON.stringify(body ?? {}),
  });
  return data;
}

export async function autoPolishPage(
  slug: string,
  pageNumber: number,
  body?: {
    use_vlm?: boolean;
    save_snapshot?: boolean;
    heal_ocr_baked_text?: boolean;
    ocr_heal_engine_id?: string | null;
    override_locked?: boolean;
    async_mode?: boolean;
  }
): Promise<PageAutoPolishResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<PageAutoPolishResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}/auto-polish`,
    {
      method: "POST",
      body: JSON.stringify(body ?? {}),
    }
  );
  return data;
}

export async function autoPolishIssue(
  slug: string,
  body?: {
    page_numbers?: number[] | null;
    use_vlm?: boolean;
    save_snapshot?: boolean;
    heal_ocr_baked_text?: boolean;
    ocr_heal_engine_id?: string | null;
    override_locked?: boolean;
    async_mode?: boolean;
  }
): Promise<IssueAutoPolishResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<IssueAutoPolishResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/auto-polish`,
    {
      method: "POST",
      body: JSON.stringify(body ?? {}),
    }
  );
  return data;
}

export async function exportAllIssueFormats(
  slug: string,
  body?: {
    page_numbers?: number[] | null;
    series?: string | null;
    writer?: string | null;
    publisher?: string | null;
    webtoon_width?: number;
    webtoon_slice_height?: number;
    webtoon_mode?: "panels" | "pages";
    include_covers?: boolean;
    include_audio_drama?: boolean;
    include_motion_comic?: boolean;
    motion_aspect_ratio?: MotionAspectRatio;
    motion_fps?: number;
    burn_subtitles?: boolean;
    include_title_card?: boolean;
    include_music?: boolean;
    music_theme?: string | null;
    tts_engine_id?: string | null;
    stereo?: boolean;
    async_mode?: boolean;
  }
): Promise<ExportAllIssueResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<ExportAllIssueResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/export/all`,
    {
      method: "POST",
      body: JSON.stringify(body ?? {}),
    }
  );
  return data;
}

export async function recenterSlotCrop(
  slug: string,
  slotId: string,
  pageNumber: number,
  cropCenter: NormPoint,
  renderId?: string | null
): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/crop?page_number=${pageNumber}`,
    {
      method: "POST",
      body: JSON.stringify({
        page_number: pageNumber,
        crop_center: cropCenter,
        ...(renderId ? { render_id: renderId } : {}),
      }),
    }
  );
  return data;
}

export interface RenderSlotInput {
  page_number: number;
  engine_id?: string | null;
  model?: string | null;
  seed?: number | null;
  steps?: number | null;
  cfg_scale?: number | null;
  sampler?: string | null;
  clip_skip?: number | null;
  shift?: number | null;
  override_locked?: boolean;
  run_qa?: boolean;
  require_prompt?: boolean;
  ensure_cast_sheets?: boolean;
}

export async function renderSlot(
  slug: string,
  slotId: string,
  payload: RenderSlotInput
): Promise<{ status: number; data: Record<string, unknown> }> {
  return requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/render?page_number=${payload.page_number}`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function autofixSlot(
  slug: string,
  pageNumber: number,
  slotId: string,
  payload?: { engine_id?: string | null; override_locked?: boolean }
): Promise<{ status: number; data: SlotAutofixResponse | ApprovalRequiredPayload }> {
  return requestJson<SlotAutofixResponse | ApprovalRequiredPayload>(
    `/api/projects/${encodeURIComponent(slug)}/pages/${pageNumber}/slots/${encodeURIComponent(slotId)}/autofix`,
    {
      method: "POST",
      body: JSON.stringify({
        page_number: pageNumber,
        ...(payload ?? {}),
      }),
    }
  );
}

export interface InpaintSlotInput {
  page_number: number;
  engine_id?: string | null;
  mask_b64: string;
  prompt?: string | null;
  negative_prompt?: string | null;
  strength?: number;
  seed?: number | null;
  model?: string | null;
  steps?: number | null;
  cfg_scale?: number | null;
  sampler?: string | null;
  clip_skip?: number | null;
  shift?: number | null;
  auto_align?: boolean;
  override_locked?: boolean;
}

export async function inpaintSlot(
  slug: string,
  slotId: string,
  payload: InpaintSlotInput
): Promise<{ status: number; data: Record<string, unknown> }> {
  return requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/inpaint?page_number=${payload.page_number}`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function exportProjectPdf(slug: string): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/export/pdf`,
    { method: "POST", body: JSON.stringify({}) }
  );
  return data;
}

export async function exportContinuitySheet(slug: string): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/projects/${encodeURIComponent(slug)}/export/continuity`,
    { method: "POST", body: JSON.stringify({}) }
  );
  return data;
}

export async function sendDirectorChat(
  slug: string,
  payload: {
    prompt: string;
    messages?: Array<{ role: string; content: string }>;
    engine_id?: string | null;
    active_page_number?: number | null;
    active_slot_id?: string | null;
    autonomy_level?: AutonomyLevel;
  }
): Promise<DirectorChatResponse> {
  const { data } = await requestJson<DirectorChatResponse>(
    `/api/projects/${encodeURIComponent(slug)}/director/chat`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function runShowrunnerTurn(
  slug: string,
  payload: ShowrunnerTurnRequest,
  signal?: AbortSignal
): Promise<ShowrunnerTurnResponse> {
  const { data } = await requestJson<ShowrunnerTurnResponse>(
    `/api/projects/${encodeURIComponent(slug)}/showrunner/turn`,
    {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }
  );
  return data;
}

export async function cancelShowrunnerTurn(
  slug: string,
  turnId?: string
): Promise<{ ok: boolean; cancelled: boolean; cancelled_count: number }> {
  const { data } = await requestJson<{
    ok: boolean;
    cancelled: boolean;
    cancelled_count: number;
  }>(`/api/projects/${encodeURIComponent(slug)}/showrunner/cancel`, {
    method: "POST",
    body: JSON.stringify(turnId ? { turn_id: turnId } : {}),
  });
  return data;
}

export async function listPlans(slug: string): Promise<ActionPlan[]> {
  const { data } = await requestJson<{ ok: boolean; plans: ActionPlan[] }>(
    `/api/projects/${encodeURIComponent(slug)}/plans`
  );
  return data.plans;
}

export async function approvePlan(
  slug: string,
  planId: string,
  payload?: ActionPlanApproveRequest
): Promise<{
  status: number;
  data: ActionPlanApproveResponse | ApprovalRequiredPayload;
}> {
  return requestJson<ActionPlanApproveResponse | ApprovalRequiredPayload>(
    `/api/projects/${encodeURIComponent(slug)}/plans/${encodeURIComponent(planId)}/approve`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
}

export async function rejectPlan(
  slug: string,
  planId: string,
  payload?: ActionPlanRejectRequest
): Promise<ActionPlanRejectResponse> {
  const { data } = await requestJson<ActionPlanRejectResponse>(
    `/api/projects/${encodeURIComponent(slug)}/plans/${encodeURIComponent(planId)}/reject`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export async function cancelPlan(
  slug: string,
  planId: string
): Promise<{ ok: boolean; plan_id: string; cancelled: boolean }> {
  const { data } = await requestJson<{ ok: boolean; plan_id: string; cancelled: boolean }>(
    `/api/projects/${encodeURIComponent(slug)}/plans/${encodeURIComponent(planId)}/cancel`,
    {
      method: "POST",
      body: JSON.stringify({}),
    }
  );
  return data;
}

export async function runSlotQa(
  slug: string,
  slotId: string,
  payload?: SlotQaRequest
): Promise<{
  status: number;
  data: SlotQaResponse | ApprovalRequiredPayload;
}> {
  return requestJson<SlotQaResponse | ApprovalRequiredPayload>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/qa`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
}

export async function fetchEngineModels(
  engineId: string,
  opts?: {
    includeCatalog?: boolean;
    includeVideo?: boolean;
    refreshCatalog?: boolean;
    genre?: string;
    vramGb?: number;
  }
): Promise<EngineModelsResponse> {
  const params = new URLSearchParams();
  if (opts?.includeCatalog !== undefined) params.set("include_catalog", String(opts.includeCatalog));
  if (opts?.includeVideo !== undefined) params.set("include_video", String(opts.includeVideo));
  if (opts?.refreshCatalog !== undefined) params.set("refresh_catalog", String(opts.refreshCatalog));
  if (opts?.genre !== undefined && opts.genre.trim()) params.set("genre", opts.genre.trim());
  if (opts?.vramGb !== undefined && Number.isFinite(opts.vramGb)) {
    params.set("vram_gb", String(opts.vramGb));
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  const { data } = await requestJson<EngineModelsResponse>(
    `/api/engines/${encodeURIComponent(engineId)}/models${qs}`
  );
  return data;
}

export async function fetchRecommendedModels(opts?: {
  genre?: string;
  vramGb?: number;
  runtime?: string;
  engineId?: string;
  requiresRefs?: number;
  requiresInpaint?: boolean;
  assetKind?: string;
  includeUninstalled?: boolean;
  limit?: number;
  projectSlug?: string;
}): Promise<ModelRecommendResponse> {
  const params = new URLSearchParams();
  if (opts?.genre !== undefined && opts.genre.trim()) params.set("genre", opts.genre.trim());
  if (opts?.vramGb !== undefined && Number.isFinite(opts.vramGb)) {
    params.set("vram_gb", String(opts.vramGb));
  }
  if (opts?.runtime !== undefined && opts.runtime.trim()) params.set("runtime", opts.runtime.trim());
  if (opts?.engineId !== undefined && opts.engineId.trim()) params.set("engine_id", opts.engineId.trim());
  if (opts?.requiresRefs !== undefined) params.set("requires_refs", String(opts.requiresRefs));
  if (opts?.requiresInpaint !== undefined) params.set("requires_inpaint", String(opts.requiresInpaint));
  if (opts?.assetKind !== undefined && opts.assetKind.trim()) params.set("asset_kind", opts.assetKind.trim());
  if (opts?.includeUninstalled !== undefined) {
    params.set("include_uninstalled", String(opts.includeUninstalled));
  }
  if (opts?.limit !== undefined) params.set("limit", String(opts.limit));
  if (opts?.projectSlug !== undefined && opts.projectSlug.trim()) {
    params.set("project_slug", opts.projectSlug.trim());
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  const { data } = await requestJson<ModelRecommendResponse>(`/api/models/recommend${qs}`);
  return data;
}

export async function fetchEngineDownloads(engineId: string): Promise<EngineModelDownloadEvent[]> {
  const { data } = await requestJson<{ ok: boolean; downloads: EngineModelDownloadEvent[] }>(
    `/api/engines/${encodeURIComponent(engineId)}/models/downloads`
  );
  return data.downloads;
}

export async function loadEngineModel(
  engineId: string,
  payload: {
    model: string;
    persist_default?: boolean;
    prewarm?: boolean;
    project_slug?: string;
    page_number?: number;
    slot_id?: string;
  }
): Promise<{ status: number; data: Record<string, unknown> | ApprovalRequiredPayload }> {
  return requestJson<Record<string, unknown> | ApprovalRequiredPayload>(
    `/api/engines/${encodeURIComponent(engineId)}/models/load`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function unloadEngineModel(
  engineId: string,
  payload?: { model?: string; reason?: string; clear_default?: boolean }
): Promise<Record<string, unknown>> {
  const { data } = await requestJson<Record<string, unknown>>(
    `/api/engines/${encodeURIComponent(engineId)}/models/unload`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export async function downloadEngineModel(
  engineId: string,
  payload: {
    model: string;
    download_url?: string;
    sha256?: string;
    set_as_default?: boolean;
    async_download?: boolean;
  }
): Promise<{ status: number; data: Record<string, unknown> | ApprovalRequiredPayload }> {
  return requestJson<Record<string, unknown> | ApprovalRequiredPayload>(
    `/api/engines/${encodeURIComponent(engineId)}/models/download`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function listChatThreads(slug: string): Promise<{
  threads: ChatThread[];
  active_thread_id: string | null;
  director_notes: string;
}> {
  const { data } = await requestJson<{
    ok: boolean;
    threads: ChatThread[];
    active_thread_id: string | null;
    director_notes: string;
  }>(`/api/projects/${encodeURIComponent(slug)}/chat/threads`);
  return data;
}

export async function createChatThread(
  slug: string,
  payload?: { title?: string; switch?: boolean }
): Promise<{ thread: ChatThread; project: ProjectState }> {
  const { data } = await requestJson<{ ok: boolean; thread: ChatThread; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/chat/threads`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return { thread: data.thread, project: data.project };
}

export async function updateChatThread(
  slug: string,
  threadId: string,
  payload: { title?: string; activate?: boolean }
): Promise<{ thread: ChatThread; project: ProjectState }> {
  const { data } = await requestJson<{ ok: boolean; thread: ChatThread; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/chat/threads/${encodeURIComponent(threadId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
  return { thread: data.thread, project: data.project };
}

export async function deleteChatThread(
  slug: string,
  threadId: string,
  expirePendingPlans = true
): Promise<ProjectState> {
  const { data } = await requestJson<{ ok: boolean; project: ProjectState }>(
    `/api/projects/${encodeURIComponent(slug)}/chat/threads/${encodeURIComponent(threadId)}?expire_pending_plans=${expirePendingPlans ? "true" : "false"}`,
    { method: "DELETE" }
  );
  return data.project;
}

export async function clearChat(
  slug: string,
  payload?: { thread_id?: string; turn_id?: string; expire_pending_plans?: boolean }
): Promise<{ cleared_turns: number; expired_plan_ids: string[]; project: ProjectState }> {
  const { data } = await requestJson<{
    ok: boolean;
    cleared_turns: number;
    expired_plan_ids: string[];
    project: ProjectState;
  }>(`/api/projects/${encodeURIComponent(slug)}/chat/clear`, {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
  });
  return data;
}

export async function distillChatThread(
  slug: string,
  threadId: string,
  payload?: { engine_id?: string | null; model?: string | null; append?: boolean }
): Promise<{ distilled: string; director_notes: string; mode: string; project: ProjectState }> {
  const { data } = await requestJson<{
    ok: boolean;
    distilled: string;
    director_notes: string;
    mode: string;
    project: ProjectState;
  }>(`/api/projects/${encodeURIComponent(slug)}/chat/threads/${encodeURIComponent(threadId)}/distill`, {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
  });
  return data;
}

export interface WorldbookPreviewResponse {
  ok: boolean;
  matched_entries: import("../types/api").WorldbookEntry[];
  matched_ids: string[];
  used_chars: number;
  max_chars: number;
}

export async function previewWorldbookTriggers(
  slug: string,
  payload?: { prompt?: string; page_number?: number | null; thread_id?: string | null }
): Promise<WorldbookPreviewResponse> {
  const { data } = await requestJson<WorldbookPreviewResponse>(
    `/api/projects/${encodeURIComponent(slug)}/worldbook/preview`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export interface ChatTurnSwipeResponse {
  ok: boolean;
  thread_id: string;
  turn: import("../types/api").ChatTurn;
  plan: import("../types/api").ActionPlan | null;
  project: ProjectState;
}

export async function swipeChatTurn(
  slug: string,
  threadId: string,
  turnId: string,
  payload?: {
    engine_id?: string | null;
    model?: string | null;
    active_page_number?: number | null;
    active_slot_id?: string | null;
    attach_active_slot_image?: boolean;
    temperature?: number;
  }
): Promise<ChatTurnSwipeResponse> {
  const { data } = await requestJson<ChatTurnSwipeResponse>(
    `/api/projects/${encodeURIComponent(slug)}/chat/threads/${encodeURIComponent(threadId)}/turns/${encodeURIComponent(turnId)}/swipe`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export async function selectChatTurnSwipe(
  slug: string,
  threadId: string,
  turnId: string,
  swipeIndex: number
): Promise<ChatTurnSwipeResponse> {
  const { data } = await requestJson<ChatTurnSwipeResponse>(
    `/api/projects/${encodeURIComponent(slug)}/chat/threads/${encodeURIComponent(threadId)}/turns/${encodeURIComponent(turnId)}/swipe`,
    {
      method: "PATCH",
      body: JSON.stringify({ swipe_index: swipeIndex }),
    }
  );
  return data;
}

export interface CastSheetResponse {
  ok: boolean;
  profile_id: string;
  state_id?: string | null;
  engine_id?: string | null;
  model?: string | null;
  model_family?: string;
  sufficiency?: "recommended" | "usable" | "limited" | "insufficient" | string;
  sufficiency_reason?: string;
  pose_preset?: string;
  pose_controlnet_used?: string | null;
  warnings?: string[];
  width?: number;
  height?: number;
  seed?: number;
  sheet_layout?: string;
  art_style?: string;
  positive_prompt?: string;
  negative_prompt?: string;
  sheet_path?: string;
  views?: string[];
  cast_member: CastMember;
  project: ProjectState;
}

export interface CastSheetPreviewResponse {
  ok: boolean;
  profile_id: string;
  engine_id: string;
  engine_name: string;
  model: string | null;
  model_family?: string;
  sufficiency?: "recommended" | "usable" | "limited" | "insufficient" | string;
  sufficiency_reason?: string;
  supports_reference?: boolean;
  supports_pose_controlnet?: boolean;
  pose_controlnet_file?: string | null;
  use_pose_controlnet?: boolean;
  width: number;
  height: number;
  seed: number;
  sheet_layout: string;
  pose_preset?: string;
  art_style: string;
  positive_prompt: string;
  negative_prompt: string;
  raw_prompt_override: boolean;
  reference_image_path: string | null;
  source_fields: Record<string, unknown>;
  warnings: string[];
}

export interface CastSheetPayload {
  image_path?: string;
  generate?: boolean;
  state_id?: string | null;
  engine_id?: string | null;
  model?: string | null;
  use_qwen_charsheet?: boolean;
  seed?: number | null;
  sheet_layout?: string | null;
  pose_preset?: string | null;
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

export interface CastTurnaroundPayload {
  hero_image_path?: string | null;
  engine_id?: string | null;
  model?: string | null;
  art_style?: string | null;
  sheet_notes?: string | null;
  pose_preset?: string | null;
  seed?: number | null;
  allow_insufficient_override?: boolean;
}

export type { CastSheetQaReport } from "../types/api";

export interface CastSheetQaResponse {
  ok: boolean;
  profile_id: string;
  state_id?: string | null;
  sheet_path: string;
  qa_report: import("../types/api").CastSheetQaReport;
  cast_member?: CastMember;
  project?: ProjectState;
}

export async function auditCastSheet(
  slug: string,
  profileId: string,
  payload: {
    sheet_path?: string | null;
    use_vlm?: boolean;
    engine_id?: string | null;
    vlm_model?: string | null;
    sheet_layout?: string | null;
    state_id?: string | null;
    stateId?: string | null;
  } = {}
): Promise<CastSheetQaResponse> {
  const { stateId, state_id, ...rest } = payload;
  const resolvedStateId = state_id !== undefined ? state_id : stateId;
  const bodyPayload =
    resolvedStateId !== undefined ? { ...rest, state_id: resolvedStateId } : rest;
  const { data } = await requestJson<CastSheetQaResponse>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/sheet/qa`,
    {
      method: "POST",
      body: JSON.stringify(bodyPayload),
    }
  );
  return data;
}

export async function previewCastSheet(
  slug: string,
  profileId: string,
  payload: CastSheetPayload
): Promise<CastSheetPreviewResponse> {
  const { data } = await requestJson<CastSheetPreviewResponse>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/sheet/preview`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function buildCastTurnaroundSheet(
  slug: string,
  profileId: string,
  payload: CastTurnaroundPayload
): Promise<{ status: number; data: CastSheetResponse | ApprovalRequiredPayload }> {
  return requestJson<CastSheetResponse | ApprovalRequiredPayload>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/sheet/turnaround`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function pinOrGenerateCastSheet(
  slug: string,
  profileId: string,
  payload: CastSheetPayload
): Promise<{ status: number; data: CastSheetResponse | ApprovalRequiredPayload }> {
  return requestJson<CastSheetResponse | ApprovalRequiredPayload>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/sheet`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export async function removeCastSheet(
  slug: string,
  profileId: string,
  imagePath?: string,
  stateId?: string | null
): Promise<CastSheetResponse> {
  const params = new URLSearchParams();
  if (imagePath !== undefined && imagePath.trim()) {
    params.set("image_path", imagePath.trim());
  }
  if (stateId !== undefined && stateId !== null && stateId.trim()) {
    params.set("state_id", stateId.trim());
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  const { data } = await requestJson<CastSheetResponse>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/sheet${qs}`,
    {
      method: "DELETE",
    }
  );
  return data;
}

export const deleteCastSheet = removeCastSheet;

export async function fetchFonts(): Promise<FontsResponse> {
  const { data } = await requestJson<FontsResponse>("/api/fonts");
  return data;
}

export async function listStylePresets(): Promise<{ presets: StylePresetInfo[] }> {
  const { data } = await requestJson<{ ok?: boolean; presets: StylePresetInfo[] }>(
    "/api/style-presets"
  );
  return { presets: data.presets };
}

export async function lintProjectScript(
  slug: string,
  body?: { auto_clean?: boolean; strict?: boolean }
): Promise<{ ok: boolean; report: ScriptLintReport; project: ProjectState }> {
  const { data } = await requestJson<{
    ok: boolean;
    report: ScriptLintReport;
    project: ProjectState;
  }>(`/api/projects/${encodeURIComponent(slug)}/script/lint`, {
    method: "POST",
    body: JSON.stringify(body ?? {}),
  });
  return data;
}

export async function cloneNextChapter(
  slug: string,
  body: CloneNextChapterRequest = {}
): Promise<{ ok: boolean; source_slug: string; project: ProjectState }> {
  const { data } = await requestJson<{
    ok: boolean;
    source_slug: string;
    project: ProjectState;
  }>(`/api/projects/${encodeURIComponent(slug)}/clone-chapter`, {
    method: "POST",
    body: JSON.stringify(body),
  });
  return data;
}

export async function setSlotActiveRender(
  slug: string,
  slotId: string,
  renderId: string,
  pageNumber?: number
): Promise<{
  ok: boolean;
  page_number: number;
  slot: Slot;
  recomposited: boolean;
  project: ProjectState;
}> {
  const { data } = await requestJson<{
    ok: boolean;
    page_number: number;
    slot: Slot;
    recomposited: boolean;
    project: ProjectState;
  }>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/active-render`,
    {
      method: "POST",
      body: JSON.stringify({
        render_id: renderId,
        ...(pageNumber !== undefined ? { page_number: pageNumber } : {}),
      }),
    }
  );
  return data;
}

export async function fetchRecentTelemetry(opts?: {
  slug?: string | null;
  limit?: number;
}): Promise<TelemetryRecentResponse> {
  const params = new URLSearchParams();
  if (opts?.slug) params.set("slug", opts.slug);
  if (opts?.limit) params.set("limit", String(opts.limit));
  const qs = params.toString();
  const { data } = await requestJson<TelemetryRecentResponse>(
    `/api/telemetry/recent${qs ? `?${qs}` : ""}`
  );
  return data;
}

export async function clearRecentTelemetry(
  slug: string
): Promise<{ ok: boolean; slug: string; removed: number }> {
  const { data } = await requestJson<{ ok: boolean; slug: string; removed: number }>(
    `/api/telemetry/recent?slug=${encodeURIComponent(slug)}`,
    { method: "DELETE" }
  );
  return data;
}

export async function fetchProjectDiagnostics(
  slug: string
): Promise<ProjectDiagnosticsResponse> {
  const { data } = await requestJson<ProjectDiagnosticsResponse>(
    `/api/projects/${encodeURIComponent(slug)}/diagnostics`
  );
  return data;
}

export async function fetchAudioCatalog(): Promise<AudioCatalogResponse> {
  const { data } = await requestJson<AudioCatalogResponse>("/api/audio/catalog");
  return data;
}

export async function generateLyriaScore(
  slug: string,
  payload: GenerateLyriaScoreRequest = {}
): Promise<GenerateLyriaScoreResponse> {
  const { data } = await requestJson<GenerateLyriaScoreResponse>(
    `/api/projects/${encodeURIComponent(slug)}/audio/generate-score`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function buildStoryboard(
  slug: string,
  payload: StoryboardBuildRequest
): Promise<StoryboardBuildResponse> {
  const { data } = await requestJson<StoryboardBuildResponse>(
    `/api/projects/${encodeURIComponent(slug)}/storyboard`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function getPlaybackScript(
  slug: string,
  opts?: {
    voiceMode?: PlaybackVoiceMode;
    singleVoiceInstruct?: string;
    includeSfx?: boolean;
    startPage?: number;
    engineId?: string | null;
    musicTheme?: string | null;
    dynamicPageScores?: boolean;
  }
): Promise<PlaybackScriptResponse> {
  const params = new URLSearchParams();
  if (opts?.voiceMode) params.set("voice_mode", opts.voiceMode);
  if (opts?.singleVoiceInstruct) params.set("single_voice_instruct", opts.singleVoiceInstruct);
  if (opts?.includeSfx !== undefined) params.set("include_sfx", String(opts.includeSfx));
  if (opts?.startPage !== undefined) params.set("start_page", String(opts.startPage));
  if (opts?.engineId) params.set("engine_id", opts.engineId);
  if (opts?.musicTheme) params.set("music_theme", opts.musicTheme);
  if (opts?.dynamicPageScores !== undefined) {
    params.set("dynamic_page_scores", String(opts.dynamicPageScores));
  }
  const qs = params.toString();
  const { data } = await requestJson<PlaybackScriptResponse>(
    `/api/projects/${encodeURIComponent(slug)}/playback/script${qs ? `?${qs}` : ""}`
  );
  return data;
}

export async function synthesizePlaybackBeats(
  slug: string,
  payload: {
    beat_id?: string;
    beat_ids?: string[];
    voice_mode?: PlaybackVoiceMode;
    single_voice_instruct?: string;
    include_sfx?: boolean;
    start_page?: number;
    engine_id?: string | null;
    music_theme?: string | null;
    dynamic_page_scores?: boolean;
    force?: boolean;
  }
): Promise<SynthesizeBeatResult & { results?: SynthesizeBeatResult[] }> {
  const { data } = await requestJson<SynthesizeBeatResult & { results?: SynthesizeBeatResult[] }>(
    `/api/projects/${encodeURIComponent(slug)}/playback/synthesize`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function previewVoice(
  slug: string,
  payload: {
    text: string;
    instruct?: string;
    cast_id?: string | null;
    voice?: string | null;
    voice_id?: string | null;
    speed?: number;
    engine_id?: string | null;
    exaggeration?: number | null;
    cfg_weight?: number | null;
  }
): Promise<SynthesizeBeatResult> {
  const reqBody = {
    ...payload,
    voice: payload.voice ?? payload.voice_id ?? undefined,
  };
  const { data } = await requestJson<SynthesizeBeatResult>(
    `/api/projects/${encodeURIComponent(slug)}/playback/voice-preview`,
    {
      method: "POST",
      body: JSON.stringify(reqBody),
    }
  );
  return data;
}

export async function exportAudioDrama(
  slug: string,
  payload: ExportAudioDramaRequest = {}
): Promise<ExportAudioDramaResponse> {
  const { data } = await requestJson<ExportAudioDramaResponse>(
    `/api/projects/${encodeURIComponent(slug)}/playback/export-mix`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function uploadCastVoiceRef(
  slug: string,
  profileId: string,
  file: File,
  refText = ""
): Promise<CastVoiceRefResponse> {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("ref_text", refText);
  const resp = await fetch(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/voice-ref`,
    {
      method: "POST",
      body: fd,
    }
  );
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(
      typeof (data as { detail?: unknown })?.detail === "string"
        ? (data as { detail: string }).detail
        : `Voice reference upload failed (HTTP ${resp.status})`
    );
  }
  return data as CastVoiceRefResponse;
}

export async function deleteCastVoiceRef(
  slug: string,
  profileId: string
): Promise<CastVoiceRefResponse> {
  const { data } = await requestJson<CastVoiceRefResponse>(
    `/api/projects/${encodeURIComponent(slug)}/cast/${encodeURIComponent(profileId)}/voice-ref`,
    {
      method: "DELETE",
    }
  );
  return data;
}

export async function exportMotionComicVideo(
  slug: string,
  payload: ExportMotionComicRequest = {}
): Promise<ExportMotionComicResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<ExportMotionComicResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/export/video`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function exportEpisodeReel(
  slug: string,
  payload: ExportEpisodeReelRequest = {}
): Promise<ExportEpisodeReelResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<ExportEpisodeReelResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/export/episode-reel`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function fetchJobStatus<TResult = Record<string, unknown>>(
  jobId: string
): Promise<StudioJobStatusResponse<TResult>> {
  const { data } = await requestJson<StudioJobStatusResponse<TResult>>(
    `/api/jobs/${encodeURIComponent(jobId)}`
  );
  return data;
}

export async function cancelBackgroundJob(
  jobId: string
): Promise<{ ok: boolean; job_id: string; status?: string | null; cancelled: boolean }> {
  const { data } = await requestJson<{
    ok: boolean;
    job_id: string;
    status?: string | null;
    cancelled: boolean;
  }>(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
  return data;
}

export async function runSlotShootout(
  slug: string,
  slotId: string,
  payload: SlotShootoutRequest
): Promise<SlotShootoutResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<SlotShootoutResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/shootout`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function promoteShootoutWinner(
  slug: string,
  slotId: string,
  payload: SlotShootoutPromoteRequest
): Promise<SlotShootoutPromoteResponse> {
  const { data } = await requestJson<SlotShootoutPromoteResponse>(
    `/api/projects/${encodeURIComponent(slug)}/slots/${encodeURIComponent(slotId)}/shootout/promote`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

export async function autoCastVoices(
  slug: string,
  overwrite = false
): Promise<AutoCastVoicesResponse> {
  const { data } = await requestJson<AutoCastVoicesResponse>(
    `/api/projects/${encodeURIComponent(slug)}/playback/auto-cast-voices`,
    {
      method: "POST",
      body: JSON.stringify({ overwrite }),
    }
  );
  return data;
}

export async function fetchChapterStatus(
  slug: string
): Promise<ChapterProductionJob | null> {
  const { data } = await requestJson<{
    ok: boolean;
    slug: string;
    job: ChapterProductionJob | null;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/status`);
  return data.job ?? null;
}

export async function startChapterProduction(
  slug: string,
  payload: ChapterStartRequest = {}
): Promise<ChapterProductionJob> {
  const { data } = await requestJson<{
    ok: boolean;
    slug: string;
    job: ChapterProductionJob;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/start`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data.job;
}

export async function pauseChapterProduction(
  slug: string
): Promise<ChapterProductionJob> {
  const { data } = await requestJson<{
    ok: boolean;
    slug: string;
    job: ChapterProductionJob;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/pause`, {
    method: "POST",
  });
  return data.job;
}

export async function resumeChapterProduction(
  slug: string
): Promise<ChapterProductionJob> {
  const { data } = await requestJson<{
    ok: boolean;
    slug: string;
    job: ChapterProductionJob;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/resume`, {
    method: "POST",
  });
  return data.job;
}

export async function approveChapterGreenlight(
  slug: string
): Promise<{ ok: boolean; job: ChapterProductionJob }> {
  const { data } = await requestJson<{
    ok: boolean;
    slug?: string;
    job: ChapterProductionJob;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/greenlight`, {
    method: "POST",
    body: JSON.stringify({}),
  });
  return data;
}

export async function cancelChapterProduction(
  slug: string
): Promise<ChapterProductionJob> {
  const { data } = await requestJson<{
    ok: boolean;
    slug: string;
    job: ChapterProductionJob;
  }>(`/api/projects/${encodeURIComponent(slug)}/chapter/cancel`, {
    method: "POST",
  });
  return data.job;
}

export async function upsertLocation(
  slug: string,
  payload: {
    id?: string;
    name: string;
    visual_description?: string;
    lighting_mood?: string;
    ambient_mood?: string;
    art_style?: string;
    notes?: string;
  }
): Promise<ProjectState> {
  const { data } = await requestJson<{
    ok: boolean;
    project: ProjectState;
  }>(`/api/projects/${encodeURIComponent(slug)}/locations`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data.project;
}

export async function deleteLocation(
  slug: string,
  locationId: string
): Promise<ProjectState> {
  const { data } = await requestJson<{
    ok: boolean;
    project: ProjectState;
  }>(
    `/api/projects/${encodeURIComponent(slug)}/locations/${encodeURIComponent(locationId)}`,
    { method: "DELETE" }
  );
  return data.project;
}

export async function generateLocationSheet(
  slug: string,
  locationId: string,
  payload: { engine_id?: string | null; model?: string | null } = {}
): Promise<{
  status: number;
  data: { ok: boolean; location_id: string; image_path: string; project: ProjectState } | ApprovalRequiredPayload;
}> {
  return requestJson<
    { ok: boolean; location_id: string; image_path: string; project: ProjectState } | ApprovalRequiredPayload
  >(
    `/api/projects/${encodeURIComponent(slug)}/locations/${encodeURIComponent(locationId)}/sheet`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export interface ExportCbzResponse {
  ok: boolean;
  slug: string;
  page_count: number;
  cbz_path: string;
  cbz_url: string;
  comic_info_xml_valid: boolean;
  project: ProjectState;
}

export interface ExportWebtoonResponse {
  ok: boolean;
  slug: string;
  mode: "panels" | "pages";
  width: number;
  slice_height: number;
  total_height: number;
  slice_count: number;
  webtoon_zip_path: string;
  webtoon_zip_url: string;
  slice_paths: string[];
  slice_urls: string[];
  project: ProjectState;
}

export async function exportCbz(
  slug: string,
  payload?: { page_numbers?: number[]; series?: string; writer?: string; publisher?: string }
): Promise<ExportCbzResponse> {
  const { data } = await requestJson<ExportCbzResponse>(
    `/api/projects/${encodeURIComponent(slug)}/export/cbz`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export async function exportWebtoon(
  slug: string,
  payload?: {
    page_numbers?: number[];
    width?: number;
    slice_height?: number;
    gap_px?: number;
    margin_px?: number;
    background?: string;
    mode?: "panels" | "pages";
    include_covers?: boolean;
  }
): Promise<ExportWebtoonResponse> {
  const { data } = await requestJson<ExportWebtoonResponse>(
    `/api/projects/${encodeURIComponent(slug)}/export/webtoon`,
    {
      method: "POST",
      body: JSON.stringify(payload ?? {}),
    }
  );
  return data;
}

export type OnboardingProfileId = "mac_silicon" | "pc_gpu_comfyui" | "cloud_byo_key";

export interface OnboardingCandidateEngine {
  id: string;
  name: string;
  role: EngineRole;
  adapter: AdapterType;
  endpoint: string | null;
  default_model: string | null;
  api_key_env?: string | null;
  selected_by_default: boolean;
  detected: boolean;
  requires_approval: boolean;
  setup_hint?: string | null;
}

export interface OnboardingProfile {
  id: OnboardingProfileId;
  title: string;
  subtitle: string;
  recommended: boolean;
  candidates: OnboardingCandidateEngine[];
}

export interface OnboardingProbeResponse {
  ok: boolean;
  host: {
    os: string;
    arch: string;
    is_apple_silicon: boolean;
    python_version: string;
  };
  recommended_profile: OnboardingProfileId;
  needs_onboarding: boolean;
  existing_engine_ids: string[];
  detected_services: Record<
    string,
    {
      label: string;
      adapter: AdapterType;
      role: EngineRole;
      endpoint: string;
      online: boolean;
      detail: string;
    }
  >;
  env_keys: Record<string, { env_var: string; configured: boolean }>;
  profiles: OnboardingProfile[];
}

export interface OnboardingApplyRequest {
  profile: OnboardingProfileId;
  engines: Array<{
    id?: string | null;
    name: string;
    role: EngineRole;
    adapter: AdapterType;
    enabled?: boolean;
    endpoint?: string | null;
    default_model?: string | null;
    api_key_env?: string | null;
    secret_env?: string | null;
  }>;
  probe_applied?: boolean;
  set_project_defaults_slug?: string | null;
}

export interface OnboardingApplyResponse {
  ok: boolean;
  profile: OnboardingProfileId;
  applied_engine_ids: string[];
  probes: Record<string, Record<string, unknown>>;
  project_defaults_updated: boolean;
  default_image_engine_id: string | null;
  default_writer_engine_id: string | null;
}

export async function probeOnboarding(): Promise<OnboardingProbeResponse> {
  const { data } = await requestJson<OnboardingProbeResponse>("/api/onboarding/probe");
  return data;
}

export async function applyOnboarding(
  payload: OnboardingApplyRequest
): Promise<OnboardingApplyResponse> {
  const { data } = await requestJson<OnboardingApplyResponse>("/api/onboarding/apply", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data;
}

export async function loadSampleProject(): Promise<{ project: ProjectState; created: boolean }> {
  const { data } = await requestJson<{ ok: boolean; created: boolean; project: ProjectState }>(
    "/api/projects/sample",
    {
      method: "POST",
    }
  );
  return { project: data.project, created: Boolean(data.created) };
}

export async function fetchSlopAudit(slug: string): Promise<WritersRoomSlopAuditResponse> {
  const { data } = await requestJson<WritersRoomSlopAuditResponse>(
    `/api/projects/${encodeURIComponent(slug)}/writers-room/slop-audit`
  );
  return data;
}

export async function runStoryCoherenceAudit(
  slug: string,
  payload: { use_llm?: boolean; engine_id?: string | null; model?: string | null; save?: boolean } = {}
): Promise<WritersRoomStoryAuditResponse> {
  const { data } = await requestJson<WritersRoomStoryAuditResponse>(
    `/api/projects/${encodeURIComponent(slug)}/writers-room/story-audit`,
    {
      method: "POST",
      body: JSON.stringify({ use_llm: true, save: true, ...payload }),
    }
  );
  return data;
}

export async function rewriteDialogueWritersRoom(
  slug: string,
  payload: WritersRoomRewriteRequest = {}
): Promise<WritersRoomRewriteResponse & Partial<AsyncJobQueuedResponse>> {
  const { data } = await requestJson<WritersRoomRewriteResponse & Partial<AsyncJobQueuedResponse>>(
    `/api/projects/${encodeURIComponent(slug)}/writers-room/rewrite`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
  return data;
}

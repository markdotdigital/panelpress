import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { reduceModelDownloadEvent } from "../hooks/useProjectStream";
import { B5Canvas } from "./B5Canvas";
import { CanvasToolbar } from "./CanvasToolbar";
import { DirectorChatPane } from "./DirectorChatPane";
import {
  EnginesDrawer,
  filterEngineModelPool,
  resolveAdapterGuardDefaults,
  resolveAdapterSelectionDefaults,
} from "./EnginesDrawer";
import { isImageModelId } from "./CastBibleModal";
import { pickDefaultImageEngineId } from "./ProjectModal";
import { RenderStatusBanner } from "./RenderStatusBanner";
import { TopBar } from "./TopBar";
import {
  filterImageCheckpoints,
  inferModelFamilyHint,
  isNonImageModelName,
} from "../utils/slice3";
import type {
  ActionPlan,
  EngineEntry,
  EngineModelEntry,
  EngineModelsResponse,
  KomaTemplateMeta,
  ProjectState,
} from "../types/api";

function makeProject(): ProjectState {
  const pendingPlan: ActionPlan = {
    plan_id: "plan_pending_1",
    summary: "Stage panel edit",
    autonomy_level: 1,
    actions: [
      {
        action_id: "act_1",
        kind: "edit_text_prompt",
        target_page: 1,
        target_slot_id: "s1",
        targets_locked_or_approved: false,
        requires_protected_node: false,
        summary: "Update s1 prompt",
        diff_preview: { chunk4_scene: "neon rain" },
        tool_name: "update_panel_slot",
        tool_args: { page_number: 1, slot_id: "s1" },
      },
    ],
    requires_approval: true,
    approval_reasons: ["autonomy_l1_requires_approval:edit_text_prompt"],
    status: "proposed",
    created_at: "2026-12-01T00:00:00Z",
  };

  return {
    schema_version: 1,
    slug: "slice4-demo",
    title: "Slice 4 Demo",
    subtitle: "",
    issue_badge: "ISSUE #01",
    synopsis: "",
    autonomy_level: 2,
    default_image_engine_id: "dt-workstation",
    default_writer_engine_id: "writer-mock",
    cast: {},
    director_notes: "Always keep rain reflections cyan.",
    pages: [
      {
        page_number: 1,
        template_id: "front_cover_hero",
        scene_header: "Act 1",
        cover_meta: null,
        composite_path: null,
        snapshots: [],
        slots: {
          s1: {
            slot_id: "s1",
            panel_id: "p1_s1",
            panel_type: "character",
            shot_scale: "medium_shot",
            chunks: ["heroine", "coat", "looking", "rain"],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.75,
            crop_center: [0.5, 0.4],
            approval_state: "draft",
            locked: false,
            active_render_id: null,
            renders: [],
            balloons: [],
            captions: [],
            sfx: [],
            seed: null,
            engine_id: null,
            model: null,
            sampler: null,
            steps: null,
            cfg_scale: null,
            clip_skip: null,
            shift: null,
          },
          s2: {
            slot_id: "s2",
            panel_id: "p1_s2",
            panel_type: "environment",
            shot_scale: "wide_shot",
            chunks: ["city", "neon", "no humans", "rain"],
            negative_prompt: "",
            character_profile_ids: [],
            reference_images: [],
            lora_name: null,
            lora_strength: 0.75,
            crop_center: [0.5, 0.5],
            approval_state: "draft",
            locked: false,
            active_render_id: null,
            renders: [],
            balloons: [],
            captions: [],
            sfx: [],
            seed: null,
            engine_id: null,
            model: null,
            sampler: null,
            steps: null,
            cfg_scale: null,
            clip_skip: null,
            shift: null,
          },
        },
      },
    ],
    chat_history: [
      {
        turn_id: "turn_u1",
        role: "user",
        content: "Make the rain cyan",
        model: null,
        engine_id: null,
        mode: null,
        elapsed_sec: null,
        reasoning: null,
        tool_trace: [],
        plan_id: null,
        created_at: "2026-12-01T00:00:00Z",
      },
      {
        turn_id: "turn_a1",
        role: "assistant",
        content: "Staged prompt update.",
        model: "qwen3",
        engine_id: "writer-mock",
        mode: "lm_studio",
        elapsed_sec: 0.4,
        reasoning: null,
        tool_trace: [],
        plan_id: "plan_pending_1",
        created_at: "2026-12-01T00:00:01Z",
      },
    ],
    chat_threads: [
      {
        thread_id: "thr_main",
        title: "Main",
        messages: [
          {
            turn_id: "turn_u1",
            role: "user",
            content: "Make the rain cyan",
            model: null,
            engine_id: null,
            mode: null,
            elapsed_sec: null,
            reasoning: null,
            tool_trace: [],
            plan_id: null,
            created_at: "2026-12-01T00:00:00Z",
          },
          {
            turn_id: "turn_a1",
            role: "assistant",
            content: "Staged prompt update.",
            model: "qwen3",
            engine_id: "writer-mock",
            mode: "lm_studio",
            elapsed_sec: 0.4,
            reasoning: null,
            tool_trace: [],
            plan_id: "plan_pending_1",
            created_at: "2026-12-01T00:00:01Z",
          },
        ],
        created_at: "2026-12-01T00:00:00Z",
        updated_at: "2026-12-01T00:00:01Z",
      },
      {
        thread_id: "thr_page2",
        title: "Page 2 Action",
        messages: [],
        created_at: "2026-12-01T00:01:00Z",
        updated_at: "2026-12-01T00:01:00Z",
      },
    ],
    active_thread_id: "thr_main",
    action_plans: [pendingPlan],
    pdf_path: null,
    continuity_sheet_path: null,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:01:00Z",
  };
}

function makeEngines(): EngineEntry[] {
  return [
    {
      id: "dt-workstation",
      name: "Workstation Draw Things",
      role: "image",
      adapter: "draw_things_grpc",
      enabled: true,
      endpoint: "workstation.local:7859",
      secret_env: null,
      api_key_env: null,
      default_model: "nova_anime_xl_il_v6_q8p.ckpt",
      npu_cap_pct: 88,
      device_limits: null,
      guard_policy: null,
      extra: {},
      last_probe: {
        engine_id: "dt-workstation",
        adapter: "draw_things_grpc",
        status: "online",
        online: true,
        url: "grpc+tls://workstation.local:7859",
        protocol: "grpc",
        active_model: "nova_anime_xl_il_v6_q8p.ckpt",
        models: ["nova_anime_xl_il_v6_q8p.ckpt"],
        vlm_models: [],
        loaded_models: [],
        inventory: {},
        samplers: [],
        headroom: null,
        npu_used: null,
        npu_cap: null,
        npu_headroom: null,
        shared_secret_missing: false,
        wedged: false,
        error: null,
        details: {},
        probed_at: "2026-12-01T00:00:00Z",
      },
      approval: null,
    },
  ];
}

describe("Slice 4 UI & SSE components", () => {
  it("reduces engine.model_download SSE events cleanly", () => {
    let state = reduceModelDownloadEvent(
      {},
      {
        job_id: "dl_1",
        engine_id: "dt-workstation",
        model: "flux_1_schnell_q8p.ckpt",
        status: "downloading",
        bytes_done: 500,
        bytes_total: 1000,
        pct: 50,
        message: "Downloading flux_1_schnell_q8p.ckpt",
      }
    );
    expect(state["dt-workstation:flux_1_schnell_q8p.ckpt"].pct).toBe(50);
    expect(state["dt-workstation:flux_1_schnell_q8p.ckpt"].status).toBe("downloading");

    state = reduceModelDownloadEvent(state, {
      job_id: "dl_1",
      engine_id: "dt-workstation",
      model: "flux_1_schnell_q8p.ckpt",
      status: "completed",
      bytes_done: 1000,
      bytes_total: 1000,
      pct: 100,
      message: "Installed",
    });
    expect(state["dt-workstation:flux_1_schnell_q8p.ckpt"].pct).toBe(100);
    expect(state["dt-workstation:flux_1_schnell_q8p.ckpt"].status).toBe("completed");
  });

  it("renders DirectorChatPane Thread Bar, Rewind button, and Director Notes toggle", () => {
    const project = makeProject();
    const html = renderToStaticMarkup(
      <DirectorChatPane
        project={project}
        engines={makeEngines()}
        activePageNumber={1}
        activeSlotId="s1"
        lastPlanPreview={null}
        onChangeAutonomy={async () => {}}
        onChangeWriterEngine={async () => {}}
        onSendChat={async () => {}}
        onCreateThread={async () => {}}
        onSwitchThread={async () => {}}
        onRenameThread={async () => {}}
        onDeleteThread={async () => {}}
        onClearChat={async () => {}}
        onDistillThread={async () => {}}
        onSaveDirectorNotes={async () => {}}
      />
    );

    expect(html).toContain('data-testid="chat-thread-select"');
    expect(html).toContain("Main (2)");
    expect(html).toContain("Page 2 Action (0)");
    expect(html).toContain('data-testid="chat-thread-new"');
    expect(html).toContain('data-testid="chat-clear-btn"');
    expect(html).toContain('data-testid="chat-thread-delete"');
    expect(html).toContain('data-testid="chat-thread-rename-btn"');
    expect(html).toContain('data-testid="director-notes-toggle"');
    expect(html).toContain("Active");
    expect(html).toContain('data-testid="rewind-turn-turn_u1"');
  });

  it("renders EnginesDrawer Models toggle and Unload button", () => {
    const mockFetch = vi.fn(
      async (): Promise<EngineModelsResponse> => ({
        ok: true,
        engine_id: "dt-workstation",
        adapter: "draw_things_grpc",
        status: "online",
        online: true,
        active_model: "nova_anime_xl_il_v6_q8p.ckpt",
        default_model: "nova_anime_xl_il_v6_q8p.ckpt",
        node_agent_configured: false,
        installed_count: 1,
        catalog_count: 2,
        models: [],
        active_downloads: [],
      })
    );
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={makeEngines()}
        modelDownloads={{
          "dt-workstation:flux_1_schnell_q8p.ckpt": {
            job_id: "dl_1",
            engine_id: "dt-workstation",
            model: "flux_1_schnell_q8p.ckpt",
            status: "downloading",
            bytes_done: 250,
            bytes_total: 1000,
            pct: 25,
            message: "Downloading",
          },
        }}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
        onFetchModels={mockFetch}
      />
    );

    expect(html).toContain('data-testid="toggle-models-dt-workstation"');
    expect(html).toContain('data-testid="unload-models-dt-workstation"');
  });

  it("separates Checkpoints, LoRAs, Catalog, Support tabs and hides Load button on LoRAs", () => {
    const engines = makeEngines();
    const modelsResp: EngineModelsResponse = {
      ok: true,
      engine_id: "dt-workstation",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      active_model: "nova_anime_xl_il_v6_q8p.ckpt",
      default_model: "nova_anime_xl_il_v6_q8p.ckpt",
      node_agent_configured: false,
      installed_count: 1,
      catalog_count: 1,
      lora_installed_count: 1,
      lora_catalog_count: 1,
      support_count: 1,
      catalog_source: "remote",
      models: [
        {
          file: "nova_anime_xl_il_v6_q8p.ckpt",
          name: "Nova Anime XL",
          family: "sdxl",
          asset_kind: "checkpoint",
          media_type: "image",
          installed: true,
          loaded: true,
          source: "both",
        },
      ],
      loras: [
        {
          file: "style_lora_f16.ckpt",
          name: "Style LoRA",
          family: "qwen",
          asset_kind: "lora",
          media_type: "image",
          installed: true,
          loaded: false,
          source: "installed",
        },
      ],
      support_assets: [
        {
          file: "qwen_image_2.1_vae_f16.ckpt",
          name: "qwen_image_2.1_vae_f16.ckpt",
          family: "qwen",
          asset_kind: "support",
          media_type: "image",
          installed: true,
          loaded: false,
          source: "installed",
        },
      ],
      active_downloads: [],
    };

    const htmlLoras = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={engines}
        defaultExpandedModelsId="dt-workstation"
        defaultModelTab="loras"
        initialModelsByEngine={{ "dt-workstation": modelsResp }}
        modelDownloads={{
          "dt-workstation:bad_model.ckpt": {
            job_id: "dl_fail",
            engine_id: "dt-workstation",
            model: "bad_model.ckpt",
            status: "failed",
            bytes_done: 0,
            bytes_total: 0,
            pct: 0,
            message: "HTTP 404 Not Found",
          },
        }}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );

    expect(htmlLoras).toContain('data-testid="models-tab-installed-dt-workstation"');
    expect(htmlLoras).toContain("Checkpoints (1)");
    expect(htmlLoras).toContain('data-testid="models-tab-loras-dt-workstation"');
    expect(htmlLoras).toContain("LoRAs (1)");
    expect(htmlLoras).toContain('data-testid="models-tab-support-dt-workstation"');
    expect(htmlLoras).toContain("Support (1)");
    expect(htmlLoras).toContain("Installed LoRA");
    expect(htmlLoras).not.toContain('data-testid="load-model-dt-workstation-style_lora_f16.ckpt"');
    expect(htmlLoras).toContain("HTTP 404 Not Found");
  });

  it("renders loaded LLM names and 1-click Unload LM Studio action in Headroom block", () => {
    const baseDt = makeEngines()[0];
    const dtWithHeadroom: EngineEntry = {
      ...baseDt,
      last_probe: {
        ...baseDt.last_probe,
        status: "degraded",
        headroom: {
          eligible: false,
          reasons: ["LM Studio has model loaded (qwen/qwen3.5-35b-a3b (20.6 GB); limit 4.0 GB — unload in Engines drawer)"],
          reason: "LM Studio has model loaded",
          online: true,
          protocol: "grpc",
          url: "grpc+tls://workstation.local:7859",
          model: "qwen_image_2.1_turbo_q8p.ckpt",
          wedged: false,
          wedged_reason: "",
          headroom_reachable: true,
          headroom_url: "http://workstation.local:7866/status",
          power_source: "ac",
          battery_pct: 100,
          lid_closed: false,
          total_ram_gb: 64,
          memory_free_pct: 10,
          memory_available_gb: 3.6,
          expected_footprint_gb: 10,
          safety_margin_gb: 6,
          remaining_after_render_gb: -6.4,
          lmstudio_loaded_models: [{ id: "qwen/qwen3.5-35b-a3b", size_gb: 20.6 }],
          approval: null,
        },
      },
    };
    const lmsEngine: EngineEntry = {
      id: "mac-lmstudio",
      name: "Workstation LM Studio",
      role: "writer",
      adapter: "lm_studio",
      enabled: false,
      endpoint: "http://workstation.local:1234",
      secret_env: null,
      api_key_env: null,
      default_model: null,
      npu_cap_pct: 88,
      device_limits: null,
      guard_policy: null,
      extra: {},
      last_probe: {
        engine_id: "mac-lmstudio",
        adapter: "lm_studio",
        status: "offline",
        online: false,
        url: "http://workstation.local:1234",
        protocol: "http",
        active_model: null,
        models: [],
        vlm_models: [],
        loaded_models: [],
        inventory: {},
        samplers: [],
        headroom: null,
        npu_used: null,
        npu_cap: null,
        npu_headroom: null,
        shared_secret_missing: false,
        wedged: false,
        error: null,
        details: {},
        probed_at: "2026-12-01T00:00:00Z",
      },
      approval: null,
    };

    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[dtWithHeadroom, lmsEngine]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );

    expect(html).toContain("qwen/qwen3.5-35b-a3b (20.6 GB)");
    expect(html).toContain('data-testid="headroom-unload-lmstudio-dt-workstation"');
    expect(html).toContain('data-testid="recheck-headroom-dt-workstation"');
  });

  it("renders RenderStatusBanner batch progress, step %, elapsed timer, and Stop Batch button", () => {
    const html = renderToStaticMarkup(
      <RenderStatusBanner
        activePageNumber={3}
        busyAction="render_page"
        batchState={{
          pageNumber: 3,
          slotOrder: ["s1", "s2", "s3"],
          completedSlots: ["s1"],
          failedSlots: [],
          activeSlotId: "s2",
          engineName: "Mac Draw Things",
          model: "nova_anime_xl_f16.ckpt",
          startedAt: Date.now() - 25_000,
          stopping: false,
        }}
        renderProgress={{
          "p3:s2": {
            job_id: "job_1",
            slot_id: "s2",
            page_number: 3,
            step: 14,
            total_steps: 24,
            stage: "sampling",
            status: "rendering",
          },
          "p3:s3": {
            job_id: "",
            slot_id: "s3",
            page_number: 3,
            step: 0,
            total_steps: 0,
            stage: "Queued",
            status: "queued",
          },
        }}
        onStopBatch={() => {}}
        onJumpToPage={() => {}}
      />
    );

    expect(html).toContain('data-testid="render-status-banner"');
    expect(html).toContain("Rendering Page 3 · S2 (2 of 3)");
    expect(html).toContain("nova_anime_xl_f16.ckpt");
    expect(html).toContain("Sampling step 14/24 (58%)");
    expect(html).toContain('data-testid="stop-render-batch-btn"');
    expect(html).toContain('data-testid="batch-chip-s1"');
    expect(html).toContain("S1 · ✓");
    expect(html).toContain("S2 · 58%");
    expect(html).toContain("S3 · Queued");
  });

  it("prefers live SSE primary model over stale batchState model and maps friendly model labels", () => {
    const html = renderToStaticMarkup(
      <RenderStatusBanner
        activePageNumber={3}
        busyAction="render_page"
        batchState={{
          pageNumber: 3,
          slotOrder: ["s1", "s2"],
          completedSlots: [],
          failedSlots: [],
          activeSlotId: "s1",
          engineName: "Mac Draw Things",
          model: "qwen_image_2.1_turbo_q8p.ckpt",
          startedAt: Date.now() - 5_000,
          stopping: false,
        }}
        renderProgress={{
          "p3:s1": {
            job_id: "job_live",
            slot_id: "s1",
            page_number: 3,
            step: 2,
            total_steps: 20,
            stage: "sampling",
            status: "rendering",
            model: "flux_3_klein_q8p.ckpt",
          },
        }}
        modelLabels={{
          "flux_3_klein_q8p.ckpt": "FLUX.3 [klein] 5.6B",
          "qwen_image_2.1_turbo_q8p.ckpt": "Qwen Image 2.1 Turbo",
        }}
        onStopBatch={() => {}}
      />
    );

    expect(html).toContain("Mac Draw Things · FLUX.3 [klein] 5.6B");
    expect(html).not.toContain("qwen_image_2.1_turbo_q8p.ckpt");
  });

  it("renders live preview image and progress card inside B5Canvas slot overlay even when page is composited", () => {
    const project = makeProject();
    const page = {
      ...project.pages[0],
      composite_path: "pages/page_001.png",
    };
    const tplMeta: KomaTemplateMeta = {
      description: "2-panel test",
      is_cover: false,
      cover_role: null,
      slot_count: 2,
      inset_slots: [],
      slots: [
        {
          slot_id: "s1",
          role: "Hero",
          bbox: [40, 40, 600, 860],
          polygon: [
            [40, 40],
            [600, 40],
            [600, 860],
            [40, 860],
          ],
          is_inset: false,
          native_size: [1024, 1024],
        },
        {
          slot_id: "s2",
          role: "Inset",
          bbox: [620, 40, 1240, 860],
          polygon: [
            [620, 40],
            [1240, 40],
            [1240, 860],
            [620, 860],
          ],
          is_inset: false,
          native_size: [1024, 1024],
        },
      ],
    };

    const html = renderToStaticMarkup(
      <B5Canvas
        slug={project.slug}
        page={page}
        templateMeta={tplMeta}
        mode="view"
        activeSlotId="s2"
        renderProgress={{
          "p1:s2": {
            job_id: "job_live",
            slot_id: "s2",
            page_number: 1,
            step: 8,
            total_steps: 24,
            stage: "sampling",
            status: "rendering",
            model: "nova_anime_xl_f16.ckpt",
            preview_b64_jpeg: "QUJDREVGRw==",
          },
        }}
        engines={makeEngines()}
        defaultImageEngineId="dt-workstation"
        cacheBust={1}
        onSelectSlot={() => {}}
        onSwipePage={() => {}}
        onToggleSlotLock={async () => {}}
        onCommitLettering={async () => {}}
        onExitLetterMode={() => {}}
        onSubmitInpaint={async () => {}}
      />
    );

    expect(html).toContain("data:image/jpeg;base64,QUJDREVGRw==");
    expect(html).toContain('data-testid="slot-progress-overlay-s2"');
    expect(html).toContain("8/24 sampling · 33%");
    expect(html).toContain("nova_anime_xl_f16.ckpt");
  });

  it("renders external cross-tab busy notice, Retry Failed banner, Render Missing button, and Busy TopBar badge", () => {
    const bannerHtml = renderToStaticMarkup(
      <RenderStatusBanner
        activePageNumber={4}
        renderProgress={{}}
        batchState={null}
        busyAction={null}
        externalBusyEngines={[
          {
            engineId: "mac-drawthings",
            engineName: "Mac Draw Things",
            activeRender: {
              job_id: "job_ext",
              project_slug: "goldilocks-live-v5",
              page_number: 2,
              slot_id: "s3",
              panel_id: "p2_s3",
              model: "qwen.ckpt",
              started_at: 1000,
              elapsed_sec: 42,
              kind: "render",
            },
          },
        ]}
        failedBatch={{
          pageNumber: 4,
          slotIds: ["s3", "s4"],
          engineName: "Mac Draw Things",
        }}
        onRetryFailed={() => {}}
        onDismissFailed={() => {}}
      />
    );

    expect(bannerHtml).toContain('data-testid="external-busy-banner"');
    expect(bannerHtml).toContain("Mac Draw Things busy: goldilocks-live-v5 · P2 S3 (0:42)");
    expect(bannerHtml).toContain('data-testid="failed-batch-banner"');
    expect(bannerHtml).toContain('data-testid="retry-failed-slots-btn"');
    expect(bannerHtml).toContain("Retry Failed (2)");

    const castSheetBannerHtml = renderToStaticMarkup(
      <RenderStatusBanner
        activePageNumber={1}
        renderProgress={{}}
        batchState={null}
        busyAction={null}
        externalBusyEngines={[
          {
            engineId: "npu-box",
            engineName: "Tiiny NPU",
            activeRender: {
              job_id: "cast_123",
              project_slug: "noir-hero-test",
              page_number: 1,
              slot_id: "s1",
              panel_id: "cast_jessica_rabbit",
              model: "qwen",
              started_at: 1000,
              elapsed_sec: 65,
              kind: "cast_sheet",
              profile_id: "jessica_rabbit",
              profile_name: "Jessica Rabbit",
            },
          },
        ]}
        failedBatch={null}
        onRetryFailed={() => {}}
        onDismissFailed={() => {}}
      />
    );
    expect(castSheetBannerHtml).toContain(
      "Tiiny NPU busy: noir-hero-test · Cast Sheet (Jessica Rabbit) (1:05)"
    );
    expect(castSheetBannerHtml).not.toContain("P1 S1");

    const toolbarHtml = renderToStaticMarkup(
      <CanvasToolbar
        isCover={false}
        busyAction={null}
        missingSlotCount={1}
        pdfPath={null}
        continuityPath={null}
        pdfUrl=""
        continuityUrl=""
        onComposite={() => {}}
        onBlueprintPage={() => {}}
        onRenderPage={() => {}}
        onRenderMissing={() => {}}
        onExportPdf={() => {}}
        onExportContinuity={() => {}}
        onOpenCoverMeta={() => {}}
      />
    );
    expect(toolbarHtml).toContain('data-testid="toolbar-render-missing-btn"');
    expect(toolbarHtml).toContain("Render Missing (1)");

    const topBarHtml = renderToStaticMarkup(
      <TopBar
        project={makeProject()}
        studioView="canvas"
        onChangeView={() => {}}
        dotStatus="online"
        busyEngineCount={1}
        onOpenProjects={() => {}}
        onOpenEngines={() => {}}
      />
    );
    expect(topBarHtml).toContain('data-testid="engines-busy-badge"');
    expect(topBarHtml).toContain("Busy");
  });

  it("renders openai_image adapter metadata in EnginesDrawer", () => {
    const base = makeEngines()[0];
    const cloudEngine: EngineEntry = {
      ...base,
      id: "cloud-image",
      name: "Cloud Image Worker",
      role: "image",
      adapter: "openai_image",
      endpoint: "https://api.example.com/v1",
      default_model: "flux-kontext-pro",
      last_probe: {
        ...base.last_probe,
        engine_id: "cloud-image",
        adapter: "openai_image",
        url: "https://api.example.com/v1",
        protocol: "https",
        active_model: "flux-kontext-pro",
        models: ["flux-kontext-pro"],
      },
    };
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[...makeEngines(), cloudEngine]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(html).toContain("cloud-image · openai_image (image)");
    expect(html).toContain("https://api.example.com/v1");
    expect(html).toContain("Cloud Image Worker");

    const wedgedEngine: EngineEntry = {
      ...base,
      last_probe: {
        ...base.last_probe,
        status: "wedged",
        wedged: true,
        error: "Engine stalled",
      },
    };
    const wedgedHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[wedgedEngine]}
        onProbeEngine={async () => {}}
        onResetWedged={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(wedgedHtml).toContain('data-testid="reset-wedged-dt-workstation"');
    expect(wedgedHtml).toContain("Clear Wedged &amp; Probe");
  });

  it("renders runpod_serverless engine metadata and resolves RunPod defaults cleanly", () => {
    const base = makeEngines()[0];
    const runpodEngine: EngineEntry = {
      ...base,
      id: "runpod-serverless",
      name: "RunPod Serverless",
      role: "image",
      adapter: "runpod_serverless",
      endpoint: "https://api.runpod.ai/v2",
      api_key_env: "RUNPOD_API_KEY",
      default_model: "qwen-image-t2i",
      last_probe: {
        ...base.last_probe,
        engine_id: "runpod-serverless",
        adapter: "runpod_serverless",
        url: "https://api.runpod.ai/v2",
        protocol: "http",
        active_model: "qwen-image-t2i",
        models: ["qwen-image-t2i", "qwen-image-edit"],
      },
    };
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[runpodEngine]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(html).toContain("runpod-serverless · runpod_serverless (image)");
    expect(html).toContain("https://api.runpod.ai/v2");
    expect(html).toContain("RunPod Serverless");

    const prefilled = resolveAdapterSelectionDefaults("runpod_serverless", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(prefilled).toEqual({
      role: "image",
      endpoint: "https://api.runpod.ai/v2",
      apiKeyEnv: "RUNPOD_API_KEY",
      defaultModel: "qwen-image-t2i",
    });

    const cleared = resolveAdapterSelectionDefaults("draw_things_grpc", prefilled);
    expect(cleared).toEqual({
      role: "image",
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });

    const guardedRunpod: EngineEntry = {
      ...runpodEngine,
      guard_policy: {
        headroom_url: null,
        min_free_gb: 0,
        safety_margin_gb: 0,
        require_ac: false,
        require_lid_open: false,
        reject_large_llm_gb: 4.0,
        require_human_approval: true,
        max_lease_minutes: 240,
      },
      last_probe: {
        ...runpodEngine.last_probe,
        status: "approval_needed",
      },
      approval: {
        approved: false,
        scope: "none",
        panel_id: null,
        job_id: null,
        expires_at: null,
        granted_at: null,
        granted_by: null,
        revoked_at: null,
        revoked_reason: "",
        seconds_remaining: null,
        cancelled_streams: null,
      },
    };
    const guardedHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[guardedRunpod]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(guardedHtml).toContain("Cloud Spend Lease ($0 Idle)");
    expect(guardedHtml).toContain("Panel 30m");
    expect(guardedHtml).toContain("Batch 240m");
    expect(guardedHtml).toContain("Window 60m");
    expect(guardedHtml).toContain("Revoke");
  });

  it("defaults EnginesDrawer Catalog to Recommended (hiding legacy v1) and filters by style & compatible LoRAs", () => {
    const engines = makeEngines();
    const recCkpt: EngineModelEntry = {
      file: "flux_1_kontext_dev_q8p.ckpt",
      name: "FLUX.1 Kontext [dev]",
      family: "kontext",
      version: "flux1",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: false,
      loaded: false,
      source: "catalog",
      ram_gb: 20,
      tier: "recommended",
      supports_reference: true,
      style_tags: ["cast_adherence", "photoreal", "cyberpunk"],
      recommended_for: "Cyberpunk / photoreal + reference editing",
    };
    const bwCkpt: EngineModelEntry = {
      file: "wai_shuffle_noob_f16.ckpt",
      name: "WAI-SHUFFLE-NOOB",
      family: "sdxl",
      version: "sdxl_base_v0.9",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: false,
      loaded: false,
      source: "catalog",
      ram_gb: 8,
      tier: "recommended",
      supports_reference: false,
      style_tags: ["anime", "bw_manga"],
      recommended_for: "High-precision anime & B&W manga linework",
    };
    const legacyCkpt: EngineModelEntry = {
      file: "redshift_v1.ckpt",
      name: "3D Model (Redshift v1)",
      family: "other",
      version: "v1",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: false,
      loaded: false,
      source: "catalog",
      tier: "legacy",
      style_tags: ["graphic_novel"],
      recommended_for: "Legacy SD 1.5 / 2.x model",
    };
    const qwenLora: EngineModelEntry = {
      file: "qwen_edit_2509_anything2real_lora_f16.ckpt",
      name: "Qwen Edit 2509 Anything2Real",
      family: "qwen",
      version: "qwen_image",
      asset_kind: "lora",
      media_type: "image",
      installed: false,
      loaded: false,
      source: "catalog",
      tier: "recommended",
      compatible_with_installed: true,
    };
    const v1Lora: EngineModelEntry = {
      file: "adams_artwork_v1_lora_f16.ckpt",
      name: "Adam's Artwork Style v.1",
      family: "other",
      version: "v1",
      asset_kind: "lora",
      media_type: "image",
      installed: false,
      loaded: false,
      source: "catalog",
      tier: "legacy",
      compatible_with_installed: false,
    };

    const modelsResp: EngineModelsResponse = {
      ok: true,
      engine_id: "dt-workstation",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      active_model: "nova_anime_xl_f16.ckpt",
      default_model: "nova_anime_xl_f16.ckpt",
      node_agent_configured: false,
      installed_count: 0,
      catalog_count: 3,
      lora_installed_count: 0,
      lora_catalog_count: 2,
      support_count: 0,
      catalog_source: "remote",
      active_downloads: [],
      models: [recCkpt, bwCkpt, legacyCkpt],
      loras: [qwenLora, v1Lora],
    };

    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={engines}
        defaultExpandedModelsId="dt-workstation"
        defaultModelTab="catalog"
        initialModelsByEngine={{ "dt-workstation": modelsResp }}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );

    expect(html).toContain('data-testid="catalog-style-recommended-dt-workstation"');
    expect(html).toContain('data-testid="catalog-style-bw_manga-dt-workstation"');
    expect(html).toContain('data-testid="catalog-style-photoreal-dt-workstation"');
    expect(html).toContain("FLUX.1 Kontext [dev]");
    expect(html).toContain("Ref-Capable");
    expect(html).toContain("Recommended");
    expect(html).not.toContain("3D Model (Redshift v1)");

    // Filter behavior: B&W Manga, Cast Sheets, All Modern (legacy off/on), search override, compatible LoRAs
    expect(
      filterEngineModelPool([recCkpt, bwCkpt, legacyCkpt], {
        isDrawThings: true,
        modelTab: "catalog",
        catalogKind: "models",
        catalogStyleFilter: "bw_manga",
        showLegacyCatalog: false,
        compatibleLorasOnly: true,
        query: "",
        allCheckpoints: [recCkpt, bwCkpt, legacyCkpt],
        allLoras: [qwenLora, v1Lora],
      }).map((m) => m.file)
    ).toEqual(["wai_shuffle_noob_f16.ckpt"]);

    expect(
      filterEngineModelPool([recCkpt, bwCkpt, legacyCkpt], {
        isDrawThings: true,
        modelTab: "catalog",
        catalogKind: "models",
        catalogStyleFilter: "cast_adherence",
        showLegacyCatalog: false,
        compatibleLorasOnly: true,
        query: "",
        allCheckpoints: [recCkpt, bwCkpt, legacyCkpt],
        allLoras: [qwenLora, v1Lora],
      }).map((m) => m.file)
    ).toEqual(["flux_1_kontext_dev_q8p.ckpt"]);

    expect(
      filterEngineModelPool([recCkpt, bwCkpt, legacyCkpt], {
        isDrawThings: true,
        modelTab: "catalog",
        catalogKind: "models",
        catalogStyleFilter: "all",
        showLegacyCatalog: false,
        compatibleLorasOnly: true,
        query: "redshift",
        allCheckpoints: [recCkpt, bwCkpt, legacyCkpt],
        allLoras: [qwenLora, v1Lora],
      }).map((m) => m.file)
    ).toEqual(["redshift_v1.ckpt"]);

    expect(
      filterEngineModelPool([qwenLora, v1Lora], {
        isDrawThings: true,
        modelTab: "catalog",
        catalogKind: "loras",
        catalogStyleFilter: "recommended",
        showLegacyCatalog: false,
        compatibleLorasOnly: true,
        query: "",
        allCheckpoints: [recCkpt, bwCkpt, legacyCkpt],
        allLoras: [qwenLora, v1Lora],
      }).map((m) => m.file)
    ).toEqual(["qwen_edit_2509_anything2real_lora_f16.ckpt"]);
  });

  it("supports comfyui, openrouter, and kokoro_tts adapter selection defaults & cleanup", () => {
    const base = makeEngines()[0];
    const comfyEngine: EngineEntry = {
      ...base,
      id: "comfy-local",
      name: "ComfyUI Local",
      role: "image",
      adapter: "comfyui",
      endpoint: "http://127.0.0.1:8188",
      default_model: "illustrious_xl_v1.safetensors",
      last_probe: {
        ...base.last_probe,
        engine_id: "comfy-local",
        adapter: "comfyui",
        url: "http://127.0.0.1:8188",
        protocol: "http",
        active_model: "illustrious_xl_v1.safetensors",
        models: ["illustrious_xl_v1.safetensors"],
      },
    };
    const openRouterEngine: EngineEntry = {
      ...base,
      id: "openrouter-cloud",
      name: "OpenRouter Cloud",
      role: "writer",
      adapter: "openrouter",
      endpoint: "https://openrouter.ai/api/v1",
      api_key_env: "OPENROUTER_API_KEY",
      default_model: "qwen/qwen-2.5-vl-72b-instruct",
      last_probe: {
        ...base.last_probe,
        engine_id: "openrouter-cloud",
        adapter: "openrouter",
        url: "https://openrouter.ai/api/v1",
        protocol: "https",
        active_model: "qwen/qwen-2.5-vl-72b-instruct",
        models: ["qwen/qwen-2.5-vl-72b-instruct"],
      },
    };
    const kokoroEngine: EngineEntry = {
      ...base,
      id: "kokoro-local",
      name: "Kokoro-82M TTS",
      role: "tts",
      adapter: "kokoro_tts",
      endpoint: "local://kokoro-82m",
      default_model: "kokoro-82m",
      last_probe: {
        ...base.last_probe,
        engine_id: "kokoro-local",
        adapter: "kokoro_tts",
        url: "local://kokoro-82m",
        protocol: "local",
        active_model: "kokoro-82m",
        models: ["kokoro-82m"],
      },
    };

    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[comfyEngine, openRouterEngine, kokoroEngine]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(html).toContain("comfy-local · comfyui (image)");
    expect(html).toContain("openrouter-cloud · openrouter (writer)");
    expect(html).toContain("kokoro-local · kokoro_tts (tts)");

    const openrouterDefaults = resolveAdapterSelectionDefaults("openrouter", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(openrouterDefaults).toEqual({
      role: "writer",
      endpoint: "https://openrouter.ai/api/v1",
      apiKeyEnv: "OPENROUTER_API_KEY",
      defaultModel: "",
    });

    const switchedToKokoro = resolveAdapterSelectionDefaults("kokoro_tts", openrouterDefaults);
    expect(switchedToKokoro).toEqual({
      role: "tts",
      endpoint: "local://kokoro-82m",
      apiKeyEnv: "",
      defaultModel: "kokoro-82m",
    });

    const switchedToComfy = resolveAdapterSelectionDefaults("comfyui", switchedToKokoro);
    expect(switchedToComfy).toEqual({
      role: "image",
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });

    const runpodDefaults = resolveAdapterSelectionDefaults("runpod_serverless", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(resolveAdapterSelectionDefaults("comfyui", runpodDefaults)).toEqual({
      role: "image",
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });

    const customPreserved = resolveAdapterSelectionDefaults("openrouter", {
      endpoint: "http://127.0.0.1:8188",
      apiKeyEnv: "CUSTOM_KEY",
      defaultModel: "custom-model",
    });
    expect(customPreserved).toEqual({
      role: "writer",
      endpoint: "http://127.0.0.1:8188",
      apiKeyEnv: "CUSTOM_KEY",
      defaultModel: "custom-model",
    });

    // pickDefaultImageEngineId includes comfyui while preserving draw_things_grpc priority
    expect(pickDefaultImageEngineId([comfyEngine])).toBe("comfy-local");
    expect(pickDefaultImageEngineId([comfyEngine, base])).toBe("dt-workstation");
  });

  it("sorts filterImageCheckpoints by recommendation_score descending and renders registry capability badges", () => {
    const engines = makeEngines();
    const zCkpt: EngineModelEntry = {
      file: "z_image_turbo.safetensors",
      name: "Z-Image Turbo",
      family: "z_image",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: true,
      loaded: false,
      source: "installed",
      min_vram_gb: 6,
      max_refs: 0,
      lora_format: "z_image",
      recommended_genres: { environment: 94, sci_fi: 88 },
      recommendation_score: 72.5,
    };
    const illuCkpt: EngineModelEntry = {
      file: "illustrious_xl_v1.safetensors",
      name: "Illustrious XL",
      family: "illustrious",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: true,
      loaded: false,
      source: "installed",
      min_vram_gb: 8,
      max_refs: 2,
      lora_format: "pony_sdxl",
      recommended_genres: { manga_bw: 96, shonen_action: 95 },
      recommendation_score: 93.2,
    };
    const fluxCkpt: EngineModelEntry = {
      file: "flux_2_dev.safetensors",
      name: "FLUX.2 Dev",
      family: "flux_2",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: true,
      loaded: false,
      source: "installed",
      min_vram_gb: 18,
      max_refs: 4,
      lora_format: "flux",
      recommended_genres: ["photoreal", "cyberpunk_hyperreal"],
      recommendation_score: 85.0,
      vram_fit: "exceeds",
    };
    const audioEntry: EngineModelEntry = {
      file: "kokoro-82m",
      name: "Kokoro 82M",
      family: "tts",
      asset_kind: "checkpoint",
      media_type: "audio",
      installed: true,
      loaded: true,
      source: "installed",
    };

    // With recommendation_score present, descending score order applies (not alphabetical!)
    expect(
      filterImageCheckpoints([zCkpt, fluxCkpt, illuCkpt, audioEntry]).map((m) => m.file)
    ).toEqual([
      "illustrious_xl_v1.safetensors",
      "flux_2_dev.safetensors",
      "z_image_turbo.safetensors",
    ]);

    // Without recommendation_score, CharacterDesignSheet stays first and non-alphabetical order is preserved
    const unscoredZ: EngineModelEntry = { ...zCkpt, recommendation_score: undefined };
    const unscoredA: EngineModelEntry = { ...fluxCkpt, recommendation_score: undefined };
    const unscoredCs: EngineModelEntry = {
      file: "CharacterDesignSheet.ckpt",
      name: "CharacterDesignSheet",
      family: "z_image",
      asset_kind: "checkpoint",
      media_type: "image",
      installed: true,
      loaded: false,
      source: "installed",
    };
    expect(
      filterImageCheckpoints([unscoredZ, unscoredA, unscoredCs]).map((m) => m.file)
    ).toEqual([
      "CharacterDesignSheet.ckpt",
      "z_image_turbo.safetensors",
      "flux_2_dev.safetensors",
    ]);

    const modelsResp: EngineModelsResponse = {
      ok: true,
      engine_id: "dt-workstation",
      adapter: "draw_things_grpc",
      status: "online",
      online: true,
      active_model: null,
      default_model: null,
      node_agent_configured: false,
      installed_count: 3,
      catalog_count: 0,
      active_downloads: [],
      models: [illuCkpt, fluxCkpt, zCkpt],
    };
    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={engines}
        defaultExpandedModelsId="dt-workstation"
        defaultModelTab="installed"
        initialModelsByEngine={{ "dt-workstation": modelsResp }}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(html).toContain("8GB VRAM");
    expect(html).toContain("18GB VRAM");
    expect(html).toContain("2 refs");
    expect(html).toContain("4 refs");
    expect(html).toContain("LoRA: pony_sdxl");
    expect(html).toContain("LoRA: flux");
    expect(html).toContain("manga_bw");
    expect(html).toContain("photoreal");
  });

  it("supports fal_ai, gemini_image, and openai_image multi-ref badges, key readiness, lease auto-config, and defaults", () => {
    const base = makeEngines()[0];
    const falEngine: EngineEntry = {
      ...base,
      id: "fal-cloud",
      name: "fal.ai Cloud",
      role: "image",
      adapter: "fal_ai",
      endpoint: "https://queue.fal.run",
      secret_env: "FAL_KEY",
      secret_configured: true,
      api_key_env: "FAL_KEY",
      default_model: "fal-ai/flux-pro/kontext",
      max_refs: 4,
      requires_human_approval: true,
      guard_policy: {
        headroom_url: null,
        min_free_gb: 0,
        safety_margin_gb: 0,
        require_ac: false,
        require_lid_open: false,
        reject_large_llm_gb: 4.0,
        require_human_approval: true,
        max_lease_minutes: 240,
      },
      last_probe: {
        ...base.last_probe,
        engine_id: "fal-cloud",
        adapter: "fal_ai",
        status: "approval_needed",
        online: true,
        url: "https://queue.fal.run",
        protocol: "https",
        active_model: "fal-ai/flux-pro/kontext",
        models: ["fal-ai/flux-pro/kontext", "fal-ai/flux-2-pro"],
        secret_env: "FAL_KEY",
        secret_configured: true,
      },
      approval: null,
    };

    const geminiEngine: EngineEntry = {
      ...base,
      id: "gemini-cloud",
      name: "Google Gemini Image",
      role: "image",
      adapter: "gemini_image",
      endpoint: "https://generativelanguage.googleapis.com/v1beta",
      secret_env: "GEMINI_API_KEY",
      secret_configured: false,
      api_key_env: "GEMINI_API_KEY",
      default_model: "gemini-2.5-flash-image",
      max_refs: 14,
      requires_human_approval: true,
      last_probe: {
        ...base.last_probe,
        engine_id: "gemini-cloud",
        adapter: "gemini_image",
        status: "offline",
        online: false,
        url: "https://generativelanguage.googleapis.com/v1beta",
        protocol: "https",
        active_model: "gemini-2.5-flash-image",
        models: [],
        shared_secret_missing: true,
        secret_env: "GEMINI_API_KEY",
        secret_configured: false,
        error: "Missing GEMINI_API_KEY",
      },
      approval: null,
    };

    const gptImageEngine: EngineEntry = {
      ...base,
      id: "openai-cloud",
      name: "OpenAI GPT Image",
      role: "image",
      adapter: "openai_image",
      endpoint: "https://api.openai.com/v1",
      secret_env: "OPENAI_API_KEY",
      secret_configured: true,
      api_key_env: "OPENAI_API_KEY",
      default_model: "gpt-image-1",
      max_refs: 16,
      requires_human_approval: true,
      last_probe: {
        ...base.last_probe,
        engine_id: "openai-cloud",
        adapter: "openai_image",
        status: "online",
        online: true,
        url: "https://api.openai.com/v1",
        protocol: "https",
        active_model: "gpt-image-1",
        models: ["gpt-image-1", "gpt-image-1.5"],
        secret_env: "OPENAI_API_KEY",
        secret_configured: true,
      },
      approval: null,
    };

    const html = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[falEngine, geminiEngine, gptImageEngine]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );

    expect(html).toContain("Cloud Multi-Ref (0 GB local VRAM)");
    expect(html).toContain("Up to 4 refs");
    expect(html).toContain("Up to 14 refs");
    expect(html).toContain("Up to 16 refs");
    expect(html).toContain("FAL_KEY configured");
    expect(html).toContain("Missing GEMINI_API_KEY");
    expect(html).toContain("OPENAI_API_KEY configured");
    expect(html).toContain("Cloud Spend Lease ($0 Idle)");
    expect(html).toContain('data-testid="cloud-multiref-badges-fal-cloud"');
    expect(html).toContain('data-testid="cloud-multiref-badges-gemini-cloud"');
    expect(html).toContain('data-testid="cloud-multiref-badges-openai-cloud"');

    // Missing FAL_KEY / OPENAI_API_KEY states
    const missingFalHtml = renderToStaticMarkup(
      <EnginesDrawer
        open={true}
        onClose={() => {}}
        engines={[
          {
            ...falEngine,
            secret_configured: false,
            last_probe: {
              ...falEngine.last_probe,
              secret_configured: false,
              shared_secret_missing: true,
            },
          },
        ]}
        onProbeEngine={async () => {}}
        onToggleEnabled={async () => {}}
        onDeleteEngine={async () => {}}
        onCreateEngine={async () => {}}
        onApproveEngine={async () => {}}
        onRevokeApproval={async () => {}}
      />
    );
    expect(missingFalHtml).toContain("Missing FAL_KEY");

    // Adapter defaults prefill & switch-away clearing for fal_ai, gemini_image, openai_image
    const falDefaults = resolveAdapterSelectionDefaults("fal_ai", {
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });
    expect(falDefaults).toEqual({
      role: "image",
      endpoint: "https://queue.fal.run",
      apiKeyEnv: "FAL_KEY",
      defaultModel: "fal-ai/flux-pro/kontext",
    });

    const geminiDefaults = resolveAdapterSelectionDefaults("gemini_image", falDefaults);
    expect(geminiDefaults).toEqual({
      role: "image",
      endpoint: "https://generativelanguage.googleapis.com/v1beta",
      apiKeyEnv: "GEMINI_API_KEY",
      defaultModel: "gemini-2.5-flash-image",
    });

    const openaiDefaults = resolveAdapterSelectionDefaults("openai_image", geminiDefaults);
    expect(openaiDefaults).toEqual({
      role: "image",
      endpoint: "https://api.openai.com/v1",
      apiKeyEnv: "OPENAI_API_KEY",
      defaultModel: "gpt-image-1",
    });

    expect(resolveAdapterSelectionDefaults("draw_things_grpc", openaiDefaults)).toEqual({
      role: "image",
      endpoint: "",
      apiKeyEnv: "",
      defaultModel: "",
    });

    // Custom values preserved when switching
    expect(
      resolveAdapterSelectionDefaults("gemini_image", {
        endpoint: "https://custom-proxy.invalid/v1",
        apiKeyEnv: "CUSTOM_GEMINI_ENV",
        defaultModel: "gemini-3-pro-image-preview",
      })
    ).toEqual({
      role: "image",
      endpoint: "https://custom-proxy.invalid/v1",
      apiKeyEnv: "CUSTOM_GEMINI_ENV",
      defaultModel: "gemini-3-pro-image-preview",
    });

    // Cloud Spend Lease auto-config defaults for cloud multi-ref adapters
    for (const cloudAdapter of ["fal_ai", "gemini_image", "openai_image", "runpod_serverless"] as const) {
      expect(resolveAdapterGuardDefaults(cloudAdapter)).toEqual({
        showGuard: true,
        requireApproval: true,
        requireAc: false,
        requireLidOpen: false,
        minFreeGb: 0,
        safetyMarginGb: 0,
        maxLeaseMinutes: 240,
      });
    }

    // pickDefaultImageEngineId recognizes fal_ai and gemini_image
    expect(pickDefaultImageEngineId([falEngine])).toBe("fal-cloud");
    expect(pickDefaultImageEngineId([geminiEngine])).toBe("gemini-cloud");
    expect(pickDefaultImageEngineId([falEngine, base])).toBe("dt-workstation");

    // Cloud multi-ref model classification (never filtered out as text LLMs)
    expect(isImageModelId("fal-ai/flux-pro/kontext")).toBe(true);
    expect(isImageModelId("fal-ai/flux-2-pro")).toBe(true);
    expect(isImageModelId("gemini-2.5-flash-image")).toBe(true);
    expect(isImageModelId("gemini-3-pro-image-preview")).toBe(true);
    expect(isImageModelId("nano-banana-pro")).toBe(true);
    expect(isImageModelId("gpt-image-1")).toBe(true);
    expect(isImageModelId("gpt-image-1.5")).toBe(true);
    expect(isImageModelId("gemini-2.5-pro")).toBe(false);

    expect(isNonImageModelName("fal-ai/flux-pro/kontext")).toBe(false);
    expect(isNonImageModelName("fal-ai/flux-2-pro")).toBe(false);
    expect(isNonImageModelName("gemini-2.5-flash-image")).toBe(false);
    expect(isNonImageModelName("nano-banana")).toBe(false);
    expect(isNonImageModelName("gpt-image-1")).toBe(false);
    expect(isNonImageModelName("qwen/qwen3-32b")).toBe(true);

    expect(inferModelFamilyHint("fal-ai/flux-2-pro")).toBe("flux");
    expect(inferModelFamilyHint("fal-ai/ideogram/v3")).toBe("cloud_multiref");
    expect(inferModelFamilyHint("gemini-2.5-flash-image")).toBe("cloud_multiref");
    expect(inferModelFamilyHint("nano-banana-pro")).toBe("cloud_multiref");
    expect(inferModelFamilyHint("gpt-image-1")).toBe("cloud_multiref");

    const cloudModels: EngineModelEntry[] = [
      {
        file: "fal-ai/flux-2-pro",
        name: "FLUX.2 Pro (fal.ai)",
        family: "cloud_multiref",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: false,
        source: "catalog",
        min_vram_gb: 0,
        max_refs: 10,
      },
      {
        file: "gemini-2.5-flash-image",
        name: "Gemini 2.5 Flash Image",
        family: "cloud_multiref",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: true,
        source: "catalog",
        min_vram_gb: 0,
        max_refs: 14,
      },
      {
        file: "nano-banana-pro",
        name: "Nano Banana Pro",
        family: "cloud_multiref",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: false,
        source: "catalog",
        min_vram_gb: 0,
        max_refs: 14,
      },
      {
        file: "gpt-image-1",
        name: "GPT Image 1",
        family: "cloud_multiref",
        asset_kind: "checkpoint",
        media_type: "image",
        installed: true,
        loaded: false,
        source: "catalog",
        min_vram_gb: 0,
        max_refs: 16,
      },
      {
        file: "llama-3.3-70b-instruct",
        name: "Llama 3.3 70B",
        family: "llm",
        asset_kind: "checkpoint",
        media_type: "text",
        installed: true,
        loaded: false,
        source: "installed",
      },
    ];
    expect(filterImageCheckpoints(cloudModels).map((m) => m.file)).toEqual([
      "fal-ai/flux-2-pro",
      "gemini-2.5-flash-image",
      "nano-banana-pro",
      "gpt-image-1",
    ]);
  });
});

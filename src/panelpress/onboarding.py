"""Hardware Onboarding Wizard probing, profile synthesis, and idempotent engine configuration."""

from __future__ import annotations

import os
import platform
import socket
import urllib.request
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from panelpress.adapters.kokoro_tts import (
    KOKORO_DEFAULT_MODEL,
    KOKORO_LOCAL_ENDPOINT,
)
from panelpress.adapters.kokoro_tts import (
    is_local_runtime_available as is_kokoro_local_available,
)
from panelpress.adapters.mlx_local import (
    MLX_DEFAULT_VLM_MODEL,
    MLX_LOCAL_ENDPOINT,
    is_apple_silicon,
    is_mlx_lm_available,
    is_mlx_vlm_available,
)
from panelpress.adapters.qwen3_tts import (
    QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
    QWEN3_TTS_LOCAL_ENDPOINT,
    is_qwen3_local_runtime_available,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.compositor.koma import render_koma_page
from panelpress.config import ConfigManager, slugify_engine_id
from panelpress.models import (
    AdapterType,
    Balloon,
    Caption,
    CastMember,
    CoverMeta,
    EngineConfig,
    EngineRole,
    GuardPolicy,
    PagePatchRequest,
    ProjectState,
    RenderRequest,
    SfxItem,
)
from panelpress.page_critic import audit_composited_page
from panelpress.project_store import ProjectNotFoundError, ProjectStore, validate_slug

OnboardingProfileId = Literal["mac_silicon", "pc_gpu_comfyui", "cloud_byo_key"]

_CLOUD_LEASE_ADAPTERS: frozenset[str] = frozenset(
    {"fal_ai", "gemini_image", "openai_image", "runpod_serverless"}
)


class OnboardingEngineSpec(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    role: EngineRole
    adapter: AdapterType
    enabled: bool = True
    endpoint: str | None = None
    default_model: str | None = None
    api_key_env: str | None = None
    secret_env: str | None = None
    guard_policy: GuardPolicy | None = None


class OnboardingApplyRequest(BaseModel):
    profile: OnboardingProfileId
    engines: list[OnboardingEngineSpec] = Field(default_factory=list)
    probe_applied: bool = True
    set_project_defaults_slug: str | None = None
    source: str | None = None
    from_tool: bool = False
    human_confirmed: bool = True


def _probe_http_ok(url: str, timeout: float = 0.3) -> bool:
    try:
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 500
    except Exception:
        return False


def _probe_tcp_ok(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:
        return False


def default_cloud_guard_policy() -> GuardPolicy:
    return GuardPolicy(
        require_human_approval=True,
        require_ac=False,
        require_lid_open=False,
        min_free_gb=0.0,
        safety_margin_gb=0.0,
        reject_large_llm_gb=0.0,
        max_lease_minutes=240,
    )


def _detect_env_keys() -> dict[str, dict[str, Any]]:
    gemini_env = (
        "GEMINI_API_KEY"
        if (os.environ.get("GEMINI_API_KEY") or "").strip()
        else ("GOOGLE_API_KEY" if (os.environ.get("GOOGLE_API_KEY") or "").strip() else "GEMINI_API_KEY")
    )
    gemini_set = bool(
        (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("GOOGLE_API_KEY") or "").strip()
    )
    return {
        "fal_ai": {
            "env_var": "FAL_KEY",
            "configured": bool((os.environ.get("FAL_KEY") or "").strip()),
        },
        "gemini_image": {
            "env_var": gemini_env,
            "configured": gemini_set,
        },
        "openai_image": {
            "env_var": "OPENAI_API_KEY",
            "configured": bool((os.environ.get("OPENAI_API_KEY") or "").strip()),
        },
        "openrouter": {
            "env_var": "OPENROUTER_API_KEY",
            "configured": bool((os.environ.get("OPENROUTER_API_KEY") or "").strip()),
        },
        "runpod_serverless": {
            "env_var": "RUNPOD_API_KEY",
            "configured": bool((os.environ.get("RUNPOD_API_KEY") or "").strip()),
        },
    }


def probe_onboarding_environment(
    config_manager: ConfigManager,
    *,
    http_probe: Callable[[str], bool] | None = None,
    tcp_probe: Callable[[str, int], bool] | None = None,
    apple_silicon_override: bool | None = None,
) -> dict[str, Any]:
    """Probe local loopback services & BYO-Cloud env vars without leaking secret values."""
    check_http = http_probe or _probe_http_ok
    check_tcp = tcp_probe or _probe_tcp_ok
    apple = is_apple_silicon() if apple_silicon_override is None else bool(apple_silicon_override)

    cfg = config_manager.load()
    existing_ids = [e.id for e in cfg.engines]
    has_non_blueprint_engine = any(
        e.enabled and e.adapter != "blueprint" for e in cfg.engines
    )

    comfy_online = bool(check_http("http://127.0.0.1:8188/system_stats"))
    dt_online = bool(check_tcp("127.0.0.1", 7859))
    lmstudio_online = bool(check_http("http://127.0.0.1:1234/v1/models"))
    ollama_online = bool(check_http("http://127.0.0.1:11434/api/tags"))
    mlx_http_online = bool(check_http("http://127.0.0.1:8080/v1/models"))
    mlx_py_ready = bool(apple and (is_mlx_lm_available() or is_mlx_vlm_available()))
    kokoro_http_online = bool(check_http("http://127.0.0.1:8880/v1/models"))
    kokoro_py_ready = bool(is_kokoro_local_available())
    qwen3_http_online = bool(check_http("http://127.0.0.1:8881/health"))
    qwen3_py_ready = bool(is_qwen3_local_runtime_available())

    detected_services: dict[str, dict[str, Any]] = {
        "comfyui": {
            "label": "ComfyUI",
            "adapter": "comfyui",
            "role": "image",
            "endpoint": "http://127.0.0.1:8188",
            "online": comfy_online,
            "detail": "Detected on 127.0.0.1:8188" if comfy_online else "Not detected on 127.0.0.1:8188",
        },
        "draw_things_grpc": {
            "label": "Draw Things gRPC",
            "adapter": "draw_things_grpc",
            "role": "image",
            "endpoint": "127.0.0.1:7859",
            "online": dt_online,
            "detail": (
                "Detected on 127.0.0.1:7859"
                if dt_online
                else "Not detected on 127.0.0.1:7859 — enable Settings → Advanced → API Server → Server Online in Draw Things"
            ),
        },
        "mlx_local": {
            "label": "Apple MLX (mlx_lm / mlx_vlm)",
            "adapter": "mlx_local",
            "role": "writer",
            "endpoint": "http://127.0.0.1:8080" if mlx_http_online else MLX_LOCAL_ENDPOINT,
            "online": mlx_py_ready or mlx_http_online,
            "detail": (
                "Native Apple MLX Python runtime ready"
                if mlx_py_ready
                else (
                    "Detected MLX HTTP server on 127.0.0.1:8080"
                    if mlx_http_online
                    else (
                        "Apple Silicon ready — install with uv sync --extra mac"
                        if apple
                        else "Requires Apple Silicon or MLX HTTP server"
                    )
                )
            ),
        },
        "lm_studio": {
            "label": "LM Studio",
            "adapter": "lm_studio",
            "role": "writer",
            "endpoint": "http://127.0.0.1:1234",
            "online": lmstudio_online,
            "detail": "Detected on 127.0.0.1:1234" if lmstudio_online else "Not detected on 127.0.0.1:1234",
        },
        "ollama": {
            "label": "Ollama",
            "adapter": "ollama",
            "role": "writer",
            "endpoint": "http://127.0.0.1:11434",
            "online": ollama_online,
            "detail": "Detected on 127.0.0.1:11434" if ollama_online else "Not detected on 127.0.0.1:11434",
        },
        "qwen3_tts": {
            "label": "Standalone Qwen3-TTS",
            "adapter": "qwen3_tts",
            "role": "tts",
            "endpoint": "http://127.0.0.1:8881" if qwen3_http_online else QWEN3_TTS_LOCAL_ENDPOINT,
            "online": qwen3_py_ready or qwen3_http_online,
            "detail": (
                "Local Qwen3-TTS VoiceDesign & cloning runtime ready"
                if qwen3_py_ready
                else (
                    "Detected Qwen3-TTS sidecar on 127.0.0.1:8881"
                    if qwen3_http_online
                    else "Optional — pip install qwen-tts or run sidecar"
                )
            ),
        },
        "kokoro_tts": {
            "label": "Kokoro-82M TTS",
            "adapter": "kokoro_tts",
            "role": "tts",
            "endpoint": "http://127.0.0.1:8880" if kokoro_http_online else KOKORO_LOCAL_ENDPOINT,
            "online": kokoro_py_ready or kokoro_http_online,
            "detail": (
                "Local Kokoro-82M runtime ready"
                if kokoro_py_ready
                else (
                    "Detected Kokoro sidecar on 127.0.0.1:8880"
                    if kokoro_http_online
                    else "Optional — install with uv sync --extra tts (or --extra mac)"
                )
            ),
        },
    }

    env_keys = _detect_env_keys()
    any_cloud_image_key = any(
        env_keys[k]["configured"] for k in ("fal_ai", "gemini_image", "openai_image", "runpod_serverless")
    )
    any_local_image = comfy_online or dt_online

    if any_cloud_image_key and not any_local_image:
        recommended: OnboardingProfileId = "cloud_byo_key"
    elif apple:
        recommended = "mac_silicon"
    elif comfy_online or platform.system() in {"Linux", "Windows"}:
        recommended = "pc_gpu_comfyui"
    else:
        recommended = "cloud_byo_key"

    profiles = [
        {
            "id": "mac_silicon",
            "title": "Mac Silicon Studio",
            "subtitle": "Unified-memory Apple Silicon local stack (Draw Things / ComfyUI + Apple MLX + local TTS)",
            "recommended": recommended == "mac_silicon",
            "candidates": [
                {
                    "id": "mac-drawthings",
                    "name": "Mac Draw Things",
                    "role": "image",
                    "adapter": "draw_things_grpc",
                    "endpoint": "127.0.0.1:7859",
                    "default_model": None,
                    "selected_by_default": dt_online or not comfy_online,
                    "detected": dt_online,
                    "requires_approval": False,
                    "setup_hint": "In Draw Things, open Settings → Advanced → API Server and enable Server Online (port 7859).",
                },
                {
                    "id": "mac-comfyui",
                    "name": "Local ComfyUI",
                    "role": "image",
                    "adapter": "comfyui",
                    "endpoint": "http://127.0.0.1:8188",
                    "default_model": None,
                    "selected_by_default": comfy_online,
                    "detected": comfy_online,
                    "requires_approval": False,
                    "setup_hint": "Start ComfyUI locally on http://127.0.0.1:8188.",
                },
                {
                    "id": "mac-mlx",
                    "name": "Apple MLX Brain + VLM",
                    "role": "writer",
                    "adapter": "mlx_local",
                    "endpoint": detected_services["mlx_local"]["endpoint"],
                    "default_model": MLX_DEFAULT_VLM_MODEL,
                    "selected_by_default": mlx_py_ready or mlx_http_online or (not lmstudio_online and not ollama_online),
                    "detected": mlx_py_ready or mlx_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install Apple Silicon extras with uv sync --extra mac (or run an MLX HTTP server on port 8080).",
                },
                {
                    "id": "local-lmstudio",
                    "name": "LM Studio Writer",
                    "role": "writer",
                    "adapter": "lm_studio",
                    "endpoint": "http://127.0.0.1:1234",
                    "default_model": None,
                    "selected_by_default": lmstudio_online,
                    "detected": lmstudio_online,
                    "requires_approval": False,
                    "setup_hint": "In LM Studio, open the Developer tab and start the Local Server on port 1234.",
                },
                {
                    "id": "qwen3-tts-local",
                    "name": "Qwen3-TTS Local (VoiceDesign + Clone)",
                    "role": "tts",
                    "adapter": "qwen3_tts",
                    "endpoint": detected_services["qwen3_tts"]["endpoint"],
                    "default_model": QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
                    "selected_by_default": qwen3_py_ready or qwen3_http_online,
                    "detected": qwen3_py_ready or qwen3_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install qwen-tts / mlx-audio or run a Qwen3-TTS sidecar on port 8881.",
                },
                {
                    "id": "kokoro-local",
                    "name": "Kokoro-82M Local TTS",
                    "role": "tts",
                    "adapter": "kokoro_tts",
                    "endpoint": detected_services["kokoro_tts"]["endpoint"],
                    "default_model": KOKORO_DEFAULT_MODEL,
                    "selected_by_default": kokoro_py_ready or kokoro_http_online or not (qwen3_py_ready or qwen3_http_online),
                    "detected": kokoro_py_ready or kokoro_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install with uv sync --extra tts (or --extra mac) and run via uv run python -m panelpress.",
                },
            ],
        },
        {
            "id": "pc_gpu_comfyui",
            "title": "PC GPU + ComfyUI",
            "subtitle": "NVIDIA / AMD workstation stack (ComfyUI + Ollama / LM Studio + standalone Qwen3-TTS)",
            "recommended": recommended == "pc_gpu_comfyui",
            "candidates": [
                {
                    "id": "local-comfyui",
                    "name": "Local ComfyUI",
                    "role": "image",
                    "adapter": "comfyui",
                    "endpoint": "http://127.0.0.1:8188",
                    "default_model": None,
                    "selected_by_default": True,
                    "detected": comfy_online,
                    "requires_approval": False,
                    "setup_hint": "Start ComfyUI locally on http://127.0.0.1:8188.",
                },
                {
                    "id": "local-ollama",
                    "name": "Local Ollama Writer",
                    "role": "writer",
                    "adapter": "ollama",
                    "endpoint": "http://127.0.0.1:11434",
                    "default_model": "qwen2.5vl:7b",
                    "selected_by_default": ollama_online or not lmstudio_online,
                    "detected": ollama_online,
                    "requires_approval": False,
                    "setup_hint": "Start Ollama locally (ollama serve) on port 11434.",
                },
                {
                    "id": "local-lmstudio",
                    "name": "LM Studio Writer",
                    "role": "writer",
                    "adapter": "lm_studio",
                    "endpoint": "http://127.0.0.1:1234",
                    "default_model": None,
                    "selected_by_default": lmstudio_online,
                    "detected": lmstudio_online,
                    "requires_approval": False,
                    "setup_hint": "In LM Studio, open the Developer tab and start the Local Server on port 1234.",
                },
                {
                    "id": "qwen3-tts-local",
                    "name": "Qwen3-TTS Local (VoiceDesign + Clone)",
                    "role": "tts",
                    "adapter": "qwen3_tts",
                    "endpoint": detected_services["qwen3_tts"]["endpoint"],
                    "default_model": QWEN3_TTS_DEFAULT_VOICEDESIGN_MODEL,
                    "selected_by_default": qwen3_py_ready or qwen3_http_online,
                    "detected": qwen3_py_ready or qwen3_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install qwen-tts or run a Qwen3-TTS sidecar on port 8881.",
                },
                {
                    "id": "kokoro-local",
                    "name": "Kokoro-82M Local TTS",
                    "role": "tts",
                    "adapter": "kokoro_tts",
                    "endpoint": detected_services["kokoro_tts"]["endpoint"],
                    "default_model": KOKORO_DEFAULT_MODEL,
                    "selected_by_default": kokoro_py_ready or kokoro_http_online or not (qwen3_py_ready or qwen3_http_online),
                    "detected": kokoro_py_ready or kokoro_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install with uv sync --extra tts and run via uv run python -m panelpress.",
                },
            ],
        },
        {
            "id": "cloud_byo_key",
            "title": "Cloud BYO-Key (Zero-GPU)",
            "subtitle": "Bring your own API keys (fal.ai / Gemini / OpenAI / RunPod + OpenRouter) with spend-lease protection",
            "recommended": recommended == "cloud_byo_key",
            "candidates": [
                {
                    "id": "fal-cloud",
                    "name": "fal.ai Queue (FLUX Multi-Ref)",
                    "role": "image",
                    "adapter": "fal_ai",
                    "endpoint": "https://queue.fal.run",
                    "default_model": "fal-ai/flux-pro/kontext",
                    "api_key_env": "FAL_KEY",
                    "selected_by_default": env_keys["fal_ai"]["configured"] or not any_cloud_image_key,
                    "detected": env_keys["fal_ai"]["configured"],
                    "requires_approval": True,
                    "setup_hint": "Export FAL_KEY in your environment before starting PanelPress (never saved to disk).",
                },
                {
                    "id": "gemini-cloud",
                    "name": "Google Gemini Image (14-Ref)",
                    "role": "image",
                    "adapter": "gemini_image",
                    "endpoint": "https://generativelanguage.googleapis.com/v1beta",
                    "default_model": "gemini-2.5-flash-image",
                    "api_key_env": env_keys["gemini_image"]["env_var"],
                    "selected_by_default": env_keys["gemini_image"]["configured"],
                    "detected": env_keys["gemini_image"]["configured"],
                    "requires_approval": True,
                    "setup_hint": f"Export {env_keys['gemini_image']['env_var']} in your environment before starting PanelPress (never saved to disk).",
                },
                {
                    "id": "openai-cloud",
                    "name": "OpenAI GPT Image (16-Ref)",
                    "role": "image",
                    "adapter": "openai_image",
                    "endpoint": "https://api.openai.com/v1",
                    "default_model": "gpt-image-1",
                    "api_key_env": "OPENAI_API_KEY",
                    "selected_by_default": env_keys["openai_image"]["configured"],
                    "detected": env_keys["openai_image"]["configured"],
                    "requires_approval": True,
                    "setup_hint": "Export OPENAI_API_KEY in your environment before starting PanelPress (never saved to disk).",
                },
                {
                    "id": "runpod-cloud",
                    "name": "RunPod Serverless (Pay-per-Image, $0 Idle)",
                    "role": "image",
                    "adapter": "runpod_serverless",
                    "endpoint": "https://api.runpod.ai/v2",
                    "default_model": "qwen-image-t2i",
                    "api_key_env": "RUNPOD_API_KEY",
                    "selected_by_default": env_keys["runpod_serverless"]["configured"],
                    "detected": env_keys["runpod_serverless"]["configured"],
                    "requires_approval": True,
                    "setup_hint": "Export RUNPOD_API_KEY in your environment before starting PanelPress (never saved to disk).",
                },
                {
                    "id": "openrouter-cloud",
                    "name": "OpenRouter Brain + VLM",
                    "role": "writer",
                    "adapter": "openrouter",
                    "endpoint": "https://openrouter.ai/api/v1",
                    "default_model": "google/gemini-2.5-flash",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "selected_by_default": True,
                    "detected": env_keys["openrouter"]["configured"],
                    "requires_approval": False,
                    "setup_hint": "Export OPENROUTER_API_KEY in your environment before starting PanelPress (never saved to disk).",
                },
                {
                    "id": "kokoro-local",
                    "name": "Kokoro-82M Local TTS",
                    "role": "tts",
                    "adapter": "kokoro_tts",
                    "endpoint": detected_services["kokoro_tts"]["endpoint"],
                    "default_model": KOKORO_DEFAULT_MODEL,
                    "selected_by_default": kokoro_py_ready or kokoro_http_online,
                    "detected": kokoro_py_ready or kokoro_http_online,
                    "requires_approval": False,
                    "setup_hint": "Install with uv sync --extra tts (or --extra mac) and run via uv run python -m panelpress.",
                },
            ],
        },
    ]

    return {
        "ok": True,
        "host": {
            "os": platform.system(),
            "arch": platform.machine(),
            "is_apple_silicon": apple,
            "python_version": platform.python_version(),
        },
        "recommended_profile": recommended,
        "needs_onboarding": not has_non_blueprint_engine,
        "existing_engine_ids": existing_ids,
        "detected_services": detected_services,
        "env_keys": env_keys,
        "profiles": profiles,
    }


def apply_onboarding_plan(
    req: OnboardingApplyRequest,
    *,
    config_manager: ConfigManager,
    engine_registry: EngineRegistry,
    project_store: Any | None = None,
) -> dict[str, Any]:
    """Idempotently persist wizard-selected engines with fail-closed cloud spend-lease protection."""
    if not req.engines:
        raise ValueError("Select at least one engine to configure in the onboarding wizard")

    applied_ids: list[str] = []
    first_image_id: str | None = None
    first_writer_id: str | None = None

    for spec in req.engines:
        eid = (spec.id or "").strip() or slugify_engine_id(spec.name)
        guard_policy = spec.guard_policy
        if spec.adapter in _CLOUD_LEASE_ADAPTERS:
            if guard_policy is None:
                guard_policy = default_cloud_guard_policy()
            else:
                lease_cap = int(guard_policy.max_lease_minutes or 240)
                guard_policy = guard_policy.model_copy(
                    update={
                        "require_human_approval": True,
                        "max_lease_minutes": max(1, min(lease_cap, 240)),
                    }
                )

        eng = EngineConfig(
            id=eid,
            name=spec.name.strip(),
            role=spec.role,
            adapter=spec.adapter,
            enabled=bool(spec.enabled),
            endpoint=(spec.endpoint.strip() if spec.endpoint else None),
            default_model=(spec.default_model.strip() if spec.default_model else None),
            api_key_env=(spec.api_key_env.strip() if spec.api_key_env else None),
            secret_env=(spec.secret_env.strip() if spec.secret_env else None),
            guard_policy=guard_policy,
        )
        config_manager.upsert_engine(eng)
        applied_ids.append(eng.id)
        if eng.enabled:
            if eng.role in {"image", "both"} and first_image_id is None and eng.adapter != "blueprint":
                first_image_id = eng.id
            if eng.role in {"writer", "both"} and first_writer_id is None:
                first_writer_id = eng.id

    cfg = config_manager.load()
    probes: dict[str, dict[str, Any]] = {}
    if req.probe_applied:
        for eid in applied_ids:
            eng_obj = next((e for e in cfg.engines if e.id == eid), None)
            if eng_obj is not None:
                pr = engine_registry.probe(eng_obj)
                probes[eid] = pr.model_dump(mode="json")

    project_updated = False
    if req.set_project_defaults_slug and project_store is not None:
        raw_slug = req.set_project_defaults_slug.strip()
        if raw_slug:
            try:
                slug = validate_slug(raw_slug)
                with project_store.get_lock(slug):
                    proj = project_store.get_project(slug)
                    if first_image_id and (not proj.default_image_engine_id or proj.default_image_engine_id == "blueprint-local"):
                        proj.default_image_engine_id = first_image_id
                    if first_writer_id and not proj.default_writer_engine_id:
                        proj.default_writer_engine_id = first_writer_id
                    project_store.save_project(proj)
                    project_updated = True
            except Exception:
                project_updated = False

    return {
        "ok": True,
        "profile": req.profile,
        "applied_engine_ids": applied_ids,
        "probes": probes,
        "project_defaults_updated": project_updated,
        "default_image_engine_id": first_image_id,
        "default_writer_engine_id": first_writer_id,
    }


SAMPLE_PROJECT_SLUG = "neon-circuit-sample"


def create_or_load_sample_project(
    project_store: ProjectStore,
    render_service: Any,
) -> tuple[ProjectState, bool]:
    """
    Create or return a zero-GPU 2-page Blueprint sample issue for instant first-run evaluation.
    Strictly renders with `blueprint-local` and never touches paid or protected engines.
    """
    try:
        return project_store.get_project(SAMPLE_PROJECT_SLUG), False
    except ProjectNotFoundError:
        pass

    project_store.create_project(
        slug=SAMPLE_PROJECT_SLUG,
        title="NEON CIRCUIT (SAMPLE)",
        subtitle="First-Run Interactive Zero-GPU Preview",
        issue_badge="SAMPLE #01",
        synopsis="Zero-GPU Blueprint sample issue ready for Letter Mode, Mask Mode, and Play Comic exploration.",
        autonomy_level=2,
        default_image_engine_id="blueprint-local",
        initial_template="front_cover_hero",
        page_count=2,
        include_covers=False,
        style_preset="cyberpunk_noir",
    )

    with project_store.get_lock(SAMPLE_PROJECT_SLUG):
        working = project_store.get_project(SAMPLE_PROJECT_SLUG)
        working.cast = {
            "nova-lin": CastMember(
                id="nova-lin",
                name="Nova Lin",
                canonical_hair_lock="short jet-black bob haircut with electric cyan underdye",
                palette_locks=["#00CEC9", "#E5484D", "#12141A"],
                default_wardrobe="cropped charcoal bomber jacket over synth-mesh vest",
                voice_description="Sharp, confident cyberpunk courier, brisk cadence.",
            ),
            "marcus-kane": CastMember(
                id="marcus-kane",
                name="Marcus Kane",
                canonical_hair_lock="salt-and-pepper undercut and trimmed beard",
                palette_locks=["#8C93A3", "#E5484D"],
                default_wardrobe="weathered slate trench coat with upturned collar",
                voice_description="Gravelly veteran detective, dry humor.",
            ),
        }
        project_store.save_project(working)

    project_store.patch_page(
        SAMPLE_PROJECT_SLUG,
        1,
        PagePatchRequest(
            template_id="front_cover_hero",
            scene_header="COVER -- Neon Circuit",
            cover_meta=CoverMeta(
                masthead="NEON CIRCUIT",
                subtitle="ZERO-GPU INTERACTIVE SAMPLE",
                issue_badge="SAMPLE #01",
                tagline="RAIN, CHROME, AND ONE UNTRACED SIGNAL.",
                credits="BLUEPRINT STUDIO PREVIEW",
            ),
            slots={
                "s1": {
                    "panel_type": "character",
                    "shot_scale": "medium_shot",
                    "character_profile_ids": ["nova-lin"],
                    "chunks": [
                        "Nova Lin standing beneath rain-slick neon alley signage",
                        "cropped charcoal bomber jacket over synth-mesh vest",
                        "medium hero key art pose looking toward camera",
                        "dramatic cyberpunk key light, reflection on wet asphalt",
                    ],
                },
                "s2": {
                    "panel_type": "environment",
                    "shot_scale": "close_up",
                    "chunks": [
                        "glowing obsidian data key resting beside a steaming bowl",
                        "",
                        "macro tabletop insert shot",
                        "rain-speckled glass reflections",
                    ],
                },
            },
        ),
    )

    project_store.patch_page(
        SAMPLE_PROJECT_SLUG,
        2,
        PagePatchRequest(
            template_id="turning_point_4panel",
            scene_header="SCENE 2 -- Back-Alley Noodle Stand",
            slots={
                "s1": {
                    "panel_type": "character",
                    "shot_scale": "medium_shot",
                    "character_profile_ids": ["nova-lin"],
                    "chunks": [
                        "Nova Lin leaning over a steel counter holding a glowing chip",
                        "cropped charcoal bomber jacket over synth-mesh vest",
                        "three-quarter shot, confident expression",
                        "neon turquoise mist in rain alley background",
                    ],
                    "captions": [
                        Caption(
                            id="cap_sample_1",
                            text="02:14 AM -- SECTOR 7",
                            position="top_left",
                        )
                    ],
                    "balloons": [
                        Balloon(
                            id="bal_sample_1",
                            speaker="Nova Lin",
                            text="THE RELAY KEY JUST WOKE UP.",
                            style="speech",
                            position="top_right",
                        )
                    ],
                },
                "s2": {
                    "panel_type": "character",
                    "shot_scale": "medium_close_up",
                    "character_profile_ids": ["marcus-kane"],
                    "chunks": [
                        "Marcus Kane glancing sideways under the wet awning",
                        "weathered slate trench coat with upturned collar",
                        "medium close-up over shoulder",
                        "cool rain reflections on wet pavement",
                    ],
                    "balloons": [
                        Balloon(
                            id="bal_sample_2",
                            speaker="Marcus Kane",
                            text="KEEP IT QUIET UNTIL WE CLEAR THE BLOCK.",
                            style="whisper",
                            position="top_left",
                        )
                    ],
                },
                "s3": {
                    "panel_type": "character",
                    "shot_scale": "wide_shot",
                    "character_profile_ids": ["nova-lin", "marcus-kane"],
                    "chunks": [
                        "Nova Lin and Marcus Kane crossing the slick intersection",
                        "charcoal bomber jacket and weathered slate trench coat",
                        "wide two-shot in dynamic stride",
                        "overhead monorail lights sweeping through mist",
                    ],
                    "sfx": [
                        SfxItem(
                            id="sfx_sample_1",
                            text="KRAKOOM",
                            position="top_center",
                            color="#E5484D",
                        )
                    ],
                },
                "s4": {
                    "panel_type": "environment",
                    "shot_scale": "extreme_close_up",
                    "chunks": [
                        "encrypted circuit traces pulsing emerald",
                        "",
                        "extreme close-up detail inset",
                        "inside a rain-damp alley terminal",
                    ],
                },
            },
        ),
    )

    latest = project_store.get_project(SAMPLE_PROJECT_SLUG)
    for page in latest.pages:
        for sid in page.slots:
            render_service.render_slot(
                SAMPLE_PROJECT_SLUG,
                sid,
                RenderRequest(
                    page_number=page.page_number,
                    engine_id="blueprint-local",
                    run_qa=False,
                    ensure_cast_sheets=False,
                ),
            )

    with project_store.get_lock(SAMPLE_PROJECT_SLUG):
        ready = project_store.get_project(SAMPLE_PROJECT_SLUG)
        pdir = project_store.project_dir(SAMPLE_PROJECT_SLUG)
        for idx, page in enumerate(ready.pages):
            page_out = pdir / "pages" / f"page_{page.page_number:03d}.png"
            meta_out: dict[str, Any] = {}
            render_koma_page(
                page,
                str(page_out),
                comic_title=ready.title,
                project_root=pdir,
                metadata_out=meta_out,
                dialogue_font=ready.dialogue_font,
                sfx_font=ready.sfx_font,
                title_font=ready.title_font,
                render_mode=ready.render_mode,
                reading_direction=ready.reading_direction,
                page_chrome=ready.page_chrome,
                harmonize_tones=ready.tone_harmonization,
            )
            page.composite_path = f"pages/{page_out.name}"
            adj = ready.pages[idx - 1] if idx > 0 else (ready.pages[1] if len(ready.pages) > 1 else None)
            page.critic_report = audit_composited_page(
                page,
                page_out,
                meta_out,
                adjacent_page=adj,
                project=ready,
                project_dir=pdir,
                use_vlm=False,
            )
        saved = project_store.save_project(ready)

    return saved, True

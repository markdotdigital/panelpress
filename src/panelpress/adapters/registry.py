"""EngineRegistry managing adapter registration, live/cached probes, Protected Node Gate, and health dot status."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, ImageDraw

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
    ImageEngineAdapter,
    TTSEngineAdapter,
    WriterEngineAdapter,
    extract_mask_luma,
)
from panelpress.approval_gate import ProtectedNodeGate
from panelpress.models import ApprovalState, EngineConfig


def _render_fallback_blueprint_card(
    out_path: Path,
    *,
    width: int,
    height: int,
    panel_id: str,
    seed: int,
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> None:
    """Fallback 64px-aligned Blueprint test-card renderer when M2 BlueprintAdapter is absent."""
    im = Image.new("RGB", (width, height), (18, 22, 36))
    draw = ImageDraw.Draw(im)
    for gx in range(0, width, 64):
        draw.line([(gx, 0), (gx, height)], fill=(36, 46, 72), width=1)
    for gy in range(0, height, 64):
        draw.line([(0, gy), (width, gy)], fill=(36, 46, 72), width=1)

    cx = int(round(crop_center[0] * width))
    cy = int(round(crop_center[1] * height))
    draw.rectangle([max(0, cx - 256), max(0, cy - 256), min(width, cx + 256), min(height, cy + 256)], outline=(229, 72, 77), width=2)
    draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=(244, 245, 248), width=2)
    draw.text((16, 16), f"BLUEPRINT {panel_id} ({width}x{height}) seed={seed}", fill=(244, 245, 248))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")


class _BuiltinBlueprintProbeAdapter:
    """Built-in Blueprint adapter used until M2 BlueprintAdapter is present."""

    adapter_type: ClassVar[str] = "blueprint"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online" if engine.enabled else "offline",
            online=bool(engine.enabled),
            protocol="local",
            active_model=engine.default_model or "blueprint-grid-v1",
            models=["blueprint-grid-v1"],
            samplers=["deterministic"],
            details={"zero_gpu": True},
        )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": 1,
                    "total_steps": 1,
                    "pct": 50,
                    "stage": "blueprint_synthesizing",
                },
            )
        _render_fallback_blueprint_card(
            req.out_path,
            width=req.width,
            height=req.height,
            panel_id=req.panel_id,
            seed=req.seed,
            crop_center=req.crop_center,
        )
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=req.model or engine.default_model or "blueprint-grid-v1",
            sampler="deterministic",
            steps=1,
            cfg_scale=1.0,
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 3),
            metadata={"zero_gpu": True},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        if req.is_masked and req.mask_path is not None:
            from panelpress.adapters.drawthings_grpc import encode_mask_to_ccv_tensor

            encode_mask_to_ccv_tensor(req.mask_path, width=req.width, height=req.height)

        with Image.open(req.init_image_path) as base_im:
            base_rgb = base_im.convert("RGB").copy()

        overlay = Image.new("RGB", base_rgb.size, (32, 48, 84))
        draw = ImageDraw.Draw(overlay)
        draw.text((24, 24), f"INPAINT {req.panel_id} seed={req.seed}", fill=(229, 72, 77))

        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        if req.is_masked and req.mask_path is not None and req.mask_path.is_file():
            with Image.open(req.mask_path) as m_im:
                mask_l = extract_mask_luma(m_im)
                if mask_l.size != base_rgb.size:
                    resized = mask_l.resize(base_rgb.size, Image.Resampling.BILINEAR)
                    mask_l.close()
                    mask_l = resized
            try:
                Image.composite(overlay, base_rgb, mask_l).save(req.out_path, format="PNG")
            finally:
                mask_l.close()
        else:
            Image.blend(base_rgb, overlay, min(1.0, max(0.05, req.strength))).save(
                req.out_path, format="PNG"
            )

        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": 1,
                    "total_steps": 1,
                    "pct": 100,
                    "stage": "image_decoded",
                },
            )
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=base_rgb.width,
            height=base_rgb.height,
            seed=req.seed,
            engine_id=engine.id,
            model=req.model or engine.default_model or "blueprint-grid-v1",
            sampler="deterministic",
            steps=1,
            cfg_scale=1.0,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 3),
            metadata={"zero_gpu": True},
        )

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        del engine_id, job_id
        return 0


class EngineRegistry:
    """Thread-safe registry of image/writer adapters, ProtectedNodeGate, and cached probe snapshots."""

    def __init__(self, approval_state_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._image_adapters: dict[str, ImageEngineAdapter] = {}
        self._writer_adapters: dict[str, WriterEngineAdapter] = {}
        self._tts_adapters: dict[str, TTSEngineAdapter] = {}
        self._probe_cache: dict[str, EngineProbeResult] = {}
        self._active_renders: dict[str, dict[str, Any]] = {}
        self._approval_provider: Callable[[EngineConfig], ApprovalState | None] | None = None

        self.approval_gate = ProtectedNodeGate(state_path=approval_state_path)
        self.set_approval_provider(self.approval_gate.get_approval_state)

        # Blueprint: prefer M2 BlueprintAdapter when available, else built-in fallback
        try:
            from panelpress.adapters.blueprint import BlueprintAdapter  # type: ignore

            self.register_image_adapter("blueprint", BlueprintAdapter())
        except ImportError:
            self.register_image_adapter("blueprint", _BuiltinBlueprintProbeAdapter())

        from panelpress.adapters.drawthings_client import DrawThingsGrpcAdapter
        from panelpress.adapters.fal_ai import FalAIAdapter
        from panelpress.adapters.gemini_image import GeminiImageAdapter
        from panelpress.adapters.openai_image import OpenAIImageAdapter
        from panelpress.adapters.runpod_serverless import RunPodServerlessAdapter
        from panelpress.adapters.tiiny import TiinyAdapter
        from panelpress.adapters.writer import (
            LMStudioAdapter,
            OllamaAdapter,
            OpenAICompatAdapter,
        )

        self.register_image_adapter("draw_things_grpc", DrawThingsGrpcAdapter())
        self.register_image_adapter("openai_image", OpenAIImageAdapter())
        self.register_image_adapter("runpod_serverless", RunPodServerlessAdapter())
        self.register_image_adapter("fal_ai", FalAIAdapter())
        self.register_image_adapter("gemini_image", GeminiImageAdapter())
        tiiny_adapter = TiinyAdapter()
        self.register_image_adapter("tiiny_ai", tiiny_adapter)
        self.register_writer_adapter("tiiny_ai", tiiny_adapter)
        self.register_writer_adapter("lm_studio", LMStudioAdapter())
        self.register_writer_adapter("ollama", OllamaAdapter())
        self.register_writer_adapter("openai_compat", OpenAICompatAdapter())

        try:
            from panelpress.adapters.writer import OpenRouterAdapter  # type: ignore

            self.register_writer_adapter("openrouter", OpenRouterAdapter())
        except ImportError:
            pass

        try:
            from panelpress.adapters.comfyui import ComfyUIAdapter  # type: ignore

            self.register_image_adapter("comfyui", ComfyUIAdapter())
        except ImportError:
            pass

        try:
            from panelpress.adapters.kokoro_tts import KokoroTTSAdapter  # type: ignore

            self.register_tts_adapter("kokoro_tts", KokoroTTSAdapter())
        except ImportError:
            pass

        try:
            from panelpress.adapters.mlx_local import MLXLocalAdapter  # type: ignore

            self.register_writer_adapter("mlx_local", MLXLocalAdapter())
        except ImportError:
            pass

        try:
            from panelpress.adapters.qwen3_tts import Qwen3TTSAdapter  # type: ignore

            self.register_tts_adapter("qwen3_tts", Qwen3TTSAdapter())
        except ImportError:
            pass

        try:
            from panelpress.adapters.cloud_tts import (  # type: ignore
                ElevenLabsTTSAdapter,
                GeminiTTSAdapter,
                OpenAITTSAdapter,
            )

            self.register_tts_adapter("openai_tts", OpenAITTSAdapter())
            self.register_tts_adapter("elevenlabs_tts", ElevenLabsTTSAdapter())
            self.register_tts_adapter("gemini_tts", GeminiTTSAdapter())
        except ImportError:
            pass

    def register_image_adapter(self, adapter_type: str, adapter: ImageEngineAdapter) -> None:
        with self._lock:
            self._image_adapters[adapter_type] = adapter

    def register_writer_adapter(self, adapter_type: str, adapter: WriterEngineAdapter) -> None:
        with self._lock:
            self._writer_adapters[adapter_type] = adapter

    def register_tts_adapter(self, adapter_type: str, adapter: TTSEngineAdapter) -> None:
        with self._lock:
            self._tts_adapters[adapter_type] = adapter

    def set_approval_provider(
        self, provider: Callable[[EngineConfig], ApprovalState | None] | None
    ) -> None:
        with self._lock:
            self._approval_provider = provider

    def get_image_adapter(self, adapter_type: str) -> ImageEngineAdapter | None:
        with self._lock:
            return self._image_adapters.get(adapter_type)

    def get_writer_adapter(self, adapter_type: str) -> WriterEngineAdapter | None:
        with self._lock:
            return self._writer_adapters.get(adapter_type)

    def get_tts_adapter(self, adapter_type: str) -> TTSEngineAdapter | None:
        with self._lock:
            return self._tts_adapters.get(adapter_type)

    def list_registered_image_adapter_types(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._image_adapters.keys())

    def get_approval_state(self, engine: EngineConfig) -> ApprovalState | None:
        with self._lock:
            provider = self._approval_provider
        if provider is not None:
            return provider(engine)
        if engine.guard_policy and engine.guard_policy.require_human_approval:
            return ApprovalState(approved=False, scope="none")
        return None

    def mark_wedged(self, engine_id: str, reason: str, panel_id: str = "") -> None:
        from panelpress.adapters.drawthings_client import mark_drawthings_wedged

        mark_drawthings_wedged(engine_id, reason, panel_id=panel_id)

    def clear_wedged(self, engine_id: str) -> None:
        from panelpress.adapters.drawthings_client import clear_drawthings_wedged

        clear_drawthings_wedged(engine_id)

    def get_wedged_state(self, engine_id: str) -> dict[str, Any]:
        from panelpress.adapters.drawthings_client import get_drawthings_wedged_state

        return get_drawthings_wedged_state(engine_id)

    def set_active_render(self, engine_id: str, info: dict[str, Any]) -> None:
        """Record metadata for an in-flight render or inpaint running on `engine_id`."""
        payload = dict(info)
        payload.setdefault("started_at", time.time())
        with self._lock:
            self._active_renders[engine_id] = payload

    def clear_active_render(self, engine_id: str, job_id: str | None = None) -> None:
        """Clear the active render record for `engine_id` if `job_id` matches (or is None)."""
        with self._lock:
            cur = self._active_renders.get(engine_id)
            if cur is None:
                return
            if job_id is not None and cur.get("job_id") != job_id:
                return
            self._active_renders.pop(engine_id, None)

    def get_active_render(self, engine_id: str) -> dict[str, Any] | None:
        """Return a shallow copy of the current active render on `engine_id` with elapsed_sec."""
        with self._lock:
            cur = self._active_renders.get(engine_id)
            if cur is None:
                return None
            out = dict(cur)
        started_at = float(out.get("started_at") or time.time())
        out["elapsed_sec"] = round(max(0.0, time.time() - started_at), 1)
        return out

    def cached_probe(self, engine: EngineConfig) -> EngineProbeResult:
        from panelpress.adapters.cloud_image import resolve_engine_secret_status

        sec_env, sec_cfg = resolve_engine_secret_status(engine)
        with self._lock:
            cached = self._probe_cache.get(engine.id)
        if cached is not None:
            if cached.secret_env is None and cached.secret_configured is None and (sec_env is not None or sec_cfg is not None):
                return cached.model_copy(
                    update={
                        "secret_env": sec_env,
                        "secret_configured": sec_cfg,
                        "shared_secret_missing": cached.shared_secret_missing or (sec_cfg is False),
                    }
                )
            return cached
        if engine.adapter == "blueprint":
            res = self._image_adapters["blueprint"].probe(engine)
            with self._lock:
                self._probe_cache[engine.id] = res
            return res
        secret_missing = sec_cfg is False
        init_status = "offline" if (not engine.enabled or secret_missing) else "unknown"
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status=init_status,
            online=False,
            url=engine.endpoint,
            active_model=engine.default_model,
            shared_secret_missing=secret_missing,
            secret_env=sec_env,
            secret_configured=sec_cfg,
        )

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        from panelpress.adapters.cloud_image import resolve_engine_secret_status

        sec_env, sec_cfg = resolve_engine_secret_status(engine)
        if not engine.enabled:
            res = EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=engine.endpoint,
                active_model=engine.default_model,
                shared_secret_missing=(sec_cfg is False),
                secret_env=sec_env,
                secret_configured=sec_cfg,
                error="Engine is disabled",
            )
            with self._lock:
                self._probe_cache[engine.id] = res
            return res

        adapter: Any = None
        if engine.role in {"image", "both"}:
            adapter = self.get_image_adapter(engine.adapter)
        if adapter is None and engine.role in {"writer", "both"}:
            adapter = self.get_writer_adapter(engine.adapter)
        if adapter is None and engine.role == "tts":
            adapter = self.get_tts_adapter(engine.adapter)

        if adapter is None:
            res = EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="unknown",
                online=False,
                url=engine.endpoint,
                active_model=engine.default_model,
                shared_secret_missing=(sec_cfg is False),
                secret_env=sec_env,
                secret_configured=sec_cfg,
                error=f"No adapter registered for {engine.adapter!r}",
            )
        else:
            try:
                res = adapter.probe(engine)
            except Exception as exc:
                res = EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="offline",
                    online=False,
                    url=engine.endpoint,
                    active_model=engine.default_model,
                    shared_secret_missing=(sec_cfg is False),
                    secret_env=sec_env,
                    secret_configured=sec_cfg,
                    error=str(exc),
                )

        if res.secret_env is None and sec_env is not None:
            res.secret_env = sec_env
        if res.secret_configured is None and sec_cfg is not None:
            res.secret_configured = sec_cfg
        if sec_cfg is False:
            res.shared_secret_missing = True

        if engine.role in {"image", "both"}:
            wedged_st = self.get_wedged_state(engine.id)
            if wedged_st.get("wedged"):
                res.wedged = True
                res.status = "wedged"
                if not res.error:
                    res.error = str(wedged_st.get("reason") or "Engine stalled")

            if engine.guard_policy is not None:
                eval_res = self.approval_gate.evaluate_node_eligibility(
                    engine,
                    model_name=res.active_model,
                    probe_result=res,
                    wedged_state=wedged_st,
                    force_refresh=True,
                )
                res.headroom = eval_res
                res.wedged = eval_res.wedged
                if eval_res.wedged:
                    res.status = "wedged"
                    if not res.error:
                        res.error = eval_res.wedged_reason or eval_res.reason
                elif not res.online:
                    res.status = "offline"
                elif not eval_res.eligible:
                    res.status = "degraded"
                    if not res.error:
                        res.error = eval_res.reason
                elif engine.guard_policy.require_human_approval and not (
                    eval_res.approval and eval_res.approval.approved
                ):
                    res.status = "approval_needed"
                else:
                    res.status = "online"

        with self._lock:
            self._probe_cache[engine.id] = res
        return res

    def probe_all(self, engines: list[EngineConfig]) -> dict[str, EngineProbeResult]:
        return {eng.id: self.probe(eng) for eng in engines}

    def remove_cached_probe(self, engine_id: str) -> None:
        with self._lock:
            self._probe_cache.pop(engine_id, None)

    def compute_dot_status(self, engines: list[EngineConfig], *, probe_live: bool = False) -> str:
        enabled = [e for e in engines if e.enabled]
        if not enabled:
            return "offline"

        statuses: list[tuple[EngineConfig, EngineProbeResult, ApprovalState | None]] = []
        for eng in enabled:
            pr = self.probe(eng) if probe_live else self.cached_probe(eng)
            app_state = self.get_approval_state(eng)
            statuses.append((eng, pr, app_state))

        any_approval_needed = False
        any_online = False
        any_degraded_or_offline = False

        for eng, pr, app_state in statuses:
            requires_approval = bool(
                eng.guard_policy and eng.guard_policy.require_human_approval
            )
            if pr.status == "approval_needed" or (
                requires_approval and pr.online and (app_state is None or not app_state.approved)
            ):
                any_approval_needed = True
            if pr.online and pr.status == "online":
                any_online = True
            elif pr.status in {"degraded", "offline", "wedged", "unknown"}:
                any_degraded_or_offline = True

        if any_approval_needed:
            return "approval_needed"
        if any_online and not any_degraded_or_offline:
            return "online"
        if any_online:
            return "degraded"
        return "offline"

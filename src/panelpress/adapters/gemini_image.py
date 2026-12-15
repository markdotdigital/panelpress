"""Native Google Gemini Image REST API adapter implementing `ImageEngineAdapter`."""

from __future__ import annotations

import base64
import math
import time
from typing import Any, ClassVar

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
)
from panelpress.adapters.cloud_image import (
    ActiveCloudJob,
    CloudHttpTransport,
    CloudJobTracker,
    RenderCancelledError,
    cancellable_json_request,
    decode_image_data_uri,
    encode_image_png_bytes,
    prepare_reference_images,
    redact_secret,
    resolve_effective_max_refs,
    resolve_provider_model_id,
    resolve_secret_env,
    save_cloud_image_bytes,
    validate_and_load_inpaint_mask,
)
from panelpress.models import EngineConfig

GEMINI_DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_IMAGE_CATALOG_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
    "gemini-3.1-flash-image-preview",
)

_GEMINI_ASPECT_RATIOS: tuple[tuple[str, float], ...] = (
    ("1:1", 1.0),
    ("2:3", 2.0 / 3.0),
    ("3:2", 3.0 / 2.0),
    ("3:4", 3.0 / 4.0),
    ("4:3", 4.0 / 3.0),
    ("4:5", 4.0 / 5.0),
    ("5:4", 5.0 / 4.0),
    ("9:16", 9.0 / 16.0),
    ("16:9", 16.0 / 9.0),
    ("21:9", 21.0 / 9.0),
)


def _gemini_endpoint(endpoint: str | None) -> str:
    raw = str(endpoint or "").strip().rstrip("/")
    return raw or GEMINI_DEFAULT_ENDPOINT


def _closest_gemini_aspect_ratio(width: int, height: int) -> str:
    target = max(1, int(width)) / float(max(1, int(height)))
    label, _ = min(
        _GEMINI_ASPECT_RATIOS,
        key=lambda item: abs(math.log(item[1] / target)),
    )
    return label


def _extract_gemini_image_bytes(payload: dict[str, Any]) -> bytes:
    prompt_fb = payload.get("promptFeedback")
    if isinstance(prompt_fb, dict) and prompt_fb.get("blockReason"):
        raise RuntimeError(f"Gemini blocked prompt: {prompt_fb.get('blockReason')}")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise RuntimeError(f"Gemini response missing candidates[0]: {str(payload)[:240]}")

    cand0 = candidates[0]
    content = cand0.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict):
                raw_b64 = str(inline.get("data") or "").strip()
                if raw_b64:
                    return decode_image_data_uri(raw_b64)

    finish_reason = str(cand0.get("finishReason") or cand0.get("finish_reason") or "").strip()
    if finish_reason and finish_reason.upper() not in {"STOP", "MAX_TOKENS"}:
        raise RuntimeError(f"Gemini image generation stopped with finishReason={finish_reason}")
    raise RuntimeError(f"Gemini response did not include an image part: {str(cand0)[:240]}")


class GeminiImageAdapter:
    """Clean-room Google Gemini Image REST adapter supporting up to 14 inline reference images."""

    adapter_type: ClassVar[str] = "gemini_image"

    def __init__(
        self,
        *,
        request_timeout: float = 180.0,
        transport: CloudHttpTransport | None = None,
    ) -> None:
        self._request_timeout = max(1.0, float(request_timeout))
        self._transport = transport
        self._tracker = CloudJobTracker()

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        return self._tracker.cancel(engine_id, job_id)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = _gemini_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(
            engine, ("GEMINI_API_KEY", "GOOGLE_API_KEY")
        )
        eff_env = env_name or "GEMINI_API_KEY"
        if not configured or not api_key:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                active_model=engine.default_model,
                models=[],
                shared_secret_missing=True,
                secret_env=eff_env,
                secret_configured=False,
                error=f"Missing {eff_env}",
            )

        models_url = f"{base}/models"
        headers = {"x-goog-api-key": api_key, "Accept": "application/json"}
        probe_job = ActiveCloudJob(
            job_id=f"probe_{engine.id}_{time.monotonic_ns()}",
            engine_id=engine.id,
        )
        try:
            res = cancellable_json_request(
                probe_job,
                "GET",
                models_url,
                headers=headers,
                timeout=6.0,
                transport=self._transport,
                secrets=(api_key,),
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                active_model=engine.default_model,
                models=[],
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                error=redact_secret(str(exc), api_key),
            )

        discovered: list[str] = []
        for item in res.get("models") or []:
            if not isinstance(item, dict):
                continue
            raw_name = str(item.get("name") or "").strip()
            clean_name = raw_name.removeprefix("models/").strip()
            if not clean_name:
                continue
            low = clean_name.lower()
            if "image" in low or "nano-banana" in low:
                if clean_name not in discovered:
                    discovered.append(clean_name)

        if not discovered:
            discovered = list(GEMINI_IMAGE_CATALOG_MODELS)
        if engine.default_model and engine.default_model not in discovered:
            discovered.insert(0, engine.default_model)

        active_model = engine.default_model or discovered[0]
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=base,
            protocol="https" if base.startswith("https://") else "http",
            active_model=active_model,
            models=discovered,
            shared_secret_missing=False,
            secret_env=eff_env,
            secret_configured=True,
            details={"models_url": redact_secret(models_url, api_key), "probe_mode": "non_billable_models_list"},
        )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RenderCancelledError("Render cancelled")

        t0 = time.time()
        base = _gemini_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(
            engine, ("GEMINI_API_KEY", "GOOGLE_API_KEY")
        )
        if not configured or not api_key:
            raise RuntimeError(
                f"Missing {env_name or 'GEMINI_API_KEY'} for gemini_image engine {engine.id}"
            )

        model = resolve_provider_model_id(
            req.model,
            adapter="gemini_image",
            default_model=engine.default_model or "gemini-2.5-flash-image",
        )
        max_refs = min(14, resolve_effective_max_refs(model, adapter="gemini_image"))
        ref_paths = prepare_reference_images(
            req.reference_images or (),
            max_refs=max_refs,
            model=model,
            adapter="gemini_image",
        )
        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())

        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": 0,
                    "total_steps": req.steps,
                    "pct": 15,
                    "stage": "dispatching",
                },
            )

        parts: list[dict[str, Any]] = [{"text": prompt_text}]
        for rp in ref_paths:
            b64 = base64.b64encode(encode_image_png_bytes(rp)).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})

        payload: dict[str, Any] = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {
                    "aspectRatio": _closest_gemini_aspect_ratio(req.width, req.height)
                },
            },
        }
        url = f"{base}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            res = cancellable_json_request(
                job,
                "POST",
                url,
                headers=headers,
                payload=payload,
                timeout=self._request_timeout,
                transport=self._transport,
                secrets=(api_key,),
            )
            img_bytes = _extract_gemini_image_bytes(res)
            save_cloud_image_bytes(
                img_bytes,
                req.out_path,
                req.width,
                req.height,
                crop_center=req.crop_center,
            )
        except RenderCancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(redact_secret(str(exc), api_key)) from exc
        finally:
            self._tracker.finish_job(req.job_id)

        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": req.steps,
                    "total_steps": req.steps,
                    "pct": 100,
                    "stage": "image_decoded",
                },
            )

        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=model,
            sampler="cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"reference_count": len(ref_paths), "provider": "gemini_image"},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RenderCancelledError("Render cancelled")

        # Directive 5: validate mask BEFORE resolving auth or issuing HTTP calls
        validated_mask = validate_and_load_inpaint_mask(
            req.mask_path,
            req.init_image_path,
            is_masked=req.is_masked,
            auto_align=req.auto_align,
        )

        t0 = time.time()
        base = _gemini_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(
            engine, ("GEMINI_API_KEY", "GOOGLE_API_KEY")
        )
        if not configured or not api_key:
            raise RuntimeError(
                f"Missing {env_name or 'GEMINI_API_KEY'} for gemini_image engine {engine.id}"
            )

        model = resolve_provider_model_id(
            req.model,
            adapter="gemini_image",
            default_model=engine.default_model or "gemini-2.5-flash-image",
        )
        base_prompt = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())

        init_b64 = base64.b64encode(encode_image_png_bytes(req.init_image_path)).decode("ascii")
        parts: list[dict[str, Any]] = []
        used_images = 1
        if validated_mask is not None:
            edit_prompt = (
                f"Edit Image 1 strictly inside the white region shown in Image 2 (the edit mask), "
                f"keeping unmasked areas consistent: {base_prompt}"
            )
            parts.append({"text": edit_prompt})
            parts.append({"inlineData": {"mimeType": "image/png", "data": init_b64}})
            mask_b64 = base64.b64encode(validated_mask.luma_png_bytes).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": mask_b64}})
            used_images += 1
        else:
            edit_prompt = f"Edit Image 1 while preserving composition and character identity: {base_prompt}"
            parts.append({"text": edit_prompt})
            parts.append({"inlineData": {"mimeType": "image/png", "data": init_b64}})

        remaining_budget = max(0, 14 - used_images)
        extra_refs = (
            prepare_reference_images(
                req.reference_images or (),
                max_refs=remaining_budget,
                model=model,
                adapter="gemini_image",
            )
            if remaining_budget > 0
            else []
        )
        for rp in extra_refs:
            ref_b64 = base64.b64encode(encode_image_png_bytes(rp)).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/png", "data": ref_b64}})

        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": 0,
                    "total_steps": req.steps,
                    "pct": 15,
                    "stage": "dispatching",
                },
            )

        payload: dict[str, Any] = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {
                    "aspectRatio": _closest_gemini_aspect_ratio(req.width, req.height)
                },
            },
        }
        url = f"{base}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            res = cancellable_json_request(
                job,
                "POST",
                url,
                headers=headers,
                payload=payload,
                timeout=self._request_timeout,
                transport=self._transport,
                secrets=(api_key,),
            )
            img_bytes = _extract_gemini_image_bytes(res)
            save_cloud_image_bytes(
                img_bytes,
                req.out_path,
                req.width,
                req.height,
                crop_center=req.crop_center,
            )
        except RenderCancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(redact_secret(str(exc), api_key)) from exc
        finally:
            self._tracker.finish_job(req.job_id)

        if emit_event is not None:
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": req.steps,
                    "total_steps": req.steps,
                    "pct": 100,
                    "stage": "image_decoded",
                },
            )

        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=model,
            sampler="cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"is_masked": validated_mask is not None, "provider": "gemini_image"},
        )

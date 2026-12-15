"""Native fal.ai Queue API adapter implementing `ImageEngineAdapter` for FLUX.2 & FLUX Kontext."""

from __future__ import annotations

import time
import urllib.request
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
    CloudHttpStatusError,
    CloudHttpTransport,
    CloudJobTracker,
    RenderCancelledError,
    cancellable_json_request,
    cancellable_sleep,
    decode_image_data_uri,
    download_image_bytes,
    encode_image_data_uri,
    prepare_reference_images,
    redact_secret,
    resolve_provider_model_id,
    resolve_secret_env,
    save_cloud_image_bytes,
    validate_and_load_inpaint_mask,
)
from panelpress.models import EngineConfig

FAL_DEFAULT_ENDPOINT = "https://queue.fal.run"
FAL_CATALOG_MODELS: tuple[str, ...] = (
    "fal-ai/flux-pro/kontext",
    "fal-ai/flux-pro/kontext/max",
    "fal-ai/flux-pro/kontext/multi",
    "fal-ai/flux-2-pro",
    "fal-ai/flux-2-flex",
    "fal-ai/flux-pro/v1.1",
)


def _fal_endpoint(endpoint: str | None) -> str:
    raw = str(endpoint or "").strip().rstrip("/")
    return raw or FAL_DEFAULT_ENDPOINT


def _fal_image_size(width: int, height: int) -> dict[str, int]:
    w = max(64, int(width))
    h = max(64, int(height))
    max_edge = max(w, h)
    min_edge = min(w, h)
    if max_edge > 1536:
        scale = 1536.0 / float(max_edge)
        w = int(round(w * scale))
        h = int(round(h * scale))
    elif min_edge < 512:
        scale = 512.0 / float(max(1, min_edge))
        w = int(round(w * scale))
        h = int(round(h * scale))
    snap_w = max(512, min(1536, int(round(w / 16.0)) * 16))
    snap_h = max(512, min(1536, int(round(h / 16.0)) * 16))
    return {"width": snap_w, "height": snap_h}


def _extract_fal_image_source(payload: dict[str, Any]) -> str:
    images = payload.get("images")
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, dict):
            url = str(first.get("url") or first.get("image_url") or "").strip()
            if url:
                return url
            b64 = str(first.get("b64_json") or first.get("base64") or "").strip()
            if b64:
                return b64 if b64.startswith("data:") else f"data:image/png;base64,{b64}"
        elif isinstance(first, str) and first.strip():
            return first.strip()

    single = payload.get("image")
    if isinstance(single, dict):
        url = str(single.get("url") or "").strip()
        if url:
            return url
        b64 = str(single.get("b64_json") or single.get("base64") or "").strip()
        if b64:
            return b64 if b64.startswith("data:") else f"data:image/png;base64,{b64}"
    elif isinstance(single, str) and single.strip():
        return single.strip()

    nested = payload.get("output")
    if isinstance(nested, dict):
        return _extract_fal_image_source(nested)

    raise RuntimeError(f"fal.ai response missing image output: {str(payload)[:240]}")


class FalAIAdapter:
    """Clean-room fal.ai Queue REST adapter for FLUX.2 & FLUX Kontext multi-ref rendering."""

    adapter_type: ClassVar[str] = "fal_ai"

    def __init__(
        self,
        *,
        poll_interval: float = 0.5,
        request_timeout: float = 180.0,
        max_poll_seconds: float = 300.0,
        transport: CloudHttpTransport | None = None,
    ) -> None:
        self._poll_interval = max(0.01, float(poll_interval))
        self._request_timeout = max(1.0, float(request_timeout))
        self._max_poll_seconds = max(5.0, float(max_poll_seconds))
        self._transport = transport
        self._tracker = CloudJobTracker()

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        return self._tracker.cancel(engine_id, job_id)

    def _catalog_for_engine(self, engine: EngineConfig) -> list[str]:
        models = list(FAL_CATALOG_MODELS)
        default_m = str(engine.default_model or "").strip()
        if default_m and default_m not in models:
            models.insert(0, default_m)
        return models

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        base = _fal_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(engine, ("FAL_KEY",))
        eff_env = env_name or "FAL_KEY"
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

        catalog = self._catalog_for_engine(engine)
        active_model = engine.default_model or catalog[0]

        if base.rstrip("/") == FAL_DEFAULT_ENDPOINT and self._transport is None:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=base,
                protocol="https",
                active_model=active_model,
                models=catalog,
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                details={"probe_mode": "non_billable_key_check"},
            )

        probe_job = ActiveCloudJob(job_id=f"probe_{engine.id}_{time.monotonic_ns()}", engine_id=engine.id)
        headers = {"Authorization": f"Key {api_key}", "Accept": "application/json"}
        req = urllib.request.Request(base, headers=headers, method="GET")
        try:
            from panelpress.adapters.cloud_image import cancellable_request

            cancellable_request(
                probe_job,
                req,
                timeout=5.0,
                transport=self._transport,
                secrets=(api_key,),
            )
        except CloudHttpStatusError as http_err:
            if http_err.code == 404:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="online",
                    online=True,
                    url=base,
                    protocol="https" if base.startswith("https://") else "http",
                    active_model=active_model,
                    models=catalog,
                    shared_secret_missing=False,
                    secret_env=eff_env,
                    secret_configured=True,
                    details={"probe_mode": "non_billable_get", "http_status": 404},
                )
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                active_model=active_model,
                models=[],
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                error=redact_secret(str(http_err), api_key),
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                active_model=active_model,
                models=[],
                shared_secret_missing=False,
                secret_env=eff_env,
                secret_configured=True,
                error=redact_secret(str(exc), api_key),
            )

        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            url=base,
            protocol="https" if base.startswith("https://") else "http",
            active_model=active_model,
            models=catalog,
            shared_secret_missing=False,
            secret_env=eff_env,
            secret_configured=True,
            details={"probe_mode": "non_billable_get"},
        )

    def _run_queue_job(
        self,
        *,
        job: ActiveCloudJob,
        base: str,
        submit_model: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        api_key: str,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None,
    ) -> bytes:
        submit_url = f"{base}/{submit_model.lstrip('/')}"
        submit_data = cancellable_json_request(
            job,
            "POST",
            submit_url,
            headers=headers,
            payload=payload,
            timeout=self._request_timeout,
            transport=self._transport,
            secrets=(api_key,),
        )

        # Support direct synchronous result payloads if a mock or gateway returns images immediately
        if (
            not submit_data.get("request_id")
            and not submit_data.get("status_url")
            and (submit_data.get("images") or submit_data.get("image") or submit_data.get("output"))
        ):
            img_source = _extract_fal_image_source(submit_data)
            return self._resolve_image_bytes(
                job=job,
                source=img_source,
                base=base,
                headers=headers,
                api_key=api_key,
            )

        request_id = str(submit_data.get("request_id") or submit_data.get("id") or "").strip()
        status_url = str(submit_data.get("status_url") or "").strip()
        response_url = str(submit_data.get("response_url") or "").strip()
        if not status_url:
            if not request_id:
                raise RuntimeError(
                    redact_secret(
                        f"fal.ai queue response missing request_id/status_url: {str(submit_data)[:200]}",
                        api_key,
                    )
                )
            status_url = f"{base}/{submit_model.lstrip('/')}/requests/{request_id}/status"
        if not response_url:
            if not request_id:
                raise RuntimeError("fal.ai queue response missing request_id/response_url")
            response_url = f"{base}/{submit_model.lstrip('/')}/requests/{request_id}"

        deadline = time.monotonic() + self._max_poll_seconds
        poll_count = 0
        while True:
            if job.is_cancelled():
                raise RenderCancelledError("Render cancelled")
            status_data = cancellable_json_request(
                job,
                "GET",
                status_url,
                headers={"Authorization": f"Key {api_key}", "Accept": "application/json"},
                timeout=30.0,
                transport=self._transport,
                secrets=(api_key,),
            )
            st = str(status_data.get("status") or "").strip().upper()
            if st == "COMPLETED":
                break
            if st in {"FAILED", "ERROR"}:
                err_msg = status_data.get("error") or status_data.get("detail") or st
                raise RuntimeError(
                    redact_secret(f"fal.ai job failed: {err_msg}", api_key)
                )
            if st in {"CANCELLED", "CANCELED"}:
                raise RenderCancelledError("Render cancelled by fal.ai queue")

            poll_count += 1
            if emit_event is not None:
                emit_event(
                    "render.signpost",
                    {
                        "job_id": req.job_id,
                        "slot_id": req.slot_id,
                        "panel_id": req.panel_id,
                        "page_number": req.page_number,
                        "step": min(req.steps, poll_count),
                        "total_steps": req.steps,
                        "pct": min(90, 20 + poll_count * 10),
                        "stage": "in_progress",
                    },
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"fal.ai queue job {request_id or submit_model} timed out")
            cancellable_sleep(job, self._poll_interval)

        result_data = cancellable_json_request(
            job,
            "GET",
            response_url,
            headers={"Authorization": f"Key {api_key}", "Accept": "application/json"},
            timeout=self._request_timeout,
            transport=self._transport,
            secrets=(api_key,),
        )
        img_source = _extract_fal_image_source(result_data)
        return self._resolve_image_bytes(
            job=job,
            source=img_source,
            base=base,
            headers=headers,
            api_key=api_key,
        )

    def _resolve_image_bytes(
        self,
        *,
        job: ActiveCloudJob,
        source: str,
        base: str,
        headers: dict[str, str],
        api_key: str,
    ) -> bytes:
        if source.startswith(("http://", "https://")):
            return download_image_bytes(
                job,
                source,
                engine_endpoint=base,
                headers=headers,
                timeout=self._request_timeout,
                transport=self._transport,
                secrets=(api_key,),
            )
        return decode_image_data_uri(source)

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RenderCancelledError("Render cancelled")

        t0 = time.time()
        base = _fal_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(engine, ("FAL_KEY",))
        if not configured or not api_key:
            raise RuntimeError(f"Missing {env_name or 'FAL_KEY'} for fal_ai engine {engine.id}")

        model = resolve_provider_model_id(
            req.model,
            adapter="fal_ai",
            default_model=engine.default_model or "fal-ai/flux-pro/kontext",
        ).lstrip("/")

        ref_paths = prepare_reference_images(
            req.reference_images or (),
            model=model,
            adapter="fal_ai",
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

        payload: dict[str, Any] = {
            "prompt": prompt_text,
            "image_size": _fal_image_size(req.width, req.height),
        }
        if req.seed is not None:
            payload["seed"] = int(req.seed)

        model_low = model.lower()
        if ref_paths:
            if len(ref_paths) > 1 or "kontext/multi" in model_low or "flux-2" in model_low or "flux.2" in model_low:
                payload["image_urls"] = [encode_image_data_uri(rp) for rp in ref_paths]
            else:
                payload["image_url"] = encode_image_data_uri(ref_paths[0])

        headers = {
            "Authorization": f"Key {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            raw_bytes = self._run_queue_job(
                job=job,
                base=base,
                submit_model=model,
                headers=headers,
                payload=payload,
                api_key=api_key,
                req=req,
                emit_event=emit_event,
            )
            save_cloud_image_bytes(
                raw_bytes,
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
            metadata={"reference_count": len(ref_paths), "provider": "fal_ai"},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RenderCancelledError("Render cancelled")

        # Directive 5: validate mask BEFORE resolving secrets or making HTTP calls
        validated_mask = validate_and_load_inpaint_mask(
            req.mask_path,
            req.init_image_path,
            is_masked=req.is_masked,
            auto_align=req.auto_align,
        )

        t0 = time.time()
        base = _fal_endpoint(engine.endpoint)
        env_name, api_key, configured = resolve_secret_env(engine, ("FAL_KEY",))
        if not configured or not api_key:
            raise RuntimeError(f"Missing {env_name or 'FAL_KEY'} for fal_ai engine {engine.id}")

        model = resolve_provider_model_id(
            req.model,
            adapter="fal_ai",
            default_model=engine.default_model or "fal-ai/flux-pro/kontext",
        ).lstrip("/")

        if validated_mask is not None:
            if not model.lower().endswith(("/fill", "/inpainting", "/edit")):
                submit_model = "fal-ai/flux-pro/v1/fill"
            else:
                submit_model = model
        else:
            submit_model = model

        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        init_uri = encode_image_data_uri(req.init_image_path)
        payload: dict[str, Any] = {
            "prompt": prompt_text,
            "image_size": _fal_image_size(req.width, req.height),
            "image_url": init_uri,
        }
        if req.seed is not None:
            payload["seed"] = int(req.seed)
        if req.strength is not None:
            payload["strength"] = float(req.strength)
        if validated_mask is not None:
            payload["mask_url"] = validated_mask.luma_data_uri
        else:
            ref_paths = prepare_reference_images(
                req.reference_images or (),
                model=submit_model,
                adapter="fal_ai",
            )
            if ref_paths and ("flux-2" in submit_model.lower() or "kontext/multi" in submit_model.lower()):
                payload["image_urls"] = [init_uri, *(encode_image_data_uri(rp) for rp in ref_paths)]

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

        headers = {
            "Authorization": f"Key {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            raw_bytes = self._run_queue_job(
                job=job,
                base=base,
                submit_model=submit_model,
                headers=headers,
                payload=payload,
                api_key=api_key,
                req=req,
                emit_event=emit_event,
            )
            save_cloud_image_bytes(
                raw_bytes,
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
            model=submit_model,
            sampler="cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"is_masked": validated_mask is not None, "provider": "fal_ai"},
        )

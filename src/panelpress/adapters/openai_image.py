"""OpenAI-compatible Image API adapter for native OpenAI, RunPod pods, vLLM-Omni, and cloud image endpoints."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import uuid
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
    cancellable_request,
    decode_image_data_uri,
    download_image_bytes,
    encode_image_data_uri,
    encode_image_png_bytes,
    is_native_openai_endpoint,
    prepare_reference_images,
    redact_secret,
    resolve_effective_max_refs,
    resolve_provider_model_id,
    resolve_secret_env,
    save_cloud_image_bytes,
    validate_and_load_inpaint_mask,
)
from panelpress.models import EngineConfig

OPENAI_DEFAULT_ENDPOINT = "https://api.openai.com/v1"


def _api_base(endpoint: str | None) -> str:
    raw = str(endpoint or "").strip().rstrip("/")
    if not raw:
        raise ValueError("openai_image engine requires a non-empty endpoint URL")
    return raw


def _v1_url(base: str, suffix: str) -> str:
    clean_suffix = suffix.lstrip("/")
    if base.endswith("/v1"):
        return f"{base}/{clean_suffix}"
    return f"{base}/v1/{clean_suffix}"


def _resolve_openai_auth(
    engine: EngineConfig,
    base: str,
) -> tuple[str | None, str | None, bool | None]:
    """
    Return `(env_name, secret_value, secret_configured_or_none)`.
    - Explicit `api_key_env`/`secret_env`: required (True/False).
    - Native OpenAI (`api.openai.com`): defaults to `OPENAI_API_KEY` (True/False).
    - Custom OpenAI-compatible pod without env config: `(None, None, None)`.
    """
    explicit = (engine.api_key_env or "").strip() or (engine.secret_env or "").strip()
    if explicit:
        env_name, val, configured = resolve_secret_env(engine, ())
        return env_name, val, configured
    if is_native_openai_endpoint(base):
        env_name, val, configured = resolve_secret_env(engine, ("OPENAI_API_KEY",))
        return env_name, val, configured
    return None, None, None


def _auth_headers(
    secret_value: str | None,
    *,
    json_body: bool = True,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    if json_body:
        headers["Content-Type"] = "application/json"
    token = str(secret_value or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_native_openai(base_url: str, model: str) -> bool:
    model_low = str(model or "").strip().lower()
    try:
        parsed = urllib.parse.urlparse(str(base_url or "").strip())
        is_openai_host = parsed.scheme.lower() == "https" and (parsed.hostname or "").lower() == "api.openai.com"
    except Exception:
        is_openai_host = False
    return is_openai_host or model_low.startswith(("gpt-image-", "dall-e-"))


def _snap_openai_size(width: int, height: int, model: str) -> str:
    model_low = str(model or "").strip().lower()
    if model_low.startswith("dall-e-3"):
        if width > height * 1.15:
            return "1792x1024"
        if height > width * 1.15:
            return "1024x1792"
        return "1024x1024"
    if model_low.startswith("dall-e-2"):
        return "1024x1024"
    if width > height * 1.15:
        return "1536x1024"
    if height > width * 1.15:
        return "1024x1536"
    return "1024x1024"


def _build_multipart_body(
    fields: dict[str, str],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []

    for name, val in fields.items():
        if val is None or val == "":
            continue
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{val}\r\n"
            ).encode()
        )

    for field_name, filename, data_bytes, mime_type in files:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {mime_type}\r\n\r\n"
            ).encode()
            + data_bytes
            + b"\r\n"
        )

    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _extract_openai_image_bytes(
    job: ActiveCloudJob,
    data: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout: float,
    base_url: str,
    transport: CloudHttpTransport | None,
    secret_value: str | None,
) -> bytes:
    items = data.get("data")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        raise RuntimeError(
            redact_secret(f"Image API response missing data[0]: {str(data)[:240]}", secret_value)
        )
    item0 = items[0]
    if item0.get("b64_json"):
        return decode_image_data_uri(str(item0["b64_json"]))
    if item0.get("url"):
        return download_image_bytes(
            job,
            str(item0["url"]),
            engine_endpoint=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            secrets=(secret_value,),
        )
    raise RuntimeError("Image API returned empty image payload")


class OpenAIImageAdapter:
    """Open-source cloud / native OpenAI / RunPod Pod / vLLM-Omni image endpoint adapter."""

    adapter_type: ClassVar[str] = "openai_image"

    def __init__(
        self,
        *,
        request_timeout: float = 240.0,
        transport: CloudHttpTransport | None = None,
    ) -> None:
        self._request_timeout = max(1.0, float(request_timeout))
        self._transport = transport
        self._tracker = CloudJobTracker()

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        return self._tracker.cancel(engine_id, job_id)

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        try:
            base = _api_base(engine.endpoint or OPENAI_DEFAULT_ENDPOINT)
        except ValueError as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                error=str(exc),
            )

        env_name, secret_val, configured = _resolve_openai_auth(engine, base)
        if configured is False:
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
                secret_env=env_name,
                secret_configured=False,
                error=f"Missing {env_name or 'OPENAI_API_KEY'}",
            )

        models_url = _v1_url(base, "models")
        headers = _auth_headers(secret_val, json_body=False)
        probe_job = ActiveCloudJob(
            job_id=f"probe_{engine.id}_{time.monotonic_ns()}",
            engine_id=engine.id,
        )
        discovered: list[str] = []
        try:
            res = cancellable_json_request(
                probe_job,
                "GET",
                models_url,
                headers=headers,
                timeout=4.0,
                transport=self._transport,
                secrets=(secret_val,),
            )
            for item in res.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    discovered.append(str(item["id"]).strip())
            if engine.default_model and engine.default_model not in discovered:
                discovered.insert(0, engine.default_model)
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                active_model=engine.default_model or (discovered[0] if discovered else None),
                models=discovered,
                shared_secret_missing=False,
                secret_env=env_name,
                secret_configured=configured,
                details={"models_url": redact_secret(models_url, secret_val)},
            )
        except CloudHttpStatusError as http_err:
            if http_err.code in (404, 405) and engine.default_model:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="online",
                    online=True,
                    url=base,
                    protocol="https" if base.startswith("https://") else "http",
                    active_model=engine.default_model,
                    models=[engine.default_model],
                    shared_secret_missing=False,
                    secret_env=env_name,
                    secret_configured=configured,
                    details={
                        "models_url": redact_secret(models_url, secret_val),
                        "fallback_default_model": True,
                    },
                )
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                shared_secret_missing=False,
                secret_env=env_name,
                secret_configured=configured,
                error=redact_secret(str(http_err), secret_val),
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="https" if base.startswith("https://") else "http",
                shared_secret_missing=False,
                secret_env=env_name,
                secret_configured=configured,
                error=redact_secret(str(exc), secret_val),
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
        base = _api_base(engine.endpoint or OPENAI_DEFAULT_ENDPOINT)
        chosen_model = resolve_provider_model_id(
            req.model,
            adapter="openai_image",
            default_model=engine.default_model or "",
        )
        native_openai = _is_native_openai(base, chosen_model)
        env_name, secret_val, configured = _resolve_openai_auth(engine, base)
        if configured is False and not secret_val:
            raise RuntimeError(
                f"Missing {env_name or 'OPENAI_API_KEY'} for openai_image engine {engine.id}"
            )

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

        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        max_refs = resolve_effective_max_refs(
            chosen_model or ("gpt-image-1" if native_openai else ""),
            adapter="openai_image",
        )
        ref_paths = prepare_reference_images(
            req.reference_images or (),
            max_refs=max_refs,
            model=chosen_model,
            adapter="openai_image",
        )

        headers = _auth_headers(secret_val, json_body=True)
        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            if native_openai:
                eff_size = _snap_openai_size(req.width, req.height, chosen_model)
                if ref_paths and not chosen_model.lower().startswith("dall-e-"):
                    edits_url = _v1_url(base, "images/edits")
                    field_key = "image[]" if len(ref_paths) > 1 else "image"
                    file_parts = [
                        (field_key, f"ref_{i}.png", encode_image_png_bytes(rp), "image/png")
                        for i, rp in enumerate(ref_paths)
                    ]
                    fields: dict[str, str] = {
                        "prompt": prompt_text,
                        "size": eff_size,
                        "n": "1",
                    }
                    if chosen_model:
                        fields["model"] = chosen_model
                    body, content_type = _build_multipart_body(fields, file_parts)
                    mp_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
                    mp_headers["Content-Type"] = content_type
                    mp_req = urllib.request.Request(
                        edits_url, data=body, headers=mp_headers, method="POST"
                    )
                    raw_resp = cancellable_request(
                        job,
                        mp_req,
                        timeout=self._request_timeout,
                        transport=self._transport,
                        secrets=(secret_val,),
                    )
                    data = json.loads(raw_resp.decode("utf-8", errors="replace"))
                else:
                    gen_url = _v1_url(base, "images/generations")
                    payload: dict[str, Any] = {
                        "prompt": prompt_text,
                        "size": eff_size,
                        "n": 1,
                    }
                    if chosen_model:
                        payload["model"] = chosen_model
                    if not chosen_model.lower().startswith("gpt-image-"):
                        payload["response_format"] = "b64_json"
                    data = cancellable_json_request(
                        job,
                        "POST",
                        gen_url,
                        headers=headers,
                        payload=payload,
                        timeout=self._request_timeout,
                        transport=self._transport,
                        secrets=(secret_val,),
                    )
            else:
                gen_url = _v1_url(base, "images/generations")
                payload = {
                    "prompt": prompt_text,
                    "size": f"{req.width}x{req.height}",
                    "n": 1,
                    "response_format": "b64_json",
                }
                if chosen_model:
                    payload["model"] = chosen_model
                if req.negative_prompt and req.negative_prompt.strip():
                    payload["negative_prompt"] = req.negative_prompt.strip()
                if req.seed is not None:
                    payload["seed"] = int(req.seed)
                if req.steps and int(req.steps) > 0:
                    payload["num_inference_steps"] = int(req.steps)
                if req.cfg_scale is not None and float(req.cfg_scale) >= 0.0:
                    payload["guidance_scale"] = float(req.cfg_scale)
                if req.sampler and str(req.sampler).strip():
                    payload["sampler"] = str(req.sampler).strip()
                if ref_paths:
                    payload["images"] = [encode_image_data_uri(rp) for rp in ref_paths]
                data = cancellable_json_request(
                    job,
                    "POST",
                    gen_url,
                    headers=headers,
                    payload=payload,
                    timeout=self._request_timeout,
                    transport=self._transport,
                    secrets=(secret_val,),
                )

            raw_img = _extract_openai_image_bytes(
                job,
                data,
                headers=headers,
                timeout=120.0,
                base_url=base,
                transport=self._transport,
                secret_value=secret_val,
            )
            save_cloud_image_bytes(
                raw_img,
                req.out_path,
                req.width,
                req.height,
                crop_center=req.crop_center,
            )
        except RenderCancelledError:
            raise
        except CloudHttpStatusError as http_err:
            raise RuntimeError(
                redact_secret(
                    f"Cloud image generation HTTP {http_err.code}: {http_err.detail[:260]}",
                    secret_val,
                )
            ) from http_err
        except Exception as exc:
            raise RuntimeError(redact_secret(str(exc), secret_val)) from exc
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

        worker_meta = data.get("meta") if isinstance(data, dict) and isinstance(data.get("meta"), dict) else {}
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=chosen_model or "openai_image",
            sampler=req.sampler or "cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={
                "reference_count": len(ref_paths),
                "native_openai": native_openai,
                **{k: v for k, v in worker_meta.items() if k in {"vram_peak_mib", "worker_elapsed_sec", "device", "pipeline"}},
            },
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
        base = _api_base(engine.endpoint or OPENAI_DEFAULT_ENDPOINT)
        chosen_model = resolve_provider_model_id(
            req.model,
            adapter="openai_image",
            default_model=engine.default_model or "",
        )
        native_openai = _is_native_openai(base, chosen_model)
        env_name, secret_val, configured = _resolve_openai_auth(engine, base)
        if configured is False and not secret_val:
            raise RuntimeError(
                f"Missing {env_name or 'OPENAI_API_KEY'} for openai_image engine {engine.id}"
            )

        headers = _auth_headers(secret_val, json_body=True)
        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        max_refs = resolve_effective_max_refs(
            chosen_model or ("gpt-image-1" if native_openai else ""),
            adapter="openai_image",
        )
        extra_refs = prepare_reference_images(
            req.reference_images or (),
            max_refs=max(0, max_refs - 1),
            model=chosen_model,
            adapter="openai_image",
        )

        job = self._tracker.start_job(
            engine_id=engine.id,
            job_id=req.job_id,
            external_cancel_event=req.cancel_event,
        )
        try:
            if native_openai:
                edits_url = _v1_url(base, "images/edits")
                eff_size = _snap_openai_size(req.width, req.height, chosen_model)
                img_field_key = "image[]" if extra_refs else "image"
                file_parts: list[tuple[str, str, bytes, str]] = [
                    (
                        img_field_key,
                        "init.png",
                        encode_image_png_bytes(req.init_image_path),
                        "image/png",
                    )
                ]
                for i, rp in enumerate(extra_refs):
                    file_parts.append(
                        (
                            img_field_key,
                            f"ref_{i}.png",
                            encode_image_png_bytes(rp),
                            "image/png",
                        )
                    )
                if validated_mask is not None:
                    file_parts.append(
                        (
                            "mask",
                            "mask.png",
                            validated_mask.openai_rgba_png_bytes,
                            "image/png",
                        )
                    )
                fields: dict[str, str] = {
                    "prompt": prompt_text,
                    "size": eff_size,
                    "n": "1",
                }
                if chosen_model:
                    fields["model"] = chosen_model
                body, content_type = _build_multipart_body(fields, file_parts)
                mp_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
                mp_headers["Content-Type"] = content_type
                mp_req = urllib.request.Request(
                    edits_url, data=body, headers=mp_headers, method="POST"
                )
                raw_resp = cancellable_request(
                    job,
                    mp_req,
                    timeout=self._request_timeout,
                    transport=self._transport,
                    secrets=(secret_val,),
                )
                data = json.loads(raw_resp.decode("utf-8", errors="replace"))
            else:
                gen_url = _v1_url(base, "images/generations")
                init_uri = encode_image_data_uri(req.init_image_path)
                all_uris = [init_uri, *(encode_image_data_uri(rp) for rp in extra_refs)]
                payload: dict[str, Any] = {
                    "prompt": prompt_text,
                    "size": f"{req.width}x{req.height}",
                    "n": 1,
                    "response_format": "b64_json",
                    "init_image": init_uri,
                    "images": all_uris,
                    "strength": float(req.strength),
                }
                if chosen_model:
                    payload["model"] = chosen_model
                if req.negative_prompt and req.negative_prompt.strip():
                    payload["negative_prompt"] = req.negative_prompt.strip()
                if req.seed is not None:
                    payload["seed"] = int(req.seed)
                if req.steps and int(req.steps) > 0:
                    payload["num_inference_steps"] = int(req.steps)
                if req.cfg_scale is not None and float(req.cfg_scale) >= 0.0:
                    payload["guidance_scale"] = float(req.cfg_scale)
                if req.sampler and str(req.sampler).strip():
                    payload["sampler"] = str(req.sampler).strip()
                if validated_mask is not None:
                    import base64

                    mask_b64 = base64.b64encode(validated_mask.luma_png_bytes).decode("ascii")
                    payload["mask"] = f"data:image/png;base64,{mask_b64}"
                data = cancellable_json_request(
                    job,
                    "POST",
                    gen_url,
                    headers=headers,
                    payload=payload,
                    timeout=self._request_timeout,
                    transport=self._transport,
                    secrets=(secret_val,),
                )

            raw_img = _extract_openai_image_bytes(
                job,
                data,
                headers=headers,
                timeout=120.0,
                base_url=base,
                transport=self._transport,
                secret_value=secret_val,
            )
            save_cloud_image_bytes(
                raw_img,
                req.out_path,
                req.width,
                req.height,
                crop_center=req.crop_center,
            )
        except RenderCancelledError:
            raise
        except CloudHttpStatusError as http_err:
            raise RuntimeError(
                redact_secret(
                    f"Cloud image inpaint HTTP {http_err.code} (endpoint may not support image edits): {http_err.detail[:260]}",
                    secret_val,
                )
            ) from http_err
        except Exception as exc:
            raise RuntimeError(redact_secret(str(exc), secret_val)) from exc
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

        worker_meta = data.get("meta") if isinstance(data, dict) and isinstance(data.get("meta"), dict) else {}
        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=chosen_model or "openai_image",
            sampler=req.sampler or "cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={
                "reference_count": len(extra_refs),
                "native_openai": native_openai,
                **{
                    k: v
                    for k, v in worker_meta.items()
                    if k in {"vram_peak_mib", "worker_elapsed_sec", "device", "pipeline"}
                },
            },
        )

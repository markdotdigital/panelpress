"""OpenAI-compatible Image API adapter for native OpenAI, RunPod pods, vLLM-Omni, and cloud image endpoints."""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, ImageOps

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
)
from panelpress.models import EngineConfig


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


def _auth_headers(engine: EngineConfig, *, json_body: bool = True) -> dict[str, str]:
    headers: dict[str, str] = {}
    if json_body:
        headers["Content-Type"] = "application/json"
    env_name = (engine.api_key_env or engine.secret_env or "").strip()
    if env_name:
        token = os.environ.get(env_name, "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_native_openai(base_url: str, model: str) -> bool:
    base_low = str(base_url or "").lower()
    model_low = str(model or "").strip().lower()
    return "api.openai.com" in base_low or model_low.startswith(("gpt-image-", "dall-e-"))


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
    # gpt-image-* (and default native OpenAI)
    if width > height * 1.15:
        return "1536x1024"
    if height > width * 1.15:
        return "1024x1536"
    return "1024x1024"


def _encode_image_png_bytes(path: Path, max_dim: int = 1280) -> bytes:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize(
                (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def _encode_mask_png_bytes(path: Path, max_dim: int = 1280) -> bytes:
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgba = rgba.resize(
                (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        return buf.getvalue()


def _encode_image_data_uri(path: Path, max_dim: int = 1280) -> str:
    png_bytes = _encode_image_png_bytes(path, max_dim=max_dim)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _http_multipart_json(
    url: str,
    *,
    headers: dict[str, str],
    fields: dict[str, str],
    files: list[tuple[str, str, bytes, str]],
    timeout: float = 240.0,
) -> dict[str, Any]:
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
    body = b"".join(parts)

    req_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
    req_headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _save_decoded_image(
    data: dict[str, Any],
    *,
    out_path: Path,
    width: int,
    height: int,
    headers: dict[str, str],
    timeout: float,
    base_url: str = "",
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> None:
    items = data.get("data")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        raise RuntimeError(f"Image API response missing data[0]: {str(data)[:240]}")
    item0 = items[0]
    raw_bytes: bytes | None = None
    if item0.get("b64_json"):
        raw_bytes = base64.b64decode(str(item0["b64_json"]))
    elif item0.get("url"):
        img_url = str(item0["url"])
        base_host = urllib.parse.urlparse(base_url).netloc.lower() if base_url else ""
        img_host = urllib.parse.urlparse(img_url).netloc.lower()
        dl_headers: dict[str, str] = {}
        if base_host and img_host == base_host:
            dl_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
        img_req = urllib.request.Request(img_url, headers=dl_headers)
        with urllib.request.urlopen(img_req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    if not raw_bytes:
        raise RuntimeError("Image API returned empty image payload")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        iw, ih = rgb.size
        if (iw, ih) != (width, height):
            if ih and abs((iw / ih) - (width / height)) > 0.015:
                rgb = ImageOps.fit(
                    rgb,
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                    centering=crop_center,
                )
            else:
                rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(out_path, format="PNG")


class OpenAIImageAdapter:
    """Open-source cloud / native OpenAI / RunPod Pod / vLLM-Omni image endpoint adapter."""

    adapter_type: ClassVar[str] = "openai_image"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        try:
            base = _api_base(engine.endpoint)
        except ValueError as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                error=str(exc),
            )

        models_url = _v1_url(base, "models")
        headers = _auth_headers(engine, json_body=False)
        discovered: list[str] = []
        try:
            res = _http_json("GET", models_url, headers=headers, timeout=4.0)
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
                protocol="http",
                active_model=engine.default_model or (discovered[0] if discovered else None),
                models=discovered,
                details={"models_url": models_url},
            )
        except urllib.error.HTTPError as http_err:
            code = http_err.code
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            if code in (404, 405) and engine.default_model:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="online",
                    online=True,
                    url=base,
                    protocol="http",
                    active_model=engine.default_model,
                    models=[engine.default_model],
                    details={"models_url": models_url, "fallback_default_model": True},
                )
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                error=f"HTTP {code}: {detail[:200]}",
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                error=str(exc),
            )

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RuntimeError("Render cancelled")

        t0 = time.time()
        base = _api_base(engine.endpoint)
        chosen_model = str(req.model or engine.default_model or "").strip()
        native_openai = _is_native_openai(base, chosen_model)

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
        ref_paths = [
            Path(rp)
            for rp in (req.reference_images or [])[:4]
            if rp and Path(rp).is_file()
        ]

        headers = _auth_headers(engine, json_body=True)
        try:
            if native_openai:
                eff_size = _snap_openai_size(req.width, req.height, chosen_model)
                if ref_paths and not chosen_model.lower().startswith("dall-e-"):
                    edits_url = _v1_url(base, "images/edits")
                    field_key = "image[]" if len(ref_paths) > 1 else "image"
                    file_parts = [
                        (field_key, f"ref_{i}.png", _encode_image_png_bytes(rp), "image/png")
                        for i, rp in enumerate(ref_paths)
                    ]
                    fields: dict[str, str] = {
                        "prompt": prompt_text,
                        "size": eff_size,
                        "n": "1",
                    }
                    if chosen_model:
                        fields["model"] = chosen_model
                    data = _http_multipart_json(
                        edits_url,
                        headers=headers,
                        fields=fields,
                        files=file_parts,
                        timeout=240.0,
                    )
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
                    data = _http_json(
                        "POST", gen_url, headers=headers, payload=payload, timeout=240.0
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
                if ref_paths:
                    payload["images"] = [_encode_image_data_uri(rp) for rp in ref_paths]
                data = _http_json(
                    "POST", gen_url, headers=headers, payload=payload, timeout=240.0
                )
        except urllib.error.HTTPError as http_err:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            raise RuntimeError(
                f"Cloud image generation HTTP {http_err.code}: {detail[:260]}"
            ) from http_err

        _save_decoded_image(
            data,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
            headers=headers,
            timeout=120.0,
            base_url=base,
            crop_center=req.crop_center,
        )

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
            model=chosen_model or "openai_image",
            sampler="cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"reference_count": len(ref_paths), "native_openai": native_openai},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RuntimeError("Render cancelled")

        t0 = time.time()
        base = _api_base(engine.endpoint)
        chosen_model = str(req.model or engine.default_model or "").strip()
        native_openai = _is_native_openai(base, chosen_model)
        headers = _auth_headers(engine, json_body=True)
        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())

        try:
            if native_openai:
                edits_url = _v1_url(base, "images/edits")
                eff_size = _snap_openai_size(req.width, req.height, chosen_model)
                file_parts: list[tuple[str, str, bytes, str]] = [
                    ("image", "init.png", _encode_image_png_bytes(req.init_image_path), "image/png")
                ]
                if req.is_masked and req.mask_path is not None and req.mask_path.is_file():
                    file_parts.append(
                        ("mask", "mask.png", _encode_mask_png_bytes(req.mask_path), "image/png")
                    )
                fields: dict[str, str] = {
                    "prompt": prompt_text,
                    "size": eff_size,
                    "n": "1",
                }
                if chosen_model:
                    fields["model"] = chosen_model
                data = _http_multipart_json(
                    edits_url,
                    headers=headers,
                    fields=fields,
                    files=file_parts,
                    timeout=240.0,
                )
            else:
                gen_url = _v1_url(base, "images/generations")
                init_uri = _encode_image_data_uri(req.init_image_path)
                payload: dict[str, Any] = {
                    "prompt": prompt_text,
                    "size": f"{req.width}x{req.height}",
                    "n": 1,
                    "response_format": "b64_json",
                    "init_image": init_uri,
                    "images": [init_uri],
                    "strength": float(req.strength),
                }
                if chosen_model:
                    payload["model"] = chosen_model
                if req.negative_prompt and req.negative_prompt.strip():
                    payload["negative_prompt"] = req.negative_prompt.strip()
                if req.seed is not None:
                    payload["seed"] = int(req.seed)
                if req.is_masked and req.mask_path is not None and req.mask_path.is_file():
                    payload["mask"] = _encode_image_data_uri(req.mask_path)
                data = _http_json(
                    "POST", gen_url, headers=headers, payload=payload, timeout=240.0
                )
        except urllib.error.HTTPError as http_err:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            raise RuntimeError(
                f"Cloud image inpaint HTTP {http_err.code} (endpoint may not support image edits): {detail[:260]}"
            ) from http_err

        _save_decoded_image(
            data,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
            headers=headers,
            timeout=120.0,
            base_url=base,
            crop_center=req.crop_center,
        )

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
            model=chosen_model or "openai_image",
            sampler="cloud",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
        )

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        del engine_id, job_id
        return 0

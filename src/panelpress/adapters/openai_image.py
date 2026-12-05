"""OpenAI-compatible Image API adapter for RunPod pods, vLLM/Diffusers proxies, and cloud image endpoints."""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image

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


def _encode_image_data_uri(path: Path, max_dim: int = 1280) -> str:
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
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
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


def _save_decoded_image(
    data: dict[str, Any],
    *,
    out_path: Path,
    width: int,
    height: int,
    headers: dict[str, str],
    timeout: float,
) -> None:
    items = data.get("data")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        raise RuntimeError(f"Image API response missing data[0]: {str(data)[:240]}")
    item0 = items[0]
    raw_bytes: bytes | None = None
    if item0.get("b64_json"):
        raw_bytes = base64.b64decode(str(item0["b64_json"]))
    elif item0.get("url"):
        img_req = urllib.request.Request(
            str(item0["url"]),
            headers={k: v for k, v in headers.items() if k.lower() != "content-type"},
        )
        with urllib.request.urlopen(img_req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    if not raw_bytes:
        raise RuntimeError("Image API returned empty image payload")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(out_path, format="PNG")


class OpenAIImageAdapter:
    """Open-source cloud / RunPod / vLLM-Omni OpenAI-compatible image endpoint adapter."""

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
        t0 = time.time()
        base = _api_base(engine.endpoint)
        gen_url = _v1_url(base, "images/generations")
        headers = _auth_headers(engine, json_body=True)
        chosen_model = str(req.model or engine.default_model or "").strip()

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
            "prompt": req.prompt or ", ".join(c for c in req.chunks if c and c.strip()),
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

        encoded_refs = [
            _encode_image_data_uri(Path(rp))
            for rp in (req.reference_images or [])[:4]
            if rp and Path(rp).is_file()
        ]
        if encoded_refs:
            payload["images"] = encoded_refs

        try:
            data = _http_json("POST", gen_url, headers=headers, payload=payload, timeout=240.0)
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
            metadata={"reference_count": len(encoded_refs)},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        base = _api_base(engine.endpoint)
        gen_url = _v1_url(base, "images/generations")
        headers = _auth_headers(engine, json_body=True)
        chosen_model = str(req.model or engine.default_model or "").strip()

        init_uri = _encode_image_data_uri(req.init_image_path)
        payload: dict[str, Any] = {
            "prompt": req.prompt or ", ".join(c for c in req.chunks if c and c.strip()),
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

        try:
            data = _http_json("POST", gen_url, headers=headers, payload=payload, timeout=240.0)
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

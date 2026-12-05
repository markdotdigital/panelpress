"""Clean-room RunPod Serverless adapter supporting Public Hub models and custom Serverless endpoints."""

from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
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

RUNPOD_PUBLIC_HUB_URL = "https://api.runpod.ai/v2"
RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
RUNPOD_PUBLIC_IMAGE_MODELS: tuple[str, ...] = (
    "qwen-image-t2i",
    "qwen-image-edit",
    "black-forest-labs-flux-1-kontext-dev",
    "black-forest-labs-flux-1-dev",
    "black-forest-labs-flux-1-schnell",
)

_ACTION_SUFFIX_RE = re.compile(r"/(?:run|runsync|health|status)$", re.IGNORECASE)
_V2_ENDPOINT_RE = re.compile(r"^(.*?/v2)/([^/]+)$")
_V2_HUB_RE = re.compile(r"^(.*?/v2)$")


def _parse_runpod_endpoint(endpoint: str | None) -> tuple[str, str | None]:
    """
    Parse a RunPod Serverless endpoint into `(base_url, endpoint_id)`.

    Returns:
    - `(cleaned_base, None)` when the URL ends at `/v2` (public hub mode)
    - `(v2_base, "<segment>")` when the URL targets `/v2/<endpoint-or-slug>`
    - `(cleaned_base, "__raw__")` when the URL is a full custom endpoint without `/v2`
    """
    raw = str(endpoint or "").strip().rstrip("/")
    if not raw:
        raise ValueError("runpod_serverless engine requires a non-empty endpoint URL")

    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid RunPod endpoint URL: {endpoint!r}")

    path = parsed.path.rstrip("/")
    while path and _ACTION_SUFFIX_RE.search(path):
        path = _ACTION_SUFFIX_RE.sub("", path).rstrip("/")

    origin = f"{parsed.scheme}://{parsed.netloc}"
    cleaned_base = f"{origin}{path}" if path else origin

    if _V2_HUB_RE.fullmatch(path):
        return cleaned_base, None

    match = _V2_ENDPOINT_RE.fullmatch(path)
    if match:
        v2_prefix, segment = match.group(1), match.group(2)
        return f"{origin}{v2_prefix}", segment

    return cleaned_base, "__raw__"


def _resolve_api_key(engine: EngineConfig) -> tuple[str, str]:
    """Return `(env_var_name, token_value)` without ever raising or leaking the secret."""
    env_name = (engine.api_key_env or engine.secret_env or "RUNPOD_API_KEY").strip() or "RUNPOD_API_KEY"
    return env_name, os.environ.get(env_name, "").strip()


def _encode_image_data_uri(path: Path, max_dim: int = 1280) -> str:
    """Encode an image path as a bounded RGB PNG base64 data URI."""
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
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Perform a JSON HTTP request via urllib and require a JSON object response."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _extract_image_bytes(output: Any, *, timeout: float = 120.0) -> bytes:
    """
    Extract raw image bytes from a RunPod job `output` payload (URL, data URI, raw base64,
    dict keys, or image list). External image URLs are fetched without auth headers.
    """
    if isinstance(output, str):
        val = output.strip()
        if not val:
            raise RuntimeError("RunPod output string is empty")
        if val.startswith(("http://", "https://")):
            img_req = urllib.request.Request(val, method="GET")
            with urllib.request.urlopen(img_req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            if not raw_bytes:
                raise RuntimeError("RunPod output URL returned empty image body")
            return raw_bytes
        if val.startswith("data:image/"):
            if "base64," not in val:
                raise RuntimeError("RunPod data URI is missing base64 marker")
            val = val.split("base64,", 1)[1].strip()
        try:
            decoded = base64.b64decode(val, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"Invalid base64 image payload from RunPod: {exc}") from exc
        if not decoded:
            raise RuntimeError("RunPod base64 payload decoded to empty bytes")
        return decoded

    if isinstance(output, list):
        for item in output:
            if item:
                return _extract_image_bytes(item, timeout=timeout)
        raise RuntimeError("RunPod output list contains no image payload")

    if isinstance(output, dict):
        for key in ("result", "image_url", "url", "image", "b64_json"):
            candidate = output.get(key)
            if candidate:
                return _extract_image_bytes(candidate, timeout=timeout)
        images = output.get("images")
        if isinstance(images, list) and images:
            return _extract_image_bytes(images[0], timeout=timeout)
        raise RuntimeError(f"RunPod output dict missing image payload: {str(output)[:240]}")

    raise RuntimeError(f"RunPod job returned unsupported output type: {type(output).__name__}")


def _save_image_bytes(
    raw_bytes: bytes,
    *,
    out_path: Path,
    width: int,
    height: int,
) -> None:
    """Decode raw image bytes and save as exact `(width, height)` RGB PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        rgb.save(out_path, format="PNG")


class RunPodServerlessAdapter:
    """Adapter for RunPod Serverless Public Hub endpoints and custom Serverless worker endpoints."""

    adapter_type: ClassVar[str] = "runpod_serverless"

    @staticmethod
    def _is_custom_endpoint(endpoint_id: str | None) -> bool:
        return endpoint_id == "__raw__" or (
            endpoint_id is not None and endpoint_id not in RUNPOD_PUBLIC_IMAGE_MODELS
        )

    @staticmethod
    def _build_headers(token: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        try:
            base, endpoint_id = _parse_runpod_endpoint(engine.endpoint)
        except ValueError as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=engine.endpoint,
                error=str(exc),
            )

        env_name, token = _resolve_api_key(engine)
        if not token:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=base,
                protocol="http",
                error=f"Missing {env_name} environment variable",
            )

        headers = self._build_headers(token)
        if self._is_custom_endpoint(endpoint_id):
            dispatch_base = base if endpoint_id == "__raw__" else f"{base}/{endpoint_id}"
            health_url = f"{dispatch_base}/health"
            try:
                parsed = _http_json("GET", health_url, headers=headers, timeout=5.0)
                active = (
                    engine.default_model
                    or (endpoint_id if endpoint_id and endpoint_id != "__raw__" else "runpod-custom")
                )
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="online",
                    online=True,
                    url=engine.endpoint,
                    protocol="http",
                    active_model=active,
                    models=[active],
                    details={"mode": "custom_endpoint", "health": parsed},
                )
            except urllib.error.HTTPError as http_err:
                detail = http_err.read().decode("utf-8", errors="replace").strip()
                http_err.close()
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="offline",
                    online=False,
                    url=engine.endpoint,
                    protocol="http",
                    error=f"RunPod health HTTP {http_err.code}: {detail[:200]}",
                )
            except Exception as exc:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="offline",
                    online=False,
                    url=engine.endpoint,
                    protocol="http",
                    error=str(exc),
                )

        # Public hub or pinned public model slug: verify API key at zero credit cost via GraphQL.
        try:
            gql = _http_json(
                "POST",
                RUNPOD_GRAPHQL_URL,
                headers=headers,
                payload={"query": "{ myself { id } }"},
                timeout=5.0,
            )
            myself = (gql.get("data") or {}).get("myself") if isinstance(gql.get("data"), dict) else None
            account_id = myself.get("id") if isinstance(myself, dict) else None
            if gql.get("errors") or not account_id:
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="offline",
                    online=False,
                    url=engine.endpoint,
                    protocol="http",
                    error="RunPod API key rejected by RunPod GraphQL",
                )

            models: list[str] = []
            for candidate in (engine.default_model, endpoint_id, *RUNPOD_PUBLIC_IMAGE_MODELS):
                clean = str(candidate or "").strip()
                if clean and clean not in models:
                    models.append(clean)
            active = str(engine.default_model or endpoint_id or RUNPOD_PUBLIC_IMAGE_MODELS[0]).strip()
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                url=engine.endpoint,
                protocol="http",
                active_model=active,
                models=models,
                details={"mode": "public_hub", "account_verified": True},
            )
        except urllib.error.HTTPError as http_err:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=engine.endpoint,
                protocol="http",
                error=f"RunPod GraphQL HTTP {http_err.code}: {detail[:200]}",
            )
        except Exception as exc:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="offline",
                online=False,
                url=engine.endpoint,
                protocol="http",
                error=str(exc),
            )

    def _resolve_dispatch(
        self,
        engine: EngineConfig,
        req_model: str | None,
        *,
        has_references: bool,
    ) -> tuple[str, str, bool]:
        base, endpoint_id = _parse_runpod_endpoint(engine.endpoint)
        if self._is_custom_endpoint(endpoint_id):
            dispatch_base = base if endpoint_id == "__raw__" else f"{base}/{endpoint_id}"
            effective_model = (
                str(req_model or engine.default_model or "").strip()
                or (endpoint_id if endpoint_id and endpoint_id != "__raw__" else "runpod-custom")
            )
            return dispatch_base, effective_model, False

        slug = str(req_model or engine.default_model or endpoint_id or "qwen-image-t2i").strip()
        if has_references and slug == "qwen-image-t2i":
            slug = "qwen-image-edit"
        dispatch_base = f"{base}/{slug}"
        is_public_endpoint = slug in RUNPOD_PUBLIC_IMAGE_MODELS
        return dispatch_base, slug, is_public_endpoint

    def _cancel_remote_job(
        self,
        dispatch_base: str,
        job_id: str,
        headers: dict[str, str],
    ) -> None:
        try:
            _http_json(
                "POST",
                f"{dispatch_base}/cancel/{job_id}",
                headers=headers,
                payload={},
                timeout=5.0,
            )
        except Exception:
            pass

    def _run_job(
        self,
        dispatch_base: str,
        inp: dict[str, Any],
        headers: dict[str, str],
        *,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
        poll_interval: float = 1.5,
        timeout_total: float = 300.0,
    ) -> dict[str, Any]:
        if req.cancel_event is not None and req.cancel_event.is_set():
            raise RuntimeError("Render cancelled")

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

        runsync_url = f"{dispatch_base}/runsync"
        try:
            data = _http_json(
                "POST",
                runsync_url,
                headers=headers,
                payload={"input": inp},
                timeout=120.0,
            )
        except urllib.error.HTTPError as http_err:
            detail = http_err.read().decode("utf-8", errors="replace").strip()
            http_err.close()
            raise RuntimeError(f"RunPod HTTP {http_err.code}: {detail[:260]}") from http_err

        status = str(data.get("status") or "").upper()
        if status == "COMPLETED" or (not status and data.get("output") is not None):
            return data
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"RunPod job {status}: {data.get('error') or str(data)[:240]}")

        job_id = str(data.get("id") or "").strip()
        if status in ("IN_QUEUE", "IN_PROGRESS") and job_id:
            status_url = f"{dispatch_base}/status/{job_id}"
            deadline = time.time() + timeout_total
            pct = 25
            while True:
                if req.cancel_event is not None and req.cancel_event.is_set():
                    self._cancel_remote_job(dispatch_base, job_id, headers)
                    raise RuntimeError("Render cancelled")
                if time.time() >= deadline:
                    self._cancel_remote_job(dispatch_base, job_id, headers)
                    raise RuntimeError(
                        f"RunPod job {job_id} timed out after {int(timeout_total)}s"
                    )

                # Wait in short slices so cancel_event aborts promptly.
                slice_end = time.time() + poll_interval
                while time.time() < slice_end:
                    if req.cancel_event is not None and req.cancel_event.is_set():
                        self._cancel_remote_job(dispatch_base, job_id, headers)
                        raise RuntimeError("Render cancelled")
                    time.sleep(min(0.2, max(0.0, slice_end - time.time())))

                try:
                    data = _http_json("GET", status_url, headers=headers, timeout=30.0)
                except urllib.error.HTTPError as http_err:
                    detail = http_err.read().decode("utf-8", errors="replace").strip()
                    http_err.close()
                    raise RuntimeError(
                        f"RunPod status HTTP {http_err.code}: {detail[:260]}"
                    ) from http_err

                status = str(data.get("status") or "").upper()
                if status == "COMPLETED" or (not status and data.get("output") is not None):
                    return data
                if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                    raise RuntimeError(
                        f"RunPod job {status}: {data.get('error') or str(data)[:240]}"
                    )
                pct = min(85, pct + 10)
                if emit_event is not None:
                    emit_event(
                        "render.signpost",
                        {
                            "job_id": req.job_id,
                            "slot_id": req.slot_id,
                            "panel_id": req.panel_id,
                            "page_number": req.page_number,
                            "step": max(1, int(round(req.steps * (pct / 100.0)))),
                            "total_steps": req.steps,
                            "pct": pct,
                            "stage": status.lower() or "in_progress",
                        },
                    )

        raise RuntimeError(f"RunPod job did not complete (status={status or 'unknown'}): {str(data)[:240]}")

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        env_name, token = _resolve_api_key(engine)
        if not token:
            raise RuntimeError(f"Missing {env_name} environment variable for RunPod Serverless")

        encoded_refs = [
            _encode_image_data_uri(Path(rp))
            for rp in (req.reference_images or [])[:4]
            if rp and Path(rp).is_file()
        ]
        dispatch_base, effective_model, is_public = self._resolve_dispatch(
            engine,
            req.model,
            has_references=bool(encoded_refs),
        )
        headers = self._build_headers(token)

        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        inp: dict[str, Any] = {
            "prompt": prompt_text,
            "size": f"{req.width}*{req.height}",
            "output_format": "png",
        }
        if req.negative_prompt and req.negative_prompt.strip():
            inp["negative_prompt"] = req.negative_prompt.strip()
        if req.seed is not None:
            inp["seed"] = int(req.seed)
        if encoded_refs:
            inp["image"] = encoded_refs[0]
            if len(encoded_refs) > 1:
                inp["images"] = encoded_refs
        if not is_public:
            inp["width"] = int(req.width)
            inp["height"] = int(req.height)
            inp["steps"] = int(req.steps)
            inp["cfg_scale"] = float(req.cfg_scale)

        data = self._run_job(
            dispatch_base,
            inp,
            headers,
            req=req,
            emit_event=emit_event,
        )
        raw_bytes = _extract_image_bytes(data.get("output"), timeout=120.0)
        _save_image_bytes(
            raw_bytes,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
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
            model=effective_model or "runpod_serverless",
            sampler="runpod",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={
                "reference_count": len(encoded_refs),
                "routed_model": effective_model,
                "runpod_job_id": data.get("id"),
            },
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        env_name, token = _resolve_api_key(engine)
        if not token:
            raise RuntimeError(f"Missing {env_name} environment variable for RunPod Serverless")

        init_uri = _encode_image_data_uri(req.init_image_path)
        dispatch_base, effective_model, is_public = self._resolve_dispatch(
            engine,
            req.model,
            has_references=True,
        )
        headers = self._build_headers(token)

        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        inp: dict[str, Any] = {
            "prompt": prompt_text,
            "size": f"{req.width}*{req.height}",
            "output_format": "png",
            "image": init_uri,
        }
        if req.negative_prompt and req.negative_prompt.strip():
            inp["negative_prompt"] = req.negative_prompt.strip()
        if req.seed is not None:
            inp["seed"] = int(req.seed)
        if req.is_masked and req.mask_path is not None and req.mask_path.is_file():
            inp["mask"] = _encode_image_data_uri(req.mask_path)
        if not is_public:
            inp["width"] = int(req.width)
            inp["height"] = int(req.height)
            inp["steps"] = int(req.steps)
            inp["cfg_scale"] = float(req.cfg_scale)
            inp["strength"] = float(req.strength)

        data = self._run_job(
            dispatch_base,
            inp,
            headers,
            req=req,
            emit_event=emit_event,
        )
        raw_bytes = _extract_image_bytes(data.get("output"), timeout=120.0)
        _save_image_bytes(
            raw_bytes,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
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
            model=effective_model or "runpod_serverless",
            sampler="runpod",
            steps=req.steps,
            cfg_scale=req.cfg_scale,
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={
                "reference_count": 1,
                "routed_model": effective_model,
                "runpod_job_id": data.get("id"),
            },
        )

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        del engine_id, job_id
        return 0

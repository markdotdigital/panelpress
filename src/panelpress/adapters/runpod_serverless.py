"""Clean-room RunPod Serverless adapter supporting Public Hub models, custom Serverless workers, and Pod lifecycle hooks."""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
from panelpress.adapters.cloud_image import (
    composite_masked_inpaint_bytes,
    validate_and_load_inpaint_mask,
)
from panelpress.models import EngineConfig

RUNPOD_PUBLIC_HUB_URL = "https://api.runpod.ai/v2"
RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
RUNPOD_PUBLIC_IMAGE_MODELS: tuple[str, ...] = (
    "qwen-image-t2i",
    "qwen-image-edit-2511",
    "qwen-image-edit",
    "black-forest-labs-flux-1-kontext-dev",
    "black-forest-labs-flux-1-dev",
    "black-forest-labs-flux-1-schnell",
)

_QWEN_EDIT_2511_SIZES: tuple[tuple[int, int], ...] = (
    (1536, 1080),
    (1280, 1024),
    (1024, 1024),
    (1024, 1280),
    (1280, 1536),
)

_ACTION_SUFFIX_RE = re.compile(r"/(?:run|runsync|health|status)$", re.IGNORECASE)
_V2_ENDPOINT_RE = re.compile(r"^(.*?/v2)/([^/]+)$")
_V2_HUB_RE = re.compile(r"^(.*?/v2)$")


def _snap_qwen_edit_2511_size(width: int, height: int) -> str:
    """Select the supported `qwen-image-edit-2511` resolution closest in aspect ratio."""
    target_ratio = max(1, int(width)) / float(max(1, int(height)))
    best_w, best_h = max(
        _QWEN_EDIT_2511_SIZES,
        key=lambda wh: (-abs(math.log((wh[0] / float(wh[1])) / target_ratio)), wh[0] * wh[1]),
    )
    return f"{best_w}*{best_h}"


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
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> None:
    """Decode raw image bytes and save as exact `(width, height)` RGB PNG without stretching."""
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


class RunPodServerlessAdapter:
    """Adapter for RunPod Serverless Public Hub endpoints, custom workers, and optional GPU Pods."""

    adapter_type: ClassVar[str] = "runpod_serverless"

    def __init__(self) -> None:
        self._active_lock = threading.Lock()
        self._active_cancels: dict[str, set[threading.Event]] = {}
        self._active_jobs: dict[str, set[tuple[str, str, str]]] = {}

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

    def bring_up_pod(self, engine: EngineConfig) -> dict[str, Any]:
        """Resume an optional RunPod GPU Pod (`extra.runpod_pod_id`) when a lease starts."""
        pod_id = str((engine.extra or {}).get("runpod_pod_id") or "").strip()
        if not pod_id:
            return {"mode": "serverless_zero_idle", "action": "none"}

        env_name, token = _resolve_api_key(engine)
        if not token:
            raise RuntimeError(f"Missing {env_name} environment variable for RunPod Pod lifecycle")

        raw_gpus = (engine.extra or {}).get("runpod_gpu_count")
        gpu_count = max(1, int(raw_gpus)) if raw_gpus is not None else 1
        headers = self._build_headers(token)
        gql = _http_json(
            "POST",
            RUNPOD_GRAPHQL_URL,
            headers=headers,
            payload={
                "query": "mutation ($input: PodResumeInput!) { podResume(input: $input) { id desiredStatus } }",
                "variables": {"input": {"podId": pod_id, "gpuCount": gpu_count}},
            },
            timeout=15.0,
        )
        if gql.get("errors"):
            raise RuntimeError(f"RunPod podResume error: {str(gql['errors'])[:240]}")
        res = (gql.get("data") or {}).get("podResume") if isinstance(gql.get("data"), dict) else None
        return {"mode": "runpod_pod", "action": "podResume", "pod_id": pod_id, "result": res}

    def bring_down_pod(self, engine: EngineConfig, *, terminate: bool = False) -> dict[str, Any]:
        """Stop or terminate an optional RunPod GPU Pod (`extra.runpod_pod_id`) when a lease ends."""
        pod_id = str((engine.extra or {}).get("runpod_pod_id") or "").strip()
        if not pod_id:
            return {"mode": "serverless_zero_idle", "action": "none"}

        env_name, token = _resolve_api_key(engine)
        if not token:
            raise RuntimeError(f"Missing {env_name} environment variable for RunPod Pod lifecycle")

        do_terminate = bool(terminate or (engine.extra or {}).get("runpod_terminate_on_revoke"))
        headers = self._build_headers(token)
        if do_terminate:
            query = "mutation ($input: PodTerminateInput!) { podTerminate(input: $input) }"
            action = "podTerminate"
        else:
            query = "mutation ($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }"
            action = "podStop"

        gql = _http_json(
            "POST",
            RUNPOD_GRAPHQL_URL,
            headers=headers,
            payload={"query": query, "variables": {"input": {"podId": pod_id}}},
            timeout=15.0,
        )
        if gql.get("errors"):
            raise RuntimeError(f"RunPod {action} error: {str(gql['errors'])[:240]}")
        res = (gql.get("data") or {}).get(action) if isinstance(gql.get("data"), dict) else None
        return {"mode": "runpod_pod", "action": action, "pod_id": pod_id, "result": res}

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
            slug = "qwen-image-edit-2511"
        dispatch_base = f"{base}/{slug}"
        is_public_endpoint = slug in RUNPOD_PUBLIC_IMAGE_MODELS
        return dispatch_base, slug, is_public_endpoint

    def _build_input_payload(
        self,
        *,
        prompt_text: str,
        req: AdapterRenderRequest,
        effective_model: str,
        is_public: bool,
        refs: list[str],
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        is_edit_2511 = effective_model == "qwen-image-edit-2511"
        size_val = (
            _snap_qwen_edit_2511_size(req.width, req.height)
            if is_edit_2511
            else f"{req.width}*{req.height}"
        )
        inp: dict[str, Any] = {
            "prompt": prompt_text,
            "size": size_val,
            "output_format": "png",
        }
        if req.negative_prompt and req.negative_prompt.strip():
            inp["negative_prompt"] = req.negative_prompt.strip()
        if req.seed is not None:
            inp["seed"] = int(req.seed)
        if refs:
            if is_edit_2511:
                inp["images"] = refs
            else:
                inp["image"] = refs[0]
                if len(refs) > 1:
                    inp["images"] = refs
        if not is_public:
            inp["width"] = int(req.width)
            inp["height"] = int(req.height)
            inp["steps"] = int(req.steps)
            inp["cfg_scale"] = float(req.cfg_scale)
        if extra_fields:
            inp.update(extra_fields)
        return inp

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
        engine_id: str,
        dispatch_base: str,
        inp: dict[str, Any],
        token: str,
        *,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
        poll_interval: float = 1.5,
        timeout_total: float = 300.0,
    ) -> dict[str, Any]:
        eff_cancel = threading.Event()
        if req.cancel_event is not None and req.cancel_event.is_set():
            eff_cancel.set()

        def _is_cancelled() -> bool:
            return eff_cancel.is_set() or (
                req.cancel_event is not None and req.cancel_event.is_set()
            )

        headers = self._build_headers(token)
        registered_job: tuple[str, str, str] | None = None

        with self._active_lock:
            self._active_cancels.setdefault(engine_id, set()).add(eff_cancel)

        try:
            if _is_cancelled():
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
                registered_job = (dispatch_base, job_id, token)
                with self._active_lock:
                    self._active_jobs.setdefault(engine_id, set()).add(registered_job)

                status_url = f"{dispatch_base}/status/{job_id}"
                deadline = time.time() + timeout_total
                pct = 25
                while True:
                    if _is_cancelled():
                        self._cancel_remote_job(dispatch_base, job_id, headers)
                        raise RuntimeError("Render cancelled")
                    if time.time() >= deadline:
                        self._cancel_remote_job(dispatch_base, job_id, headers)
                        raise RuntimeError(
                            f"RunPod job {job_id} timed out after {int(timeout_total)}s"
                        )

                    # Wait in short slices so cancel_event or approval revocation aborts immediately.
                    slice_end = time.time() + poll_interval
                    while time.time() < slice_end:
                        if _is_cancelled():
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

            raise RuntimeError(
                f"RunPod job did not complete (status={status or 'unknown'}): {str(data)[:240]}"
            )
        finally:
            with self._active_lock:
                cset = self._active_cancels.get(engine_id)
                if cset is not None:
                    cset.discard(eff_cancel)
                if registered_job is not None:
                    jset = self._active_jobs.get(engine_id)
                    if jset is not None:
                        jset.discard(registered_job)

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
        prompt_text = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        inp = self._build_input_payload(
            prompt_text=prompt_text,
            req=req,
            effective_model=effective_model,
            is_public=is_public,
            refs=encoded_refs,
        )

        data = self._run_job(
            engine.id,
            dispatch_base,
            inp,
            token,
            req=req,
            emit_event=emit_event,
        )
        raw_bytes = _extract_image_bytes(data.get("output"), timeout=120.0)
        _save_image_bytes(
            raw_bytes,
            out_path=req.out_path,
            width=req.width,
            height=req.height,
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
        # Directive 5: validate mask BEFORE resolving auth or issuing remote calls.
        validated_mask = validate_and_load_inpaint_mask(
            req.mask_path,
            req.init_image_path,
            is_masked=req.is_masked,
            auto_align=req.auto_align,
        )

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
        base_prompt = req.prompt or ", ".join(c for c in req.chunks if c and c.strip())
        if is_public and validated_mask is not None and effective_model == "qwen-image-edit-2511":
            prompt_text = (
                f"Edit only the target region while matching the exact original linework, tone, and lighting everywhere else: {base_prompt}"
            )
        else:
            prompt_text = base_prompt
        extra: dict[str, Any] = {}
        if validated_mask is not None and req.mask_path is not None and req.mask_path.is_file():
            extra["mask"] = validated_mask.luma_data_uri
        if not is_public:
            extra["strength"] = float(req.strength)

        inp = self._build_input_payload(
            prompt_text=prompt_text,
            req=req,
            effective_model=effective_model,
            is_public=is_public,
            refs=[init_uri],
            extra_fields=extra,
        )

        data = self._run_job(
            engine.id,
            dispatch_base,
            inp,
            token,
            req=req,
            emit_event=emit_event,
        )
        raw_bytes = _extract_image_bytes(data.get("output"), timeout=120.0)
        if validated_mask is not None:
            composite_masked_inpaint_bytes(
                init_image_path=req.init_image_path,
                edited_raw=raw_bytes,
                mask_luma_png_bytes=validated_mask.luma_png_bytes,
                out_path=req.out_path,
                width=req.width,
                height=req.height,
                crop_center=req.crop_center,
            )
        else:
            _save_image_bytes(
                raw_bytes,
                out_path=req.out_path,
                width=req.width,
                height=req.height,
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
        with self._active_lock:
            cancels = list(self._active_cancels.get(engine_id) or ())
            jobs = list(self._active_jobs.get(engine_id) or ())

        for ev in cancels:
            ev.set()

        cancelled_remote = 0
        for dispatch_base, remote_job_id, token in jobs:
            if job_id is not None and remote_job_id != job_id:
                continue
            self._cancel_remote_job(dispatch_base, remote_job_id, self._build_headers(token))
            cancelled_remote += 1

        return max(len(cancels), cancelled_remote)

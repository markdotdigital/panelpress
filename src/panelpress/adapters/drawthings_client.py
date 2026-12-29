"""
Dual-protocol Draw Things Client, Tailscale Peer Discovery, 5-Family Knob Guards,
Prompt Compiler, Per-Engine GPU Mutex/Cooldowns, and `DrawThingsGrpcAdapter`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import http.client
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
    ImageEngineAdapter,
    extract_mask_luma,
)
from panelpress.adapters.drawthings_grpc import (
    SAMPLER_NAME_LIST,
    DrawThingsGrpcUnavailableError,
    cancel_active_grpc_streams_for_host,
    discover_drawthings_grpc_endpoint,
    encode_mask_to_ccv_tensor,
    generate_on_drawthings_grpc,
    get_still_image_models,
    is_video_model_spec,
    normalize_engine_key,
    prepare_kontext_reference_images,
)
from panelpress.models import UNIVERSAL_NEGATIVE, CastMember, EngineConfig

DEFAULT_PORTS = (7859, 7860)

TAILSCALE_UNIX_SOCKETS = (
    "/var/run/tailscale/tailscaled.sock",
    "/run/tailscale/tailscaled.sock",
)
TAILSCALE_CLI_CANDIDATES = (
    "tailscale",
    "/usr/local/sbin/tailscale",
    "/usr/local/bin/tailscale",
    "/opt/homebrew/bin/tailscale",
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
)
_TS_STATUS_LOCK = threading.Lock()
_TS_STATUS_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


# ---------------------------------------------------------------------------
# Tailscale LocalAPI / CLI Peer Discovery (zero raw 100.x.y.z IPs)
# ---------------------------------------------------------------------------


def _is_private_lan_ipv4(ip: str) -> bool:
    parts = ip.strip().split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        return False
    nums = [int(p) for p in parts]
    if any(n < 0 or n > 255 for n in nums):
        return False
    if nums[0] == 10:
        return True
    if nums[0] == 192 and nums[1] == 168:
        return True
    if nums[0] == 172 and 16 <= nums[1] <= 31:
        return True
    return False


def _query_tailscaled_unix_socket(sock_path: str, timeout: float = 1.5) -> dict[str, Any] | None:
    if not hasattr(socket, "AF_UNIX") or not os.path.exists(sock_path):
        return None

    class _UnixHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(self.timeout)
            self.sock.connect(sock_path)

    conn = _UnixHTTPConnection("local-tailscaled.sock", timeout=timeout)
    try:
        conn.request("GET", "/localapi/v0/status", headers={"Host": "local-tailscaled.sock"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status == 200 and raw:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                return parsed
    except Exception:
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return None


def _is_mullvad_peer(peer: dict[str, Any]) -> bool:
    dns_low = str(peer.get("DNSName") or "").strip().rstrip(".").lower()
    if dns_low.endswith(".mullvad.ts.net"):
        return True
    tags = peer.get("Tags")
    if isinstance(tags, list) and any("mullvad-exit-node" in str(t).lower() for t in tags):
        return True
    return False


def _prune_tailscale_status(status: dict[str, Any]) -> dict[str, Any]:
    """Strip `.mullvad.ts.net` and `mullvad-exit-node` peers so cached status stays small."""
    raw_peers = status.get("Peer")
    if not isinstance(raw_peers, dict):
        return status
    pruned_peers = {
        k: v
        for k, v in raw_peers.items()
        if isinstance(v, dict) and not _is_mullvad_peer(v)
    }
    if len(pruned_peers) == len(raw_peers):
        return status
    slim = dict(status)
    slim["Peer"] = pruned_peers
    return slim


def _extract_ipv4_from_endpoint(addr: object) -> str | None:
    s = str(addr or "").strip()
    if not s or s.startswith("["):
        return None
    ip = s.rsplit(":", 1)[0].strip() if ":" in s else s
    return ip if _is_private_lan_ipv4(ip) else None


def load_tailscale_status_json(
    timeout: float = 2.0, cache_ttl: float = 10.0
) -> dict[str, Any] | None:
    """
    Load live Tailscale peer status JSON via `tailscaled.sock` LocalAPI or `tailscale status --json`.
    """
    now = time.monotonic()
    with _TS_STATUS_LOCK:
        cached_ts = float(_TS_STATUS_CACHE.get("ts") or 0.0)
        cached_data = _TS_STATUS_CACHE.get("data")
        if cache_ttl > 0 and isinstance(cached_data, dict) and (now - cached_ts) < cache_ttl:
            return cached_data

    for sock_path in TAILSCALE_UNIX_SOCKETS:
        status = _query_tailscaled_unix_socket(sock_path, timeout=min(timeout, 1.5))
        if isinstance(status, dict):
            pruned = _prune_tailscale_status(status)
            with _TS_STATUS_LOCK:
                _TS_STATUS_CACHE["ts"] = time.monotonic()
                _TS_STATUS_CACHE["data"] = pruned
            return pruned

    for cli in TAILSCALE_CLI_CANDIDATES:
        if "/" in cli and not os.path.isfile(cli):
            continue
        try:
            out = subprocess.check_output(
                [cli, "status", "--json"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
            )
            status = json.loads(out)
            if isinstance(status, dict):
                pruned = _prune_tailscale_status(status)
                with _TS_STATUS_LOCK:
                    _TS_STATUS_CACHE["ts"] = time.monotonic()
                    _TS_STATUS_CACHE["data"] = pruned
                return pruned
        except Exception:
            continue
    return None


def discover_tailscale_peer_hosts(
    match_tokens: tuple[str, ...] = (),
    os_match: str | None = None,
    primary_hostname: str | None = None,
) -> list[str]:
    """
    Return ordered MagicDNS hostnames + live private LAN `CurAddr`/`Addrs`/`Endpoints`
    for matching Tailscale peers. Never emits raw Tailscale CGNAT literals (`100.x.y.z`).
    """
    candidates: list[str] = []
    if primary_hostname:
        candidates.append(primary_hostname.strip().rstrip("."))

    status = load_tailscale_status_json()
    if not isinstance(status, dict):
        return candidates

    tokens_low = tuple(t.lower() for t in match_tokens if t)
    os_low = (os_match or "").strip().lower()

    entries: list[dict[str, Any]] = []
    self_node = status.get("Self")
    if isinstance(self_node, dict):
        entries.append(self_node)
    for peer in (status.get("Peer") or {}).values():
        if isinstance(peer, dict):
            entries.append(peer)

    matched_ranked: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    for idx, peer in enumerate(entries):
        if _is_mullvad_peer(peer):
            continue
        host_name = str(peer.get("HostName") or "").lower()
        dns_raw = str(peer.get("DNSName") or "").strip().rstrip(".")
        dns_low = dns_raw.lower()
        peer_os = str(peer.get("OS") or "").strip().lower()

        token_matched = bool(tokens_low) and any(
            tok in host_name or tok in dns_low for tok in tokens_low
        )
        os_matched = bool(os_low and peer_os == os_low)
        if not (token_matched or os_matched):
            continue

        is_online = peer.get("Online") is not False
        rank = (0 if token_matched else 1, 0 if is_online else 1, idx)
        matched_ranked.append((rank, peer))

    matched_ranked.sort(key=lambda item: item[0])

    lan_addrs: list[str] = []
    for _, peer in matched_ranked:
        dns_raw = str(peer.get("DNSName") or "").strip().rstrip(".")
        if dns_raw and dns_raw not in candidates:
            candidates.append(dns_raw)

        cur_ip = _extract_ipv4_from_endpoint(peer.get("CurAddr"))
        if cur_ip and cur_ip not in lan_addrs:
            lan_addrs.append(cur_ip)

        for field_name in ("Addrs", "Endpoints"):
            for ep in peer.get(field_name) or []:
                ep_ip = _extract_ipv4_from_endpoint(ep)
                if ep_ip and ep_ip not in lan_addrs:
                    lan_addrs.append(ep_ip)

    for ip in lan_addrs:
        if ip not in candidates:
            candidates.append(ip)
    return candidates


def _candidate_ips_from_arp() -> list[str]:
    """Read active local RFC1918 subnet hosts from `arp -a` as secondary dynamic fallback."""
    ips: list[str] = []
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, timeout=3)
        for line in out.splitlines():
            if "(" in line and ")" in line:
                ip = line.split("(", 1)[1].split(")", 1)[0].strip()
                if (
                    _is_private_lan_ipv4(ip)
                    and not ip.endswith(".255")
                    and not ip.endswith(".1")
                ):
                    ips.append(ip)
    except Exception:
        pass
    return ips


def _probe_drawthings_http_url(base_url: str, timeout: float = 1.2) -> bool:
    url = f"{base_url.rstrip('/')}/sdapi/v1/options"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return isinstance(data, dict) and ("model" in data or "sampler" in data)
    except Exception:
        pass
    return False


def discover_drawthings_http_url(
    explicit_url: str | None = None,
    ports: tuple[int, ...] = DEFAULT_PORTS,
    *,
    engine: EngineConfig | None = None,
    host_id: str = "default",
) -> str:
    """Resolve the live Draw Things HTTP API base URL from `EngineConfig` or explicit URL."""
    target = str(explicit_url or (engine.endpoint if engine else "") or "").strip()
    if target and target.lower() != "auto" and not target.startswith("ts://"):
        if "://" in target:
            cand = target.rstrip("/")
            if _probe_drawthings_http_url(cand, timeout=2.0):
                return cand
        else:
            host_part = target.rsplit(":", 1)[0] if ":" in target else target
            for p in ports:
                cand = f"http://{host_part}:{p}"
                if _probe_drawthings_http_url(cand, timeout=1.5):
                    return cand

    extra = (engine.extra if engine else {}) or {}
    match_tokens = list(str(t) for t in (extra.get("match_tokens") or ()) if t)
    if target.startswith("ts://"):
        for tok in target[5:].split(","):
            t = tok.strip()
            if t and t not in match_tokens:
                match_tokens.append(t)
    os_match = str(extra.get("os_match") or "").strip() or None
    primary_hostname = str(extra.get("primary_hostname") or "").strip() or None
    if not primary_hostname and target and target.lower() != "auto" and not target.startswith("ts://"):
        primary_hostname = (
            urllib.parse.urlparse(target).hostname if "://" in target else target.split(":", 1)[0]
        )

    ts_hosts = discover_tailscale_peer_hosts(
        match_tokens=tuple(match_tokens),
        os_match=os_match,
        primary_hostname=primary_hostname,
    )
    for host in ts_hosts:
        for port in ports:
            cand = f"http://{host}:{port}"
            if _probe_drawthings_http_url(cand, timeout=1.2):
                return cand

    allow_arp = bool(engine and engine.device_limits and engine.device_limits.allow_arp_fallback)
    if allow_arp:
        arp_ips = [ip for ip in _candidate_ips_from_arp() if ip not in ts_hosts]
        probe_targets = [f"http://{ip}:{port}" for ip in arp_ips for port in ports]
        if probe_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
                future_to_url = {
                    pool.submit(_probe_drawthings_http_url, url, 0.9): url
                    for url in probe_targets
                }
                for fut in concurrent.futures.as_completed(future_to_url):
                    if fut.result():
                        return future_to_url[fut]

    label = engine.name if engine else host_id
    raise ConnectionError(
        f"Could not reach {label} HTTP API ({target or 'auto'}). "
        "Ensure Draw Things is open and API Server is Online."
    )


# ---------------------------------------------------------------------------
# Per-Engine GPU Locks, Cooldowns & Wedged Circuit State
# ---------------------------------------------------------------------------

_RENDER_LOCKS_GUARD = threading.Lock()
_DRAWTHINGS_RENDER_LOCKS: dict[str, threading.RLock] = {}
_LOCK_DEPTH: dict[tuple[int, str], int] = {}

_LAST_RENDER_LOCK = threading.Lock()
_DRAWTHINGS_LAST_RENDER: dict[str, dict[str, Any]] = {}

_WEDGED_LOCK = threading.Lock()
_DRAWTHINGS_WEDGED_INFO: dict[str, dict[str, Any]] = {}
_DRAWTHINGS_WEDGED_TTL_SEC = 1800.0


def get_drawthings_render_lock(engine_or_id: EngineConfig | str) -> threading.RLock:
    key = normalize_engine_key(engine_or_id)
    with _RENDER_LOCKS_GUARD:
        lock = _DRAWTHINGS_RENDER_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DRAWTHINGS_RENDER_LOCKS[key] = lock
        return lock


def mark_drawthings_wedged(
    engine_or_id: EngineConfig | str,
    reason: str,
    panel_id: str = "",
    *,
    label: str | None = None,
) -> None:
    key = normalize_engine_key(engine_or_id)
    display = label or (engine_or_id.name if isinstance(engine_or_id, EngineConfig) else key)
    with _WEDGED_LOCK:
        _DRAWTHINGS_WEDGED_INFO[key] = {
            "wedged": True,
            "reason": str(reason or f"{display} stalled")[:240],
            "at": round(time.time(), 3),
            "panel_id": str(panel_id or ""),
        }


def clear_drawthings_wedged(engine_or_id: EngineConfig | str) -> None:
    key = normalize_engine_key(engine_or_id)
    with _WEDGED_LOCK:
        _DRAWTHINGS_WEDGED_INFO[key] = {
            "wedged": False,
            "reason": "",
            "at": 0.0,
            "panel_id": "",
        }


def get_drawthings_wedged_state(engine_or_id: EngineConfig | str) -> dict[str, Any]:
    key = normalize_engine_key(engine_or_id)
    with _WEDGED_LOCK:
        w = dict(
            _DRAWTHINGS_WEDGED_INFO.get(key)
            or {"wedged": False, "reason": "", "at": 0.0, "panel_id": ""}
        )
    if w.get("wedged") and (time.time() - float(w.get("at") or 0.0)) > _DRAWTHINGS_WEDGED_TTL_SEC:
        clear_drawthings_wedged(key)
        return {"wedged": False, "reason": "", "at": 0.0, "panel_id": ""}
    return w


def is_drawthings_wedge_error(err: Any) -> bool:
    low = str(err or "").lower()
    return any(
        tok in low
        for tok in ("stalled with no progress", "0 generated image tensors", "stalled mid-render")
    )


def note_drawthings_render_finished(
    engine_or_id: EngineConfig | str,
    model: str | None,
    elapsed_sec: float,
) -> None:
    key = normalize_engine_key(engine_or_id)
    m = str(model or "").strip()
    if not m:
        return
    with _LAST_RENDER_LOCK:
        _DRAWTHINGS_LAST_RENDER[key] = {
            "model": m,
            "finished_at": time.time(),
            "elapsed_sec": max(0.0, float(elapsed_sec)),
        }


def clear_drawthings_last_render(engine_or_id: EngineConfig | str | None = None) -> None:
    with _LAST_RENDER_LOCK:
        if engine_or_id is None:
            _DRAWTHINGS_LAST_RENDER.clear()
        else:
            _DRAWTHINGS_LAST_RENDER.pop(normalize_engine_key(engine_or_id), None)


def compute_drawthings_cooldown_ms(
    prev_model: str | None,
    next_model: str | None,
    *,
    use_cooldown: bool = False,
    base_delay_ms: int = 0,
) -> int:
    """Return adaptive thermal/GC cooldown in ms (`0` when `use_cooldown=False`)."""
    if not use_cooldown:
        return max(0, int(base_delay_ms))
    prev_m = str(prev_model or "").strip().lower()
    next_m = str(next_model or "").strip().lower()
    if not prev_m:
        return max(0, int(base_delay_ms))
    switch_ms = max(0, int(os.environ.get("PANELPRESS_DT_SWITCH_COOLDOWN_MS", "15000") or 15000))
    qwen_ms = max(0, int(os.environ.get("PANELPRESS_DT_QWEN_COOLDOWN_MS", "6000") or 6000))
    sdxl_ms = max(0, int(os.environ.get("PANELPRESS_DT_SDXL_COOLDOWN_MS", "2000") or 2000))
    if next_m and prev_m != next_m:
        return max(int(base_delay_ms), switch_ms)
    if "qwen_image_2.1" in prev_m:
        return max(int(base_delay_ms), qwen_ms)
    return max(int(base_delay_ms), sdxl_ms)


def maybe_cooldown_model_switch(
    engine_or_id: EngineConfig | str,
    panel_id: str,
    next_model: str | None,
    *,
    use_cooldown: bool | None = None,
    cancel_event: threading.Event | None = None,
    emit_event: Callable[[str], None] | None = None,
) -> int:
    if use_cooldown is None and isinstance(engine_or_id, EngineConfig):
        eff_cooldown = bool(
            engine_or_id.device_limits and engine_or_id.device_limits.use_cooldown
        )
    else:
        eff_cooldown = bool(use_cooldown)
    if not eff_cooldown:
        return 0

    next_m = str(next_model or "").strip()
    if not next_m:
        return 0

    key = normalize_engine_key(engine_or_id)
    with _LAST_RENDER_LOCK:
        entry = _DRAWTHINGS_LAST_RENDER.get(key) or {}
        prev_m = str(entry.get("model") or "").strip()
        finished_at = float(entry.get("finished_at") or 0.0)
        prev_elapsed = float(entry.get("elapsed_sec") or 0.0)

    if (
        not prev_m
        or prev_m.lower() == next_m.lower()
        or prev_elapsed < 2.0
        or finished_at <= 0.0
    ):
        return 0

    switch_ms = max(0, int(os.environ.get("PANELPRESS_DT_SWITCH_COOLDOWN_MS", "15000") or 15000))
    elapsed_since_ms = int(round((time.time() - finished_at) * 1000.0))
    remain_ms = max(0, switch_ms - elapsed_since_ms)
    if remain_ms <= 0:
        return 0

    if emit_event is not None:
        try:
            emit_event(
                f"Cooling down {max(1, int(round(remain_ms / 1000.0)))}s before switching to {next_m}"
            )
        except Exception:
            pass

    deadline = time.time() + (remain_ms / 1000.0)
    while time.time() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Render cancelled by user")
        time.sleep(min(0.05, max(0.0, deadline - time.time())))
    return remain_ms


@contextlib.contextmanager
def acquire_drawthings_render_lock(
    engine_or_id: EngineConfig | str,
    panel_id: str = "",
    cancel_event: threading.Event | None = None,
    *,
    model: str | None = None,
    use_cooldown: bool | None = None,
    emit_wait: Callable[[str], None] | None = None,
) -> Iterator[None]:
    """Serialize Draw Things GPU calls per normalized `engine.id` (re-entrant safe)."""
    key = normalize_engine_key(engine_or_id)
    lock = get_drawthings_render_lock(key)
    acquired = lock.acquire(blocking=False)
    if not acquired:
        if emit_wait is not None:
            try:
                emit_wait(f"Waiting for GPU lock on {key}...")
            except Exception:
                pass
        while not acquired:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Render cancelled by user")
            acquired = lock.acquire(timeout=0.25)

    tid = threading.get_ident()
    with _RENDER_LOCKS_GUARD:
        depth = _LOCK_DEPTH.get((tid, key), 0) + 1
        _LOCK_DEPTH[(tid, key)] = depth
    try:
        if model and depth == 1:
            maybe_cooldown_model_switch(
                engine_or_id,
                panel_id,
                model,
                use_cooldown=use_cooldown,
                cancel_event=cancel_event,
                emit_event=emit_wait,
            )
        yield
    finally:
        with _RENDER_LOCKS_GUARD:
            cur_d = _LOCK_DEPTH.get((tid, key), 1) - 1
            if cur_d <= 0:
                _LOCK_DEPTH.pop((tid, key), None)
            else:
                _LOCK_DEPTH[(tid, key)] = cur_d
        if acquired:
            lock.release()


# ---------------------------------------------------------------------------
# 5 Model-Family Knob Guards, HF Remapping, Prompt Compiler & Batch Grouping
# ---------------------------------------------------------------------------


def remap_hf_model_id(
    model_name: str | None,
    inventory: dict[str, Any] | None = None,
) -> str | None:
    """Remap HuggingFace repo IDs or `.safetensors` strings to Draw Things `.ckpt` names."""
    raw = str(model_name or "").strip()
    if not raw:
        return None
    if "/" not in raw and not raw.lower().endswith(".safetensors"):
        return raw
    still_files = [
        str(m.get("file") or "").strip()
        for m in get_still_image_models(inventory)
        if m.get("file")
    ]
    try:
        from panelpress.model_registry import resolve_model_capability

        spec = resolve_model_capability(raw, adapter="draw_things_grpc")
        if spec is not None:
            ckpt_aliases = [a for a in spec.aliases if a.lower().endswith(".ckpt")]
            for ck in ckpt_aliases:
                if ck in still_files:
                    return ck
            if not still_files and ckpt_aliases:
                return ckpt_aliases[0]
    except Exception:
        pass
    low = raw.lower()
    if "qwen" in low and "2.1" in low:
        if not still_files or "qwen_image_2.1_turbo_q8p.ckpt" in still_files:
            return "qwen_image_2.1_turbo_q8p.ckpt"
    return None


_REF_CAPABLE_MODEL_TOKENS: tuple[str, ...] = (
    "qwen_image",
    "qwen-image",
    "kontext",
    "klein",
    "flux_3",
    "flux-3",
    "flux_2_klein",
    "flux-2-klein",
    "flux_2_dev",
    "flux-2-dev",
    "ideogram_4.6",
    "ideogram-4.6",
    "minimax_h3",
    "minimax-h3",
)

_MODERN_DIT_TOKENS: tuple[str, ...] = (
    "qwen_image",
    "qwen-image",
    "kontext",
    "z_image",
    "z-image",
    "flux_3",
    "flux-3",
    "flux_2",
    "flux-2",
    "flux_1",
    "flux-1",
    "ideogram_4",
    "ideogram-4",
    "krea_2",
    "krea-2",
    "krea2",
    "minimax_h3",
    "minimax-h3",
    "ernie_image",
    "ernie-image",
    "hidream",
    "anima",
)


def _is_modern_dit_model(model_name: str | None) -> bool:
    try:
        from panelpress.model_registry import resolve_model_capability

        spec = resolve_model_capability(model_name)
        if spec is not None:
            return spec.arch_group in {
                "qwen_image",
                "qwen_image_2.1",
                "flux1",
                "flux2",
                "flux3",
                "ideogram",
                "krea",
                "minimax",
                "ernie",
                "hidream",
                "z_image",
                "anima",
                "cloud",
            }
    except Exception:
        pass
    low = str(model_name or "").lower()
    return any(tok in low for tok in _MODERN_DIT_TOKENS)


def _is_ref_capable_model(model_name: str | None) -> bool:
    try:
        from panelpress.model_registry import resolve_model_capability

        spec = resolve_model_capability(model_name)
        if spec is not None:
            return bool(spec.supports_kontext or spec.supports_multi_ref)
    except Exception:
        pass
    low = str(model_name or "").lower()
    return any(tok in low for tok in _REF_CAPABLE_MODEL_TOKENS)


def _pick_best_environment_model(still_files: list[str]) -> str | None:
    non_qwen = [f for f in still_files if "qwen" not in f.lower()]
    if non_qwen:
        try:
            from panelpress.model_registry import recommend_models

            recs = recommend_models(
                genre="environment",
                installed_models=non_qwen,
                runtime="draw_things_grpc",
                limit=1,
            )
            if recs:
                return recs[0].model_id
        except Exception:
            pass
    for tok_group in (
        ("krea_2", "krea-2", "krea2"),
        ("z_image", "z-image"),
        ("ernie_image", "ernie-image"),
        ("ideogram_4", "ideogram-4"),
    ):
        hit = next(
            (f for f in non_qwen if any(tok in f.lower() for tok in tok_group)),
            None,
        )
        if hit:
            return hit
    return non_qwen[0] if non_qwen else (still_files[0] if still_files else None)


def normalize_drawthings_knobs(
    *,
    model: str | None,
    sampler: str | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    clip_skip: int | None = None,
    shift: float | None = None,
    hires_fix: bool = False,
    upscaler: str | None = None,
    loras: list[dict[str, Any]] | None = None,
    panel_type: str = "character",
    force_raw_knobs: bool = False,
    is_inpaint: bool = False,
    resolution_dependent_shift: bool | None = None,
) -> dict[str, Any]:
    """Enforce Draw Things model-family knob guards unless `force_raw_knobs=True`."""
    from panelpress.model_registry import resolve_model_capability

    reg_spec = resolve_model_capability(model, adapter="draw_things_grpc")
    m_low = str(model or "").lower()
    is_qwen21 = bool("qwen_image_2.1" in m_low or "qwen-image-2.1" in m_low)
    is_qwen21_turbo = is_qwen21 and ("turbo" in m_low or "lightning" in m_low)
    is_zimage_any = bool("z_image" in m_low or "z-image" in m_low)
    is_zimage_turbo = is_zimage_any and ("turbo" in m_low or "lightning" in m_low)
    is_zimage_base = is_zimage_any and not is_zimage_turbo

    is_flux3_klein = bool("flux_3" in m_low or "flux-3" in m_low)
    is_flux3_base = is_flux3_klein and "base" in m_low
    is_flux3_distilled = is_flux3_klein and not is_flux3_base

    is_ideogram46 = bool("ideogram_4.6" in m_low or "ideogram-4.6" in m_low)
    is_ideogram4 = bool(("ideogram_4" in m_low or "ideogram-4" in m_low) and not is_ideogram46)
    is_ideogram4_instant = is_ideogram4 and "instant" in m_low
    is_ideogram4_fast = is_ideogram4 and "fast" in m_low

    is_krea2 = bool("krea_2" in m_low or "krea-2" in m_low or "krea2" in m_low)
    is_krea2_turbo = is_krea2 and ("turbo" in m_low or "fast" in m_low)

    is_flux2_klein = bool("flux_2_klein" in m_low or "flux-2-klein" in m_low)
    is_flux2_klein_base = is_flux2_klein and "base" in m_low
    is_flux2_dev = bool("flux_2_dev" in m_low or "flux-2-dev" in m_low)

    is_minimax_h3 = bool("minimax_h3" in m_low or "minimax-h3" in m_low)
    is_ernie_image = bool("ernie_image" in m_low or "ernie-image" in m_low)
    is_ernie_turbo = is_ernie_image and "turbo" in m_low
    is_hidream = bool("hidream" in m_low)
    is_hidream_fast = is_hidream and "fast" in m_low
    is_hidream_dev = is_hidream and "dev" in m_low
    is_anima = bool("anima" in m_low)
    is_anima_turbo = is_anima and "turbo" in m_low

    has_lightning = any(
        any(tok in str((lora.get("file") if isinstance(lora, dict) else "") or "").lower() for tok in ("lightning", "hyper_sdxl"))
        for lora in (loras or [])
    )
    has_dmd2 = any(
        "dmd2" in str((lora.get("file") if isinstance(lora, dict) else "") or "").lower()
        for lora in (loras or [])
    )
    has_turbo_lora = any(
        "turbo" in str((lora.get("file") if isinstance(lora, dict) else "") or "").lower()
        for lora in (loras or [])
    )
    is_sdxl_turbo = (
        not is_qwen21
        and not is_zimage_any
        and not is_flux3_klein
        and not is_ideogram46
        and not is_ideogram4
        and not is_krea2
        and not is_flux2_klein
        and not is_flux2_dev
        and not is_minimax_h3
        and not is_ernie_image
        and not is_hidream
        and not is_anima
        and (
            ("dreamshaper" in m_low and "turbo" in m_low)
            or "sd_xl_turbo" in m_low
            or "sdxl_turbo" in m_low
            or ("juggernaut_xl" in m_low and "lightning" in m_low)
        )
    )
    is_vpred_sdxl = (
        not is_qwen21
        and not is_zimage_any
        and not is_flux3_klein
        and not is_ideogram46
        and not is_ideogram4
        and not is_krea2
        and not is_flux2_klein
        and not is_flux2_dev
        and not is_minimax_h3
        and not is_ernie_image
        and not is_hidream
        and not is_anima
        and not has_lightning
        and not has_dmd2
        and ("wai_shuffle_noob" in m_low or "v_pred" in m_low or "vpred" in m_low)
    )
    is_playground_v25 = (
        not is_qwen21
        and not is_zimage_any
        and not is_flux3_klein
        and not is_anima
        and ("playground_v2.5" in m_low or "playground_v25" in m_low or "playground-v2.5" in m_low)
    )

    if is_qwen21 or is_flux3_klein or is_ideogram46 or is_ideogram4 or is_minimax_h3:
        default_sampler = "DDIM Trailing"
    elif has_dmd2:
        default_sampler = "LCM"
    elif is_sdxl_turbo:
        default_sampler = "DPM++ SDE Karras"
    elif is_playground_v25:
        default_sampler = "DPM++ 2M Karras"
    elif (
        is_zimage_any
        or is_krea2
        or is_flux2_klein
        or is_flux2_dev
        or is_ernie_image
        or is_hidream
        or is_anima
        or is_vpred_sdxl
        or has_lightning
    ):
        default_sampler = "Euler A Trailing"
    else:
        default_sampler = "DPM++ 2M AYS"

    if has_dmd2:
        default_steps = 4
    elif is_sdxl_turbo:
        default_steps = 8
    elif is_flux3_distilled:
        default_steps = 16
    elif is_flux3_base:
        default_steps = 40
    elif is_ideogram46:
        default_steps = 12
    elif is_ideogram4_instant:
        default_steps = 8
    elif is_ideogram4_fast:
        default_steps = 20
    elif is_ideogram4:
        default_steps = 40
    elif is_krea2_turbo:
        default_steps = 8
    elif is_krea2:
        default_steps = 40
    elif is_flux2_klein and not is_flux2_klein_base:
        default_steps = 4
    elif is_flux2_klein_base:
        default_steps = 30
    elif is_flux2_dev:
        default_steps = 8 if (has_turbo_lora or has_lightning) else 28
    elif is_minimax_h3:
        default_steps = 6
    elif is_ernie_turbo:
        default_steps = 8
    elif is_ernie_image:
        default_steps = 40
    elif is_hidream_fast:
        default_steps = 16
    elif is_hidream_dev:
        default_steps = 28
    elif is_hidream:
        default_steps = 32
    elif is_anima_turbo:
        default_steps = 10
    elif is_anima:
        default_steps = 32
    elif is_qwen21_turbo or is_zimage_turbo or has_lightning:
        default_steps = 8
    elif is_vpred_sdxl or is_zimage_base:
        default_steps = 28
    elif is_qwen21:
        default_steps = 40
    else:
        default_steps = 24 if is_inpaint else (22 if panel_type == "environment" else 26)

    if (
        is_qwen21
        or is_zimage_turbo
        or has_dmd2
        or is_flux3_distilled
        or is_ideogram46
        or is_ideogram4_instant
        or is_ideogram4_fast
        or is_krea2_turbo
        or (is_flux2_klein and not is_flux2_klein_base)
        or is_flux2_dev
        or is_minimax_h3
        or is_ernie_turbo
        or is_hidream_fast
        or is_hidream_dev
        or is_anima_turbo
    ):
        default_cfg = 1.0
    elif is_anima:
        default_cfg = 4.5
    elif is_flux3_base or is_ideogram4 or is_flux2_klein_base or is_ernie_image or is_hidream:
        default_cfg = 4.0
    elif is_zimage_base or is_krea2:
        default_cfg = 3.5
    elif has_lightning:
        default_cfg = 1.5
    elif is_sdxl_turbo:
        default_cfg = 2.0
    elif is_playground_v25:
        default_cfg = 3.0
    else:
        default_cfg = 5.5

    if is_flux3_klein:
        default_shift = 16.0
    elif is_qwen21_turbo:
        default_shift = 6.5
    elif is_ideogram46:
        default_shift = 3.85
    elif (
        is_zimage_any
        or is_ideogram4
        or is_krea2
        or is_flux2_klein
        or is_flux2_dev
        or is_minimax_h3
        or is_ernie_image
        or is_hidream
        or is_anima
    ):
        default_shift = 3.0
    else:
        default_shift = 1.0

    default_clip = 1 if _is_modern_dit_model(m_low) else 2

    if reg_spec is not None and not (
        has_dmd2
        or has_lightning
        or has_turbo_lora
        or is_sdxl_turbo
        or is_playground_v25
        or is_vpred_sdxl
        or is_flux3_base
        or is_ideogram4_instant
        or is_ideogram4_fast
        or is_krea2_turbo
        or is_flux2_klein_base
        or is_ernie_turbo
        or is_hidream_fast
        or is_hidream_dev
    ):
        sd = reg_spec.sampler_defaults
        if sd.sampler:
            default_sampler = sd.sampler
        if not (is_inpaint and reg_spec.arch_group in {"sdxl_anime", "sdxl_general", "sdxl"}):
            if reg_spec.arch_group not in {"sdxl_anime", "sdxl_general", "sdxl"} or panel_type != "environment":
                default_steps = int(sd.steps)
        if reg_spec.arch_group not in {"sdxl_anime", "sdxl_general", "sdxl"}:
            default_cfg = float(sd.cfg_scale)
            if sd.shift is not None:
                default_shift = float(sd.shift)
        default_clip = int(sd.clip_skip)

    eff_sampler = str(sampler or default_sampler).strip()
    eff_steps = int(steps if steps is not None else default_steps)
    eff_cfg = float(cfg_scale if cfg_scale is not None else default_cfg)
    eff_clip = int(clip_skip if clip_skip is not None else default_clip)
    eff_shift = float(shift if shift is not None else default_shift)
    eff_hires = bool(hires_fix)
    eff_upscaler = str(upscaler or "").strip() or None
    eff_rds = resolution_dependent_shift
    no_rds_family = (
        is_qwen21_turbo
        or is_flux3_klein
        or is_ideogram46
        or is_ideogram4
        or is_krea2
        or is_minimax_h3
        or is_anima
    )
    if eff_rds is None:
        if reg_spec is not None and reg_spec.sampler_defaults.resolution_dependent_shift is not None and not is_flux3_base:
            eff_rds = bool(reg_spec.sampler_defaults.resolution_dependent_shift)
        else:
            eff_rds = False if no_rds_family else True

    if not force_raw_knobs:
        if is_flux3_klein:
            if is_flux3_distilled:
                if eff_steps > 20 or eff_steps < 8:
                    eff_steps = 16
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
            else:
                if eff_steps < 20:
                    eff_steps = 40
                if eff_cfg < 1.5:
                    eff_cfg = 4.0
            if eff_shift <= 2.0:
                eff_shift = 16.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "DDIM Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_ideogram46:
            if eff_steps > 20 or eff_steps < 6:
                eff_steps = 12
            if eff_cfg > 2.5:
                eff_cfg = 1.0
            if eff_shift <= 1.5:
                eff_shift = 3.85
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "DDIM Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_minimax_h3:
            if eff_steps > 10:
                eff_steps = 6
            if eff_cfg > 2.5:
                eff_cfg = 1.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "DDIM Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_ideogram4:
            if is_ideogram4_instant and eff_steps > 12:
                eff_steps = 8
            elif is_ideogram4_fast and (eff_steps > 28 or eff_steps < 10):
                eff_steps = 20
            if (is_ideogram4_instant or is_ideogram4_fast) and eff_cfg > 2.5:
                eff_cfg = 1.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "DDIM Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_anima:
            if is_anima_turbo:
                if eff_steps > 16 or eff_steps < 4:
                    eff_steps = 10
                if eff_cfg > 2.0:
                    eff_cfg = 1.0
            else:
                if eff_steps < 16:
                    eff_steps = 32
                if eff_cfg < 2.0:
                    eff_cfg = 4.5
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_krea2:
            if is_krea2_turbo:
                if eff_steps > 14:
                    eff_steps = 8
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
            else:
                if eff_steps < 20:
                    eff_steps = 40
                if eff_cfg < 1.5:
                    eff_cfg = 3.5
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = False
            eff_hires = False
            eff_upscaler = None
        elif is_flux2_klein:
            if not is_flux2_klein_base:
                if eff_steps > 12:
                    eff_steps = 4
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
            else:
                if eff_steps < 16:
                    eff_steps = 30
                if eff_cfg < 1.5:
                    eff_cfg = 4.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif is_flux2_dev:
            if (has_turbo_lora or has_lightning) and eff_steps > 12:
                eff_steps = 8
            elif eff_steps < 12 and not (has_turbo_lora or has_lightning):
                eff_steps = 28
            if eff_cfg > 2.5:
                eff_cfg = 1.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif is_ernie_image:
            if is_ernie_turbo:
                if eff_steps > 14:
                    eff_steps = 8
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
            else:
                if eff_steps < 20:
                    eff_steps = 40
                if eff_cfg < 1.5:
                    eff_cfg = 4.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif is_hidream:
            if is_hidream_fast or is_hidream_dev:
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
            elif eff_cfg < 1.5:
                eff_cfg = 4.0
            if eff_shift <= 1.2:
                eff_shift = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif is_qwen21:
            if is_qwen21_turbo:
                if eff_steps > 12:
                    eff_steps = 8
                if eff_cfg > 2.5:
                    eff_cfg = 1.0
                if eff_shift <= 2.0:
                    eff_shift = 6.5
                eff_rds = False
            else:
                if eff_steps < 12:
                    eff_steps = 40
                if eff_rds is None:
                    eff_rds = True
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "DDIM Trailing"
            if eff_clip == 2:
                eff_clip = 1
            eff_hires = False
            eff_upscaler = None
        elif is_zimage_turbo:
            if eff_steps > 12:
                eff_steps = 8
            if eff_cfg > 2.5:
                eff_cfg = 1.0
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            if eff_shift <= 1.2 or eff_shift > 5.0:
                eff_shift = 3.0
            if eff_clip == 2:
                eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif is_zimage_base:
            if eff_steps < 12:
                eff_steps = 28
            if eff_cfg < 1.5:
                eff_cfg = 3.5
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
            if eff_shift <= 1.2 or eff_shift > 5.0:
                eff_shift = 3.0
            if eff_clip == 2:
                eff_clip = 1
            eff_rds = True
            eff_hires = False
            eff_upscaler = None
        elif has_dmd2:
            eff_steps = min(eff_steps, 4)
            eff_cfg = min(eff_cfg, 1.0)
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "LCM"
        elif has_lightning:
            eff_steps = min(eff_steps, 8)
            eff_cfg = min(eff_cfg, 1.5)
            if eff_sampler in ("DPM++ 2M AYS", "DPM++ 2M Karras", "DDIM Trailing", ""):
                eff_sampler = "Euler A Trailing"
        elif is_sdxl_turbo:
            if eff_steps > 12 or eff_steps < 4:
                eff_steps = 8
            if eff_cfg > 3.5 or eff_cfg < 1.2:
                eff_cfg = 2.0
            if eff_sampler in ("DPM++ 2M AYS", "DDIM Trailing", ""):
                eff_sampler = "DPM++ SDE Karras"
            eff_shift = 1.0
        elif is_playground_v25:
            if eff_steps < 16 or eff_steps > 40:
                eff_steps = 26
            if eff_cfg > 5.0 or eff_cfg < 1.8:
                eff_cfg = 3.0
            if eff_sampler in ("DPM++ 2M AYS", "DDIM Trailing", "Euler A Trailing", ""):
                eff_sampler = "DPM++ 2M Karras"
            eff_shift = 1.0
            eff_clip = 1
            eff_rds = False
        elif is_vpred_sdxl:
            if eff_sampler in ("DDIM Trailing", "DPM++ 2M AYS", "DPM++ 2M Karras", ""):
                eff_sampler = "Euler A Trailing"
            if eff_cfg < 2.0:
                eff_cfg = 5.5
            if eff_shift > 2.5:
                eff_shift = 1.0
            if eff_steps < 12:
                eff_steps = 28
        elif reg_spec is not None and reg_spec.arch_group not in {"sdxl_anime", "sdxl_general", "sdxl"}:
            # Preserve non-SDXL registry sampler defaults (e.g. flux_1_dev, flux_1_schnell, chroma_1_hd)
            pass
        else:
            if eff_sampler == "DDIM Trailing" or (
                eff_sampler == "Euler A Trailing"
                and (eff_cfg < 2.0 or eff_shift > 2.5 or eff_steps < 12)
            ):
                eff_sampler = "DPM++ 2M AYS"
            if eff_cfg < 2.0:
                eff_cfg = 5.5
            if eff_shift > 2.5:
                eff_shift = 1.0
            if eff_steps < 12:
                eff_steps = 24 if is_inpaint else (22 if panel_type == "environment" else 26)

    return {
        "model": model,
        "sampler": eff_sampler,
        "steps": eff_steps,
        "cfg_scale": eff_cfg,
        "clip_skip": eff_clip,
        "shift": eff_shift,
        "hires_fix": eff_hires,
        "upscaler": eff_upscaler,
        "resolution_dependent_shift": eff_rds,
        "is_qwen21": is_qwen21,
        "is_qwen21_turbo": is_qwen21_turbo,
        "is_zimage_turbo": is_zimage_turbo,
        "is_zimage_base": is_zimage_base,
        "is_flux3_klein": is_flux3_klein,
        "is_ideogram46": is_ideogram46,
        "is_ideogram4": is_ideogram4,
        "is_krea2": is_krea2,
        "is_flux2_klein": is_flux2_klein,
        "is_flux2_dev": is_flux2_dev,
        "is_minimax_h3": is_minimax_h3,
        "is_ernie_image": is_ernie_image,
        "is_hidream": is_hidream,
        "is_modern_dit": _is_modern_dit_model(m_low),
        "has_lightning": has_lightning,
        "has_dmd2": has_dmd2,
        "is_vpred_sdxl": is_vpred_sdxl,
    }


def _normalize_cast_entry(entry: CastMember | dict[str, Any]) -> dict[str, Any]:
    if isinstance(entry, CastMember):
        return {
            "id": entry.id,
            "name": entry.name,
            "archetype": str(getattr(entry, "archetype", "") or ""),
            "personality": str(getattr(entry, "personality", "") or ""),
            "sheet_notes": str(getattr(entry, "sheet_notes", "") or ""),
            "relationships": str(getattr(entry, "relationships", "") or ""),
            "role": str(getattr(entry, "role", "") or ""),
            "notes": str(getattr(entry, "notes", "") or ""),
            "voice_description": str(getattr(entry, "voice_description", "") or ""),
            "chunk1_identity": entry.canonical_hair_lock,
            "chunk2_wardrobe": entry.default_wardrobe,
            "chunk3_accessories": entry.accessories,
            "chunk4_environment": "",
            "negative_prompt": ", ".join(entry.negative_hair_bans),
        }
    d = dict(entry)
    if not d.get("chunk1_identity") and d.get("canonical_hair_lock"):
        d["chunk1_identity"] = d["canonical_hair_lock"]
    if not d.get("chunk2_wardrobe") and d.get("default_wardrobe"):
        d["chunk2_wardrobe"] = d["default_wardrobe"]
    if not d.get("chunk3_accessories") and d.get("accessories"):
        d["chunk3_accessories"] = d["accessories"]
    if not d.get("negative_prompt") and d.get("negative_hair_bans"):
        bans = d["negative_hair_bans"]
        d["negative_prompt"] = ", ".join(bans) if isinstance(bans, list) else str(bans)
    return d


_WARDROBE_STOPWORDS: frozenset[str] = frozenset(
    {
        "with",
        "over",
        "simple",
        "small",
        "tiny",
        "large",
        "wearing",
        "from",
        "into",
        "soft",
        "brown",
        "white",
        "black",
        "blue",
        "green",
        "red",
        "yellow",
        "pink",
        "bare",
        "chest",
    }
)


def _character_has_wardrobe_in_prompt(
    pos_low: str,
    char_name: str,
    wardrobe: str,
    wardrobe_override_tokens: tuple[str, ...],
) -> bool:
    """Return True if `pos_low` already describes attire for `char_name` or `wardrobe`."""
    w_low = wardrobe.strip().lower()
    if not w_low:
        return True
    if w_low[:28] in pos_low:
        return True

    distinctive = [
        tok
        for tok in re.findall(r"[a-z0-9-]+", w_low)
        if len(tok) >= 4 and tok not in _WARDROBE_STOPWORDS
    ]
    cname_low = char_name.strip().lower()
    first_tok = cname_low.split()[0] if cname_low else ""
    name_anchors: list[str] = []
    if cname_low:
        name_anchors.append(cname_low)
    if len(first_tok) >= 3 and first_tok not in name_anchors:
        name_anchors.append(first_tok)

    for anchor in name_anchors:
        for m in re.finditer(rf"\b{re.escape(anchor)}\b", pos_low):
            lo = max(0, m.start() - 60)
            hi = min(len(pos_low), m.end() + 100)
            window = pos_low[lo:hi]
            if any(tok in window for tok in wardrobe_override_tokens):
                return True
            if distinctive:
                hits = sum(
                    1 for t in distinctive if re.search(rf"\b{re.escape(t)}\b", window)
                )
                if hits >= min(2, len(distinctive)):
                    return True
    return False


_LAYOUT_META_PHRASE_RE = re.compile(
    r"\b(?:"
    r"stacked\s+close[- ]?up\s+inset|"
    r"small\s+corner\s+teaser\s+inset|"
    r"corner\s+teaser\s+inset|"
    r"floating\s+(?:close[- ]?up\s+|eye\s+|reaction\s+|teaser\s+)?inset|"
    r"teaser\s+inset|"
    r"corner\s+inset|"
    r"small\s+inset|"
    r"panel\s+inset|"
    r"diptych(?:\s+split[- ]?screen)?|"
    r"triptych|"
    r"split[- ]?screen(?:\s+panel)?|"
    r"split[- ]?panel|"
    r"(?:thought|whisper|speech|dialogue|word)[- ]?(?:balloon|bubble)(?:\s+hovering)?"
    r")\b\s*:?,?",
    re.IGNORECASE,
)


def _strip_layout_meta_phrases(text: str) -> str:
    cleaned = _LAYOUT_META_PHRASE_RE.sub(" ", str(text or ""))
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
    return cleaned.strip(" ,;:")


_NEGATED_STYLE_PHRASE_RE = re.compile(
    r"\b(?:not|no|non|never|anti|avoid|without)[\s\-]+(?:a\s+)?"
    r"(?:photoreal(?:istic|ism)?|hyperreal(?:istic|ism)?|photograph(?:y|ic)?|"
    r"live[\s\-]+action|real[\s\-]+photo)\b",
    re.IGNORECASE,
)


def strip_negated_photoreal_phrases(text: str) -> str:
    """Remove negated photorealism phrases ('NOT photorealistic', 'non-photorealistic') before style detection."""
    return _NEGATED_STYLE_PHRASE_RE.sub(" ", str(text or ""))


def compile_drawthings_prompt(
    *,
    positive: str,
    negative: str = UNIVERSAL_NEGATIVE,
    panel_type: str = "character",
    model_name: str = "",
    cast: list[CastMember | dict[str, Any]] | dict[str, CastMember | dict[str, Any]] | None = None,
    character_profile_ids: list[str] | None = None,
    dialogue_speakers: list[str] | None = None,
    has_references: bool = False,
    reference_labels: list[str] | None = None,
    is_cast_sheet: bool = False,
    sheet_layout: str = "auto",
    art_style: str = "",
) -> tuple[str, str]:
    """
    Compile Draw Things positive & negative prompts with canonical character DNA locks,
    anti-clone/anti-color-bleed bans, covered vs nude garment stripping, and Qwen
    composite reference plate cell label mapping.
    """
    pos_text = _strip_layout_meta_phrases(
        ", ".join(part.strip() for part in str(positive or "").splitlines() if part.strip())
    )
    neg_text = str(negative or UNIVERSAL_NEGATIVE).strip()
    clean_style = str(art_style or "").strip()
    if str(panel_type or "").strip().lower() == "environment":
        if not is_cast_sheet and clean_style and clean_style.lower()[:24] not in pos_text.lower():
            pos_text = f"{pos_text}, Visual aesthetic: {clean_style}" if pos_text else clean_style
        return pos_text, neg_text

    if isinstance(cast, dict):
        presets = [_normalize_cast_entry(v) for v in cast.values()]
    elif isinstance(cast, list):
        presets = [_normalize_cast_entry(v) for v in cast if isinstance(v, (dict, CastMember))]
    else:
        presets = []

    haystack = (
        pos_text + " " + " ".join(str(s or "") for s in (dialogue_speakers or []))
    ).lower()
    target_pids = [str(pid).strip().lower() for pid in (character_profile_ids or []) if pid]

    matched_presets: list[dict[str, Any]] = []
    if target_pids:
        for target_pid in target_pids:
            for pr in presets:
                if (
                    str(pr.get("id") or "").strip().lower() == target_pid
                    or str(pr.get("name") or "").strip().lower() == target_pid
                ):
                    if pr not in matched_presets:
                        matched_presets.append(pr)
                    break
    else:
        prop_only_cues = (
            "no face visible",
            "close view of",
            "no humans",
            "prop close-up",
        )
        if not any(cue in haystack for cue in prop_only_cues):
            stopwords = {
                "the", "and", "for", "with", "from", "into", "onto", "over", "under",
                "man", "woman", "boy", "girl", "person", "people", "figure", "lady",
                "lord", "owner", "stage", "part", "free", "use", "personal", "maid",
                "ceo", "queen", "king", "boss", "dark", "black", "white", "red",
                "blue", "gold", "silver", "gray", "grey", "ledger", "hero", "villain",
                "guard", "agent", "chief", "captain", "doctor", "prof", "professor",
                "brother", "sister", "father", "mother", "young", "old", "tall",
                "short", "big", "little", "new", "last", "first", "one", "two", "three",
            }
            shared_scene_tokens = (
                "together", "both", "standing in front of", "reaching out",
                "touching", "kissing", "hugging", "holding", "embracing",
                "beside", "next to", "1girl, 1boy", "2girls", "2boys", "couple",
            )
            eff_haystack = (
                haystack
                if any(tok in haystack for tok in shared_scene_tokens)
                else re.sub(
                    r"\b(?:looking\s+at|staring\s+at|glancing\s+at|gaz(?:e|ing)\s+at|"
                    r"glar(?:e|ing)\s+at|smirk(?:ing)?\s+at|smil(?:e|ing)\s+at|"
                    r"nod(?:ding)?\s+at|watching|thinking\s+(?:of|about)|hearing|"
                    r"listening\s+to|speaking\s+to|talking\s+to|eyes\s+on|facing|toward)\s+[a-z0-9_-]+\b",
                    " ",
                    haystack,
                )
            )
            token_counts: dict[str, int] = {}
            cleaned_names: list[str] = []
            for pr in presets:
                pname_clean = re.sub(r"\([^)]*\)", " ", str(pr.get("name") or "").strip().lower()).strip()
                cleaned_names.append(pname_clean)
                for tok in {t for t in re.split(r"[^a-z0-9]+", pname_clean) if len(t) >= 4}:
                    token_counts[tok] = token_counts.get(tok, 0) + 1
            shared_tokens = {tok for tok, cnt in token_counts.items() if cnt >= 2}
            for pr, pname_clean in zip(presets, cleaned_names, strict=False):
                pid_low = str(pr.get("id") or "").strip().lower()
                id_hit = bool(pid_low and re.search(rf"\b{re.escape(pid_low)}\b", eff_haystack))
                name_hit = bool(pname_clean and re.search(rf"\b{re.escape(pname_clean)}\b", eff_haystack))
                tok_hit = any(
                    len(tok) >= 4
                    and tok not in stopwords
                    and tok not in shared_tokens
                    and re.search(rf"\b{re.escape(tok)}\b", eff_haystack)
                    for tok in re.split(r"[^a-z0-9]+", pname_clean)
                )
                if id_hit or name_hit or tok_hit:
                    matched_presets.append(pr)
            if not matched_presets and not has_references and len(presets) == 1:
                matched_presets.append(presets[0])

    from panelpress.model_registry import resolve_model_capability

    reg_spec = resolve_model_capability(model_name, adapter="draw_things_grpc")
    ref_style = reg_spec.reference_prompt_style if reg_spec is not None else ""
    model_low = str(model_name or "").lower()
    is_qwen21 = (
        "qwen_image_2.1" in model_low
        or "qwen-image" in model_low
        or "kontext" in model_low
        or (reg_spec is not None and reg_spec.family == "qwen_image")
    )
    is_ideogram46 = "ideogram_4.6" in model_low or "ideogram-4.6" in model_low or ref_style == "image_shows"
    is_minimax_h3 = "minimax_h3" in model_low or "minimax-h3" in model_low or ref_style == "picture_tag"
    is_native_moodboard = (
        any(tok in model_low for tok in ("flux_3", "flux-3", "flux_2_klein", "flux-2-klein"))
        or ref_style == "moodboard"
    )
    is_modern_dit = is_qwen21 or _is_modern_dit_model(model_low)
    is_anima = "anima" in model_low or (reg_spec is not None and reg_spec.family == "anima")
    model_supports_refs = (
        reg_spec is None
        or reg_spec.supports_kontext
        or reg_spec.supports_multi_ref
        or int(reg_spec.max_refs or 0) > 0
    )
    effective_has_refs = bool(has_references) and (model_supports_refs or not is_modern_dit)
    is_illustrious = (not is_modern_dit) and (
        (reg_spec is not None and reg_spec.prompt_syntax == "booru_tags")
        or any(tok in model_low for tok in ("illustrious", "hassaku", "nova", "pony", "anime", "wai", "noob"))
        or not model_low
    )

    pos_low = pos_text.lower()
    style_low = clean_style.lower()
    style_haystack = f"{pos_low} {style_low}"
    style_haystack_affirmed = strip_negated_photoreal_phrases(style_haystack).lower()
    photoreal_requested = any(
        t in style_haystack_affirmed
        for t in (
            "photoreal",
            "hyperreal",
            "photograph",
            "live action",
            "real photo",
            "unreal engine",
            "ray-traced",
            "raytraced",
            "35mm",
            "anamorphic",
            "cinematic realism",
            "film still",
            "octane render",
        )
    )
    stylized_non_anime_requested = any(
        t in style_haystack
        for t in (
            "gta",
            "grand theft auto",
            "rockstar",
            "vice city",
            "leonida",
            "key art",
            "semi-realistic",
            "painted realism",
            "painterly",
            "gouache",
            "watercolor",
            "oil painting",
            "western comic",
            "graphic novel",
            "bande dessinee",
            "bande dessinée",
            "ligne claire",
            "moebius",
            "euro-bd",
            "art deco",
            "art nouveau",
            "mucha",
            "lithograph",
            "arcane",
            "woodblock",
            "ukiyo-e",
            "ukiyoe",
            "risograph",
            "ben-day",
            "halftone",
            "pixel art",
            "16-bit",
            "papercut",
            "diorama",
            "sumi-e",
            "sumie",
            "editorial",
            "noir illustration",
            "concept art",
            "cyberpunk 2077",
            "synthwave",
        )
    )
    non_anime_style = photoreal_requested or stylized_non_anime_requested
    style_allows_realistic = non_anime_style or any(
        t in strip_negated_photoreal_phrases(style_low).lower() for t in ("realistic", "3d", "cel")
    )
    extra_dna: list[str] = []
    extra_negs: list[str] = []
    if is_anima and not is_cast_sheet:
        extra_negs.append(
            "comic page, multi-panel, split panels, panel grid, gutter, speech bubble, "
            "comic strip, borders, diptych, triptych, collage"
        )

    if is_illustrious or (is_modern_dit and not non_anime_style):
        if not (is_cast_sheet and style_allows_realistic):
            cleaned_clauses: list[str] = []
            for raw_clause in pos_text.split(","):
                c_strip = raw_clause.strip()
                if not c_strip:
                    continue
                if c_strip.lower() in ("realistic anatomy", "realistic skin", "photorealistic", "realistic"):
                    continue
                cleaned_clauses.append(c_strip)
            pos_text = ", ".join(cleaned_clauses)
            pos_low = pos_text.lower()
            if not non_anime_style and not (is_cast_sheet and style_low):
                extra_negs.append("photorealistic, 3d, realistic")
    elif is_modern_dit and photoreal_requested and "anime" not in pos_low:
        extra_negs.append("anime, cel shaded, cartoon, manga lineart, 2d flat drawing")

    explicit_nude_tokens = (
        "completely nude",
        "full nudity",
        "breasts exposed",
        "breasts fully exposed",
        "nipples",
        "labia",
        "pussy",
        "masturbation",
        "fingering",
        "naked",
        "nude",
        "topless",
    )
    explicit_nude = any(tok in pos_low for tok in explicit_nude_tokens)
    if explicit_nude:
        standalone_garments = {
            "black camisole",
            "camisole",
            "black panties",
            "panties",
            "bra",
            "bikini",
            "underwear",
        }
        pos_text = ", ".join(
            c.strip()
            for c in pos_text.split(",")
            if c.strip() and c.strip().lower() not in standalone_garments
        )
        pos_low = pos_text.lower()
        if not any(t in pos_low for t in ("bikini", "swimsuit")):
            extra_negs.append("fully clothed, intact camisole, bra, bikini, swimsuit")

    wardrobe_override_tokens = (
        "wearing ",
        "hoodie",
        "dress",
        "skirt",
        "shorts",
        "shirt",
        "blouse",
        "jacket",
        "coat",
        "sweater",
        "uniform",
        "bikini",
        "bra",
        "panties",
        "thong",
        "naked",
        "nude",
        "bodysuit",
        "jeans",
        "tank top",
        "t-shirt",
        "pajamas",
        "lingerie",
    )
    panel_specifies_attire = any(tok in pos_low for tok in wardrobe_override_tokens)
    multi_char_tokens = (
        "2girls",
        "2boys",
        "1girl, 1boy",
        "multiple girls",
        "multiple boys",
        "couple",
        "crowd",
        "group",
    )
    is_multi_char = len(matched_presets) > 1 or any(
        tok in pos_low for tok in multi_char_tokens
    )

    extra_identity_dna: list[str] = list(extra_dna)
    extra_wardrobe_dna: list[str] = []
    extra_accessories_dna: list[str] = []

    for pr in matched_presets[:4]:
        char_name = str(pr.get("name") or pr.get("id") or "").strip()
        c1 = str(pr.get("chunk1_identity") or "").strip()
        if c1 and (not is_modern_dit or not effective_has_refs) and c1.lower()[:28] not in pos_low:
            extra_identity_dna.append(
                f"{char_name}: {c1}" if len(matched_presets) > 1 and char_name else c1
            )

        c2 = str(pr.get("chunk2_wardrobe") or "").strip()
        if c2 and not explicit_nude:
            if len(matched_presets) <= 1:
                if not panel_specifies_attire and c2.lower()[:28] not in pos_low:
                    extra_wardrobe_dna.append(c2)
            elif not _character_has_wardrobe_in_prompt(
                pos_low, char_name, c2, wardrobe_override_tokens
            ):
                extra_wardrobe_dna.append(
                    f"{char_name} wearing {c2}" if char_name else c2
                )

        if not panel_specifies_attire and not is_modern_dit:
            c3 = str(pr.get("chunk3_accessories") or "").strip()
            if c3 and c3.lower()[:28] not in pos_low:
                extra_accessories_dna.append(c3)

        p_neg = str(pr.get("negative_prompt") or "").strip()
        if p_neg:
            extra_negs.append(p_neg)

    quality_prefix = "masterpiece, best quality, absurdres"
    parts: list[str] = []
    if is_modern_dit:
        if stylized_non_anime_requested and not any(
            t in style_haystack_affirmed for t in ("hyperreal", "35mm", "anamorphic", "live action", "real photo")
        ):
            is_matte_print_style = any(
                t in style_haystack
                for t in (
                    "ligne claire",
                    "woodblock",
                    "ukiyo-e",
                    "ukiyoe",
                    "risograph",
                    "ben-day",
                    "halftone",
                    "art nouveau",
                    "mucha",
                    "lithograph",
                    "pixel art",
                    "16-bit",
                    "papercut",
                    "diorama",
                    "sumi-e",
                    "sumie",
                    "gouache",
                    "watercolor",
                )
            ) and not any(t in style_haystack for t in ("gta", "rockstar", "vice city", "key art", "glossy"))
            panel_frame_lead = (
                "Single full-bleed stylized graphic novel comic panel illustration in a rich atmospheric environment. "
                if is_matte_print_style
                else "Single full-bleed glossy cinematic key-art comic panel illustration in a rich atmospheric environment. "
            )
        elif photoreal_requested:
            panel_frame_lead = (
                "Single full-bleed hyperrealistic 35mm cinematic film frame in a rich atmospheric environment. "
            )
        else:
            panel_frame_lead = (
                "Single full-bleed anime comic panel illustration in a rich atmospheric environment. "
            )
        if is_cast_sheet:
            style_clause = f" ({clean_style})" if clean_style else ""
            if effective_has_refs:
                if str(sheet_layout or "").strip().lower() == "turnaround":
                    parts.append(
                        f"Clean character turnaround reference sheet{style_clause} on a solid neutral white studio background. "
                        "Using the exact character identity, face, hairstyle, eye color, and outfit from the reference image, "
                        "render three consistent full-body views (front view, side profile, and back view) side-by-side:"
                    )
                else:
                    parts.append(
                        f"Clean character reference sheet portrait{style_clause} on a solid neutral white studio background. "
                        "Using the exact character identity, face, hairstyle, and eye color from the reference image, "
                        "render the refined character design:"
                    )
            else:
                parts.append(
                    f"Clean character reference sheet{style_clause} on a solid neutral white studio background:"
                )
        elif effective_has_refs:
            clean_ref_labels = [
                str(lbl).strip() for lbl in (reference_labels or []) if str(lbl).strip()
            ][:4]
            acting_override = (
                "Actively change each character's facial expression, brow tension, mouth shape, eye gaze direction, "
                "AND full-body posture, torso twist, arm placement, hand gestures, and camera angle to match the scene action and dialogue; "
                "NEVER copy the neutral deadpan stare, straight-ahead mugshot gaze, or symmetrical arms-out A-pose stance from the reference sheet"
            )
            if is_ideogram46 and clean_ref_labels:
                ref_list = ", ".join(
                    f"image {i} shows {lbl}" for i, lbl in enumerate(clean_ref_labels, start=1)
                )
                parts.append(
                    panel_frame_lead
                    + f"Reference identities: {ref_list}. "
                    "Preserve each character's exact facial likeness, bone structure, hairstyle, eye color, and distinctive outfit with zero identity blending. "
                    f"{acting_override}, "
                    "and render ONE unified seamless continuous scene with no split-screen or border dividers:"
                )
                if len(clean_ref_labels) >= 2:
                    extra_negs.append(
                        "split screen, vertical line, vertical divider, diptych, two panels, grid lines, border line"
                    )
            elif is_minimax_h3 and clean_ref_labels:
                ref_list = ", ".join(
                    f"<Picture {i}> shows {lbl}" for i, lbl in enumerate(clean_ref_labels, start=1)
                )
                parts.append(
                    panel_frame_lead
                    + f"Reference identities: {ref_list}. "
                    "Preserve each character's exact facial likeness, bone structure, hairstyle, and signature outfit with zero identity blending. "
                    f"{acting_override}, "
                    "in ONE unified seamless continuous scene:"
                )
                if len(clean_ref_labels) >= 2:
                    extra_negs.append(
                        "split screen, vertical line, vertical divider, diptych, two panels, grid lines, border line"
                    )
            elif is_native_moodboard and len(clean_ref_labels) >= 2:
                ref_list = ", ".join(
                    f"moodboard reference {i} ({lbl})" for i, lbl in enumerate(clean_ref_labels, start=1)
                )
                parts.append(
                    panel_frame_lead
                    + f"The moodboard provides {len(clean_ref_labels)} separate character reference sheets: {ref_list}. "
                    "Keep each character identity separate (preserving each character's exact facial likeness, bone structure, hairstyle, eye color, and wardrobe "
                    "with zero identity blending between them). "
                    f"{acting_override}, and compose ONE unified seamless continuous scene "
                    "(NO split-screen, NO vertical divider line, NO diptych, NO collage) with the characters interacting naturally:"
                )
                extra_negs.append(
                    "split screen, vertical line, vertical divider, diptych, two panels, side by side portraits, border line"
                )
            elif len(clean_ref_labels) == 2:
                parts.append(
                    panel_frame_lead
                    + "The composite reference plate shows two separate characters side-by-side: "
                    f"the left half shows {clean_ref_labels[0]}, and the right half shows {clean_ref_labels[1]}. "
                    "Keep each identity separate (preserving each character's exact facial likeness, bone structure, hairstyle, "
                    "and eye color with zero identity blending between them). "
                    f"{acting_override}, and render ONE unified seamless continuous scene "
                    "(NO split-screen, NO vertical divider line, NO diptych, NO side-by-side panels) with both characters interacting naturally in the same room:"
                )
                extra_negs.append(
                    "split screen, vertical line, vertical divider, diptych, two panels, side by side portraits, border line"
                )
            elif len(clean_ref_labels) >= 3:
                cell_names = ("top-left", "top-right", "bottom-left", "bottom-right")
                cell_desc = ", ".join(
                    f"the {cell_names[i]} cell shows {lbl}"
                    for i, lbl in enumerate(clean_ref_labels)
                )
                parts.append(
                    panel_frame_lead
                    + f"The composite reference grid shows {len(clean_ref_labels)} separate characters: {cell_desc}. "
                    "Keep each identity separate (preserving each character's exact facial likeness, bone structure, hairstyle, "
                    "and eye color with zero identity blending between them). "
                    f"{acting_override}, and render ONE unified seamless continuous scene "
                    "with zero grid lines or dividers:"
                )
                extra_negs.append(
                    "split screen, vertical line, vertical divider, grid lines, diptych, border line"
                )
            elif len(matched_presets) > 1:
                parts.append(
                    panel_frame_lead
                    + "Depict the exact same characters from the reference image (preserving their identical species, "
                    "facial likeness, bone structure, fur/hair, and proportions) in a brand-new pose, camera framing, and scene described below. "
                    f"{acting_override}:"
                )
            else:
                parts.append(
                    panel_frame_lead
                    + "Depict the exact same character from the reference portrait (preserving identical facial likeness, "
                    "bone structure, hairstyle, and eye color) in a brand-new pose, camera framing, and outfit described below. "
                    f"{acting_override}:"
                )
            extra_negs.append(
                "character sheet, turnaround, reference sheet, multiple views, multiple poses, "
                "color palette, color swatches, white background, split screen, collage, "
                "blank stare, deadpan expression, emotionless face, neutral mugshot stare, "
                "expressionless, vacant gaze, stiff mannequin, "
                "a-pose, t-pose, arms splayed at sides, symmetrical standing pose, front-facing mannequin, rigid upright stance"
            )
            if non_anime_style and not is_cast_sheet:
                extra_negs.append("plastic skin, overly glossy waxy skin, airbrushed mannequin skin")
            covered_attire_tokens = (
                "pajamas",
                "sweater",
                "hoodie",
                "cardigan",
                "school uniform",
            )
            swim_lingerie_tokens = (
                "bikini",
                "swimsuit",
                "bra",
                "lingerie",
                "underwear",
                "panties",
                "thong",
                "naked",
                "nude",
                "topless",
                "cleavage",
                "crop top",
                "plunging",
                "bodysuit",
                "corset",
                "slit",
                "revealing",
                "open jacket",
                "low-cut",
                "halter",
                "mini skirt",
                "miniskirt",
                "bralette",
            )
            bare_nude_tokens = (
                "naked",
                "nude",
                "topless",
                "breasts exposed",
                "breasts fully exposed",
                "bare skin",
                "bralette off",
                "nipples erect",
            )
            if any(t in pos_low for t in bare_nude_tokens) and not any(
                t in pos_low for t in ("bikini", "swimsuit")
            ):
                extra_negs.append(
                    "bikini, black bikini, swimsuit, bikini top, bikini bottom, bra, straps, underwear"
                )
            elif any(t in pos_low for t in covered_attire_tokens) and not any(
                t in pos_low for t in swim_lingerie_tokens
            ):
                extra_negs.append(
                    "bikini, swimsuit"
                )
        else:
            if not non_anime_style:
                parts.append(
                    "Single full-bleed anime comic panel illustration, crisp anime linework and cel shading, rich atmospheric environment:"
                )
                extra_negs.append(
                    "photorealistic, photograph, live action, 3d render, stock photo"
                )
            else:
                parts.append(panel_frame_lead)
        if pos_text:
            parts.append(pos_text)
        if not is_cast_sheet and clean_style and clean_style.lower()[:24] not in pos_low:
            parts.append(f"Visual aesthetic: {clean_style}.")
        if extra_identity_dna and not effective_has_refs:
            parts.append(", ".join(extra_identity_dna))
        if extra_wardrobe_dna:
            parts.append("Character wardrobes: " + "; ".join(extra_wardrobe_dna) + ".")
        setting_tokens = (
            "bedroom",
            "room",
            "classroom",
            "hallway",
            "kitchen",
            "living room",
            "street",
            "rooftop",
            "cafe",
            "school",
            "office",
            "forest",
            "park",
            "window",
            "interior",
            "background",
            "city",
            "sky",
            "bed",
            "desk",
            "couch",
        )
        if not is_cast_sheet and not any(tok in pos_low for tok in setting_tokens):
            env_hint = ""
            if matched_presets:
                env_hint = str(matched_presets[0].get("chunk4_environment") or "").strip()
            parts.append(
                f"Set in: {env_hint}"
                if env_hint
                else "Set in: warm atmospheric interior room with soft cinematic depth of field"
            )
    else:
        if is_illustrious and "masterpiece" not in pos_low:
            parts.append(quality_prefix)
        non_human_re = re.compile(
            r"\b(?:wolf|creature|monster|animal|dog|cat|fox|bear|dragon|beast|robot|mech|automaton|android|bird|owl|crow|horse|deer|stag|werewolf)\b"
        )
        female_re = re.compile(
            r"\b(?:1girl|girl|woman|women|female|she|her|hers|grandmother|grandma|mother|lady|daughter|sister|wife|queen|princess|maiden|aunt|feminine|soprano|alto|gown|blouse|bikini|lingerie|breasts)\b"
        )
        male_re = re.compile(
            r"\b(?:1boy|boy|man|men|male|he|his|him|gentleman|guy|lad|sir|mr|woodsman|woodcutter|huntsman|hunter|father|son|brother|husband|king|prince|grandfather|grandpa|uncle|beard|bearded|mustache|moustache|goatee|stubble|baritone|bass|masculine|menswear|waistcoat|tuxedo)\b"
        )
        crowd_re = re.compile(
            r"\b(?:crowd|group|army|pack|audience|classmates|horde|villagers|soldiers|mob|many people|several people)\b"
        )
        is_turnaround_sheet = is_cast_sheet and str(sheet_layout or "").strip().lower() == "turnaround"
        if not is_multi_char:
            preset_gender_blob = " ".join(
                " ".join(
                    str(pr.get(k) or "")
                    for k in (
                        "chunk1_identity",
                        "chunk2_wardrobe",
                        "archetype",
                        "personality",
                        "sheet_notes",
                        "relationships",
                        "role",
                        "notes",
                        "voice_description",
                        "visual_lock",
                        "description",
                        "bio",
                    )
                )
                for pr in matched_presets
            ).strip().lower()
            subj_source = preset_gender_blob or pos_low
            has_female = bool(female_re.search(subj_source))
            has_male = bool(male_re.search(subj_source))
            if preset_gender_blob and not has_female and not has_male:
                # Cast visual lock had no explicit gender words (e.g. "silver hair, trench coat");
                # fall back to checking the scene prompt before deciding gender tags.
                has_female = bool(female_re.search(pos_low))
                has_male = bool(male_re.search(pos_low))
            is_non_human = "no humans" in pos_low or bool(
                non_human_re.search(subj_source) and not has_female and not has_male
            )
            is_male_only = not is_non_human and has_male and not has_female
            is_female_only = not is_non_human and has_female and not has_male
            if is_non_human:
                solo_tag = "solo"
            elif is_male_only:
                solo_tag = "1boy, solo"
            elif is_female_only:
                solo_tag = "1girl, solo"
            else:
                # Never force `1girl` onto gender-unspecified or masked/neutral subjects.
                solo_tag = "solo"
            if not is_turnaround_sheet and solo_tag.split(",")[0] not in pos_low and "solo" not in pos_low:
                parts.append(solo_tag)
            if not is_turnaround_sheet:
                extra_negs.append(
                    "multiple girls, multiple boys, 2girls, 3girls, clone, duplicate, split screen, "
                    "comic strip, multiple views, character sheet, turnaround, reference sheet, collage"
                )
        elif not crowd_re.search(pos_low) and not is_turnaround_sheet:
            extra_negs.append(
                "crowd, clones, duplicate faces, extra people, split screen, "
                "comic strip, multiple views, character sheet, turnaround, reference sheet, collage"
            )
        if not is_cast_sheet and any(
            tok in pos_low
            for tok in ("mid-dialogue", "dialogue", "speaking", "talking", "shouting", "whispering", "yelling", "monologue")
        ):
            extra_negs.append(
                "subtitles, anime subtitles, english text, japanese text, bottom caption, "
                "speech bubble, comic text, dialogue box, watermark, signature"
            )
        if pos_text:
            parts.append(pos_text)
        if not is_cast_sheet and clean_style and clean_style.lower()[:24] not in pos_low:
            parts.append(clean_style)
        if extra_identity_dna:
            parts.extend(extra_identity_dna)
        if extra_wardrobe_dna:
            parts.extend(extra_wardrobe_dna)
        if extra_accessories_dna:
            parts.extend(extra_accessories_dna)

    compiled_pos = " ".join(p for p in parts if p) if is_qwen21 else ", ".join(p for p in parts if p)

    seen_neg: set[str] = set()
    merged_neg: list[str] = []
    for chunk in [neg_text, *extra_negs]:
        for tag in chunk.split(","):
            t_clean = tag.strip()
            if not t_clean:
                continue
            tl = t_clean.lower()
            if tl not in seen_neg:
                seen_neg.add(tl)
                merged_neg.append(t_clean)
    return compiled_pos, ", ".join(merged_neg)


def plan_drawthings_batch_slot_order(
    slots: list[dict[str, Any]],
    *,
    default_engine_id: str | None = None,
    inventory: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Group batch slots by checkpoint (SDXL/Z-Image before Qwen 2.1) when >= 2 distinct
    Draw Things checkpoints are queued on the same engine, minimizing Metal reloads.
    """
    still_files = [
        str(m.get("file") or "").strip()
        for m in get_still_image_models(inventory)
        if m.get("file")
    ]

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(slots):
        e = dict(item)
        eff_eng = str(e.get("engine_id") or default_engine_id or "").strip()
        est_model = str(e.get("model") or "").strip()
        remapped = remap_hf_model_id(est_model, inventory)
        if est_model and remapped is not None:
            est_model = remapped
        elif est_model and ("/" in est_model or est_model.lower().endswith(".safetensors")):
            est_model = ""
        if not est_model and not e.get("is_cached"):
            ptype = str(e.get("panel_type") or "character").strip().lower()
            if ptype == "environment":
                est_model = _pick_best_environment_model(still_files) or ""
            else:
                has_refs = bool(e.get("reference_images") or e.get("has_references"))
                if has_refs:
                    ref_pref = next(
                        (
                            f
                            for tok in ("qwen_image_2.1_turbo", "flux_3_klein", "ideogram_4.6", "flux_2_klein")
                            for f in still_files
                            if tok in f.lower()
                        ),
                        "",
                    )
                    est_model = ref_pref or ("qwen_image_2.1_turbo_q8p.ckpt" if not still_files else still_files[0])
                elif still_files:
                    non_zimg = [
                        f for f in still_files if "z_image" not in f.lower() and "z-image" not in f.lower()
                    ]
                    est_model = non_zimg[0] if non_zimg else still_files[0]
        e["_idx"] = idx
        e["eff_engine_id"] = eff_eng
        e["est_model"] = est_model
        entries.append(e)

    distinct_models = {
        e["est_model"].lower()
        for e in entries
        if not e.get("is_cached") and e.get("est_model")
    }
    if len(distinct_models) >= 2:
        def _sort_key(e: dict[str, Any]) -> tuple[int, str, int]:
            if e.get("is_cached"):
                return (0, "", int(e["_idx"]))
            m_low = str(e.get("est_model") or "").lower()
            bucket = 2 if "qwen_image_2.1" in m_low else 1
            return (bucket, m_low, int(e["_idx"]))

        entries.sort(key=_sort_key)

    return entries


# ---------------------------------------------------------------------------
# Dual-Protocol Probe, Generate & Inpaint Functions
# ---------------------------------------------------------------------------


def probe_drawthings(
    engine: EngineConfig,
    *,
    force_refresh: bool = False,
    timeout: float = 1.5,
) -> EngineProbeResult:
    """
    Unified dual-protocol probe for a Draw Things `EngineConfig`.
    Tries gRPC `Echo` first, falls back to HTTP `/sdapi/v1/options` on
    `(DrawThingsGrpcUnavailableError, ImportError)`.
    """
    norm_id = normalize_engine_key(engine)
    eff_secret = (os.environ.get(engine.secret_env) or "").strip() if engine.secret_env else None
    empty_inv: dict[str, Any] = {
        "models": [],
        "loras": [],
        "control_nets": [],
        "textual_inversions": [],
        "upscalers": [],
        "files": [],
    }
    secret_missing = False
    wedged_st = get_drawthings_wedged_state(engine.id)
    is_wedged = bool(wedged_st.get("wedged"))
    wedged_reason = str(wedged_st.get("reason") or "")

    for _attempt in range(2):
        try:
            grpc_info = discover_drawthings_grpc_endpoint(
                "auto",
                host_id=norm_id,
                engine=engine,
                shared_secret=eff_secret,
                timeout=timeout if _attempt == 0 else max(timeout, 2.5),
                force_refresh=force_refresh or (_attempt > 0),
            )
            if grpc_info.get("shared_secret_missing"):
                secret_missing = True
                break
            if grpc_info.get("host"):
                inv = grpc_info.get("inventory") or empty_inv
                still_models = [
                    str(m.get("file") or "").strip()
                    for m in get_still_image_models(inv)
                    if m.get("file")
                ]
                if not still_models:
                    for f in inv.get("files") or []:
                        fs = str(f)
                        if fs.lower().endswith(".ckpt") and not is_video_model_spec(fs):
                            still_models.append(fs)
                active = str(grpc_info.get("model") or engine.default_model or "").strip() or None
                return EngineProbeResult(
                    engine_id=engine.id,
                    adapter=engine.adapter,
                    status="wedged" if is_wedged else "online",
                    online=True,
                    url=grpc_info.get("url"),
                    protocol="grpc",
                    active_model=active,
                    models=still_models,
                    inventory=inv,
                    samplers=list(SAMPLER_NAME_LIST),
                    shared_secret_missing=False,
                    wedged=is_wedged,
                    error=wedged_reason if is_wedged else None,
                    details={
                        "host": grpc_info.get("host"),
                        "port": grpc_info.get("port"),
                        "transport": grpc_info.get("transport", "tls"),
                        "wedged_reason": wedged_reason,
                        "wedged_panel_id": wedged_st.get("panel_id", ""),
                    },
                )
        except (DrawThingsGrpcUnavailableError, ImportError):
            if _attempt == 0:
                time.sleep(0.25)
                continue
            break
        except Exception:
            if _attempt == 0:
                time.sleep(0.25)
                continue
            break

    try:
        http_url = discover_drawthings_http_url(engine.endpoint, engine=engine)
        with urllib.request.urlopen(f"{http_url}/sdapi/v1/options", timeout=4) as resp:
            opts = json.loads(resp.read().decode("utf-8"))
        active_model = str(opts.get("model") or "").strip() or None
        raw_loras = opts.get("loras") if isinstance(opts.get("loras"), list) else []
        http_inv = {
            "models": (
                [{"name": active_model, "file": active_model, "version": "active"}]
                if active_model and not is_video_model_spec(active_model)
                else []
            ),
            "loras": [
                {
                    "name": str(lora.get("file") or ""),
                    "file": str(lora.get("file") or ""),
                    "weight": lora.get("weight", 0.6),
                    "mode": lora.get("mode", "all"),
                }
                for lora in raw_loras
                if isinstance(lora, dict) and lora.get("file")
            ],
            "control_nets": [],
            "textual_inversions": [],
            "upscalers": [],
            "files": [active_model] if active_model else [],
        }
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="wedged" if is_wedged else "online",
            online=True,
            url=http_url,
            protocol="http",
            active_model=active_model,
            models=[m["file"] for m in http_inv["models"]],
            inventory=http_inv,
            samplers=list(SAMPLER_NAME_LIST),
            shared_secret_missing=False,
            wedged=is_wedged,
            error=wedged_reason if is_wedged else None,
            details={"options": opts, "wedged_reason": wedged_reason},
        )
    except Exception:
        pass

    return EngineProbeResult(
        engine_id=engine.id,
        adapter=engine.adapter,
        status="wedged" if is_wedged else "offline",
        online=False,
        url=engine.endpoint,
        protocol=None,
        active_model=engine.default_model,
        inventory=empty_inv,
        samplers=list(SAMPLER_NAME_LIST),
        shared_secret_missing=secret_missing,
        wedged=is_wedged,
        error=(
            wedged_reason
            if is_wedged
            else (
                f"Shared secret missing ({engine.secret_env})"
                if secret_missing
                else f"Draw Things unreachable at {engine.endpoint}"
            )
        ),
        details={"wedged_reason": wedged_reason},
    )


def generate_on_drawthings(
    prompt: str,
    negative_prompt: str = UNIVERSAL_NEGATIVE,
    seed: int = 94104,
    width: int = 1024,
    height: int = 768,
    steps: int = 26,
    cfg_scale: float = 5.5,
    sampler: str = "DPM++ 2M AYS",
    model: str | None = None,
    loras: list[dict[str, Any]] | None = None,
    controls: list[dict[str, Any]] | None = None,
    init_image_path: Path | str | None = None,
    mask_path: Path | str | None = None,
    strength: float | None = None,
    clip_skip: int = 2,
    shift: float = 1.0,
    hires_fix: bool = False,
    upscaler: str | None = None,
    face_restoration: str | None = None,
    reference_images: list[Path | str] | None = None,
    pose_image_path: Path | str | None = None,
    pose_controlnet_file: str | None = None,
    resolution_dependent_shift: bool | None = None,
    tiled_decoding: bool | None = None,
    signpost_cb: Any = None,
    preview_cb: Any = None,
    cancel_event: Any = None,
    shared_secret: str | None = None,
    prefer_grpc: bool = True,
    host: str | None = "auto",
    host_id: str = "default",
    engine: EngineConfig | None = None,
    out_path: Path = Path("output/drawthings_render.png"),
    first_signpost_timeout: float | None = None,
    step_stall_timeout: float = 180.0,
) -> Path:
    if width < 64 or height < 64 or width % 64 != 0 or height % 64 != 0:
        raise ValueError(f"Dimensions {(width, height)} must be 64px aligned")
    norm_host_id = normalize_engine_key(engine if engine is not None else host_id)

    if prefer_grpc:
        try:
            res = generate_on_drawthings_grpc(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler=sampler,
                model=model,
                loras=loras,
                controls=controls,
                init_image_path=init_image_path,
                mask_path=mask_path,
                strength=strength,
                clip_skip=clip_skip,
                shift=shift,
                hires_fix=hires_fix,
                upscaler=upscaler,
                face_restoration=face_restoration,
                reference_images=reference_images,
                pose_image_path=pose_image_path,
                pose_controlnet_file=pose_controlnet_file,
                resolution_dependent_shift=resolution_dependent_shift,
                tiled_decoding=tiled_decoding,
                signpost_cb=signpost_cb,
                preview_cb=preview_cb,
                cancel_event=cancel_event,
                host=host or "auto",
                host_id=norm_host_id,
                engine=engine,
                shared_secret=shared_secret,
                out_path=Path(out_path),
                first_signpost_timeout=first_signpost_timeout,
                step_stall_timeout=step_stall_timeout,
            )
            return Path(res["path"])
        except (DrawThingsGrpcUnavailableError, ImportError):
            pass

    if init_image_path is not None and str(init_image_path).strip():
        return inpaint_on_drawthings(
            panel_path=Path(init_image_path),
            mask_path=Path(mask_path) if mask_path else None,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            denoise=float(strength) if strength is not None else 0.45,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            model=model,
            loras=loras,
            clip_skip=clip_skip,
            shift=shift,
            host=host,
            host_id=norm_host_id,
            engine=engine,
            out_path=Path(out_path),
            prefer_grpc=False,
        )

    resolved_url = discover_drawthings_http_url(host, engine=engine, host_id=norm_host_id)
    payload: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": cfg_scale,
        "sampler": sampler,
        "clip_skip": clip_skip,
        "shift": shift,
    }
    if model:
        payload["model"] = model
    if loras is not None:
        payload["loras"] = loras

    req = urllib.request.Request(
        f"{resolved_url}/sdapi/v1/txt2img",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        imgs = result.get("images") or []
        if not imgs:
            raise RuntimeError(
                f"Draw Things HTTP txt2img returned 0 images (keys={list(result.keys())})"
            )
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(base64.b64decode(imgs[0]))
        return out_p


def inpaint_on_drawthings(
    panel_path: Path,
    mask_path: Path | None,
    prompt: str,
    negative_prompt: str = UNIVERSAL_NEGATIVE,
    seed: int = 94105,
    denoise: float = 0.38,
    steps: int = 24,
    cfg_scale: float = 5.5,
    sampler: str = "DPM++ 2M AYS",
    model: str | None = None,
    loras: list[dict[str, Any]] | None = None,
    controls: list[dict[str, Any]] | None = None,
    clip_skip: int = 2,
    shift: float = 1.0,
    resolution_dependent_shift: bool | None = None,
    tiled_decoding: bool | None = None,
    signpost_cb: Any = None,
    preview_cb: Any = None,
    cancel_event: Any = None,
    shared_secret: str | None = None,
    prefer_grpc: bool = True,
    host: str | None = "auto",
    host_id: str = "default",
    engine: EngineConfig | None = None,
    out_path: Path | None = None,
    first_signpost_timeout: float | None = None,
    step_stall_timeout: float = 180.0,
) -> Path:
    norm_host_id = normalize_engine_key(engine if engine is not None else host_id)
    with Image.open(panel_path) as im:
        w, h = im.size
    w = max(64, (w // 64) * 64)
    h = max(64, (h // 64) * 64)
    target_out = Path(out_path or panel_path)

    if prefer_grpc:
        try:
            res = generate_on_drawthings_grpc(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                width=w,
                height=h,
                steps=steps,
                cfg_scale=cfg_scale,
                sampler=sampler,
                model=model,
                loras=loras,
                controls=controls,
                init_image_path=panel_path,
                mask_path=mask_path,
                strength=denoise,
                clip_skip=clip_skip,
                shift=shift,
                resolution_dependent_shift=resolution_dependent_shift,
                tiled_decoding=tiled_decoding,
                signpost_cb=signpost_cb,
                preview_cb=preview_cb,
                cancel_event=cancel_event,
                host=host or "auto",
                host_id=norm_host_id,
                engine=engine,
                shared_secret=shared_secret,
                out_path=target_out,
                first_signpost_timeout=first_signpost_timeout,
                step_stall_timeout=step_stall_timeout,
            )
            return Path(res["path"])
        except (DrawThingsGrpcUnavailableError, ImportError):
            pass

    resolved_url = discover_drawthings_http_url(host, engine=engine, host_id=norm_host_id)
    init_b64 = base64.b64encode(Path(panel_path).read_bytes()).decode("utf-8")

    payload: dict[str, Any] = {
        "init_images": [init_b64],
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": seed,
        "width": w,
        "height": h,
        "denoising_strength": denoise,
        "steps": steps,
        "guidance_scale": cfg_scale,
        "sampler": sampler,
        "clip_skip": clip_skip,
        "shift": shift,
    }
    if mask_path is not None and Path(mask_path).is_file():
        payload["mask"] = base64.b64encode(Path(mask_path).read_bytes()).decode("utf-8")
    if model:
        payload["model"] = model
    if loras is not None:
        payload["loras"] = loras

    req = urllib.request.Request(
        f"{resolved_url}/sdapi/v1/img2img",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        imgs = result.get("images") or []
        if not imgs:
            raise RuntimeError(
                f"Draw Things HTTP img2img returned 0 images (keys={list(result.keys())})"
            )
        target_out.parent.mkdir(parents=True, exist_ok=True)
        target_out.write_bytes(base64.b64decode(imgs[0]))
        return target_out


# ---------------------------------------------------------------------------
# `ImageEngineAdapter` Implementation
# ---------------------------------------------------------------------------


def _compute_downscaled_qwen_dims(
    width: int,
    height: int,
    *,
    max_pixels: int,
    min_side: int,
) -> tuple[int, int]:
    if width * height <= max_pixels:
        return width, height
    scale = (max_pixels / float(width * height)) ** 0.5
    gen_w = max(min_side, (int(round(width * scale)) // 64) * 64)
    gen_h = max(min_side, (int(round(height * scale)) // 64) * 64)
    while gen_w * gen_h > max_pixels and max(gen_w, gen_h) > min_side:
        if gen_h >= gen_w and gen_h > min_side:
            gen_h -= 64
        elif gen_w > min_side:
            gen_w -= 64
        else:
            break
    return gen_w, gen_h


class DrawThingsGrpcAdapter(ImageEngineAdapter):
    """PanelPress ImageEngineAdapter backed by Draw Things gRPC + HTTP fallback."""

    adapter_type: ClassVar[str] = "draw_things_grpc"

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return probe_drawthings(engine, force_refresh=True)

    def render_panel(
        self,
        engine: EngineConfig,
        req: AdapterRenderRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()
        inv: dict[str, Any] = {}
        try:
            probe_res = probe_drawthings(engine, timeout=1.0)
            inv = probe_res.inventory or {}
        except Exception:
            inv = {}

        still_models = [
            str(m.get("file") or "").strip()
            for m in get_still_image_models(inv)
            if m.get("file")
        ]

        is_cast_sheet_req = str(req.panel_id or "").startswith("cast_")
        chosen_model = str(req.model or engine.default_model or "").strip() or None
        if chosen_model and ("/" in chosen_model or chosen_model.lower().endswith(".safetensors")):
            chosen_model = remap_hf_model_id(chosen_model, inv)
        if chosen_model and is_video_model_spec(chosen_model):
            chosen_model = None
        if (
            req.panel_type == "environment"
            and not req.model
            and chosen_model
            and "qwen" in chosen_model.lower()
        ):
            chosen_model = None
        if (
            not req.model_explicit
            and not is_cast_sheet_req
            and req.panel_type != "environment"
            and req.reference_images
            and chosen_model
            and not _is_ref_capable_model(chosen_model)
            and still_models
        ):
            ref_upgrade = next(
                (f for f in still_models if f.lower() == "qwen_image_2.1_turbo_q8p.ckpt"),
                None,
            ) or next(
                (f for f in still_models if _is_ref_capable_model(f)),
                None,
            )
            if ref_upgrade:
                chosen_model = ref_upgrade
        if not chosen_model:
            if req.panel_type == "environment":
                chosen_model = _pick_best_environment_model(still_models)
            elif req.reference_images:
                chosen_model = next(
                    (
                        f
                        for tok in ("qwen_image_2.1_turbo", "flux_3_klein", "ideogram_4.6", "flux_2_klein")
                        for f in still_models
                        if tok in f.lower()
                    ),
                    "qwen_image_2.1_turbo_q8p.ckpt" if not still_models else None,
                )
                if not chosen_model and still_models:
                    chosen_model = still_models[0]
            elif still_models:
                non_zimg = [
                    f for f in still_models if "z_image" not in f.lower() and "z-image" not in f.lower()
                ]
                chosen_model = non_zimg[0] if non_zimg else still_models[0]

        eff_loras = [
            {
                "file": str(lora.get("file") or ""),
                "weight": float(lora.get("weight", 0.6)),
                "mode": str(lora.get("mode") or "all"),
            }
            for lora in (req.loras or [])
            if isinstance(lora, dict) and lora.get("file")
        ]
        chosen_low = str(chosen_model or "").lower()
        if _is_modern_dit_model(chosen_low):
            sdxl_lora_files = {
                str(item.get("file") or "").strip().lower()
                for item in (inv.get("loras") or [])
                if isinstance(item, dict)
                and "sdxl" in str(item.get("version") or "").lower()
            }
            eff_loras = [
                lora
                for lora in eff_loras
                if str(lora.get("file") or "").strip().lower() not in sdxl_lora_files
                and not any(
                    tok in str(lora.get("file") or "").lower()
                    for tok in (
                        "fooocus_inpaint",
                        "sdxl",
                        "illustrious",
                        "pony",
                        "dmd2",
                        "fix_hands_slider",
                    )
                )
            ]

        tracked = bool(getattr(req, "explicit_knobs_tracked", False)) and not req.force_raw_knobs
        explicit_set = set(getattr(req, "explicit_knobs", ()) or ())
        knobs = normalize_drawthings_knobs(
            model=chosen_model,
            sampler=req.sampler if (not tracked or "sampler" in explicit_set) else None,
            steps=req.steps if (not tracked or "steps" in explicit_set) else None,
            cfg_scale=req.cfg_scale if (not tracked or "cfg_scale" in explicit_set) else None,
            clip_skip=req.clip_skip if (not tracked or "clip_skip" in explicit_set) else None,
            shift=req.shift if (not tracked or "shift" in explicit_set) else None,
            hires_fix=req.hires_fix,
            upscaler=req.upscaler,
            loras=eff_loras,
            panel_type=req.panel_type,
            force_raw_knobs=req.force_raw_knobs,
            is_inpaint=False,
        )
        is_qwen21 = bool(knobs["is_qwen21"])
        eff_upscaler = knobs["upscaler"]

        ref_paths = [Path(p) for p in req.reference_images if p and Path(p).is_file()]
        if is_qwen21 and ref_paths and not is_cast_sheet_req:
            crop_cache = req.out_path.parent.parent / "ref_crops"
            ref_paths = prepare_kontext_reference_images(
                ref_paths,
                crop_cache,
                shot_scale=req.shot_scale,
                prompt=req.prompt or " ".join(c for c in req.chunks if c),
                canonical_wardrobes=req.canonical_wardrobes,
                reference_labels=req.reference_labels,
            )

        gen_w, gen_h = req.width, req.height
        downscale_qwen = bool(engine.device_limits and engine.device_limits.downscale_qwen)
        is_flux3_klein = "flux_3_klein" in chosen_low or "flux-3-klein" in chosen_low
        if is_qwen21 and downscale_qwen:
            max_kontext = (
                int(engine.device_limits.max_kontext_pixels)
                if engine.device_limits
                else 360_000
            )
            qwen_max_pixels = max_kontext if len(ref_paths) >= 2 else 480_000
            qwen_min_side = 448 if len(ref_paths) >= 2 else 512
            gen_w, gen_h = _compute_downscaled_qwen_dims(
                req.width,
                req.height,
                max_pixels=qwen_max_pixels,
                min_side=qwen_min_side,
            )
        elif (
            is_flux3_klein
            and len(ref_paths) >= 2
            and not is_cast_sheet_req
            and not req.force_raw_knobs
        ):
            flux3_max_pixels = 520_000 if len(ref_paths) >= 3 else 640_000
            gen_w, gen_h = _compute_downscaled_qwen_dims(
                req.width,
                req.height,
                max_pixels=flux3_max_pixels,
                min_side=512,
            )
        elif (
            eff_upscaler
            and not req.force_raw_knobs
            and not bool((engine.extra or {}).get("force_upscaler"))
            and not knobs["hires_fix"]
            and (gen_w * gen_h) >= 450_000
        ):
            eff_upscaler = None

        def _sp_cb(stage: str, step: int, total: int) -> None:
            if emit_event is None:
                return
            pct = 100 if stage == "image_decoded" else (
                int(round((max(0, step) / float(max(1, total))) * 90)) + 5
                if step >= 0
                else 5
            )
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": max(0, step),
                    "total_steps": int(total),
                    "pct": max(0, min(100, pct)),
                    "stage": stage,
                    "model": chosen_model,
                    "engine_id": engine.id,
                    "engine_name": engine.name,
                },
            )

        def _prev_cb(jpeg_bytes: bytes) -> None:
            if emit_event is None:
                return
            emit_event(
                "render.preview",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "preview_b64_jpeg": base64.b64encode(jpeg_bytes).decode("ascii"),
                },
            )

        use_cooldown = bool(engine.device_limits and engine.device_limits.use_cooldown)
        with acquire_drawthings_render_lock(
            engine,
            req.panel_id,
            cancel_event=req.cancel_event,
            model=chosen_model,
            use_cooldown=use_cooldown,
        ):
            try:
                generate_on_drawthings(
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    seed=req.seed,
                    width=gen_w,
                    height=gen_h,
                    steps=int(knobs["steps"]),
                    cfg_scale=float(knobs["cfg_scale"]),
                    sampler=str(knobs["sampler"]),
                    model=chosen_model,
                    loras=eff_loras or None,
                    clip_skip=int(knobs["clip_skip"]),
                    shift=float(knobs["shift"]),
                    hires_fix=bool(knobs["hires_fix"]),
                    upscaler=eff_upscaler,
                    reference_images=ref_paths or None,
                    pose_image_path=req.pose_image_path,
                    pose_controlnet_file=req.pose_controlnet_file,
                    resolution_dependent_shift=bool(knobs["resolution_dependent_shift"]),
                    tiled_decoding=True,
                    signpost_cb=_sp_cb,
                    preview_cb=_prev_cb,
                    cancel_event=req.cancel_event,
                    host="auto",
                    host_id=engine.id,
                    engine=engine,
                    out_path=req.out_path,
                )
                if (gen_w, gen_h) != (req.width, req.height) and req.out_path.is_file():
                    with Image.open(req.out_path) as gen_im:
                        gen_im.convert("RGB").resize(
                            (req.width, req.height), Image.Resampling.LANCZOS
                        ).save(req.out_path, format="PNG")
                clear_drawthings_wedged(engine.id)
            except Exception as exc:
                if is_drawthings_wedge_error(exc) and not (
                    req.cancel_event and req.cancel_event.is_set()
                ):
                    mark_drawthings_wedged(
                        engine.id, str(exc), panel_id=req.panel_id, label=engine.name
                    )
                raise
            finally:
                note_drawthings_render_finished(
                    engine.id, chosen_model, time.time() - t0
                )

        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=req.width,
            height=req.height,
            seed=req.seed,
            engine_id=engine.id,
            model=str(chosen_model or ""),
            sampler=str(knobs["sampler"]),
            steps=int(knobs["steps"]),
            cfg_scale=float(knobs["cfg_scale"]),
            is_inpaint=False,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"gen_size": [gen_w, gen_h], "reference_count": len(ref_paths)},
        )

    def inpaint_panel(
        self,
        engine: EngineConfig,
        req: AdapterInpaintRequest,
        emit_event: EventEmitter | None = None,
    ) -> AdapterRenderResult:
        t0 = time.time()

        # Directive 5 fail-fast mask assertion before probing or queueing
        if req.is_masked and req.mask_path is not None:
            encode_mask_to_ccv_tensor(
                req.mask_path, width=req.width, height=req.height
            )

        inv: dict[str, Any] = {}
        try:
            inv = probe_drawthings(engine, timeout=0.9).inventory or {}
        except Exception:
            inv = {}

        chosen_model = str(req.model or "").strip() or None
        if chosen_model and ("/" in chosen_model or chosen_model.lower().endswith(".safetensors")):
            chosen_model = remap_hf_model_id(chosen_model, inv)
        if not chosen_model:
            still_inp = [
                str(m.get("file") or "").strip()
                for m in get_still_image_models(inv)
                if m.get("file")
            ]
            non_qwen = [f for f in still_inp if "qwen" not in f.lower()]
            sdxl_inp = [
                f for f in non_qwen if "z_image" not in f.lower() and "z-image" not in f.lower()
            ]
            if req.is_masked and sdxl_inp:
                chosen_model = sdxl_inp[0]
            elif req.is_masked and non_qwen:
                chosen_model = non_qwen[0]
            elif still_inp:
                chosen_model = still_inp[0]

        eff_loras = [
            {
                "file": str(lora.get("file") or ""),
                "weight": float(lora.get("weight", 0.6)),
                "mode": str(lora.get("mode") or "all"),
            }
            for lora in (req.loras or [])
            if isinstance(lora, dict) and lora.get("file")
        ]
        chosen_low = str(chosen_model or "").lower()
        is_modern_dit = _is_modern_dit_model(chosen_low)
        if is_modern_dit or any(tok in chosen_low for tok in ("qwen_image", "qwen-image", "z_image", "z-image")):
            sdxl_lora_files = {
                str(item.get("file") or "").strip().lower()
                for item in (inv.get("loras") or [])
                if isinstance(item, dict)
                and "sdxl" in str(item.get("version") or "").lower()
            }
            eff_loras = [
                lora
                for lora in eff_loras
                if str(lora.get("file") or "").strip().lower() not in sdxl_lora_files
                and not any(
                    tok in str(lora.get("file") or "").lower()
                    for tok in (
                        "fooocus_inpaint",
                        "sdxl",
                        "illustrious",
                        "pony",
                        "dmd2",
                        "fix_hands_slider",
                    )
                )
            ]

        tracked = bool(getattr(req, "explicit_knobs_tracked", False)) and not req.force_raw_knobs
        explicit_set = set(getattr(req, "explicit_knobs", ()) or ())
        knobs = normalize_drawthings_knobs(
            model=chosen_model,
            sampler=req.sampler if (not tracked or "sampler" in explicit_set) else None,
            steps=req.steps if (not tracked or "steps" in explicit_set) else None,
            cfg_scale=req.cfg_scale if (not tracked or "cfg_scale" in explicit_set) else None,
            clip_skip=req.clip_skip if (not tracked or "clip_skip" in explicit_set) else None,
            shift=req.shift if (not tracked or "shift" in explicit_set) else None,
            loras=eff_loras,
            panel_type=req.panel_type,
            force_raw_knobs=req.force_raw_knobs,
            is_inpaint=True,
        )
        is_qwen21 = bool(knobs["is_qwen21"])
        if is_qwen21 or is_modern_dit:
            eff_loras = [
                lora
                for lora in eff_loras
                if not any(
                    tok in str(lora.get("file") or "").lower()
                    for tok in ("fooocus_inpaint", "sdxl", "illustrious", "pony")
                )
            ]
        elif req.is_masked and req.mask_path is not None:
            inv_files = {str(f).strip() for f in (inv.get("files") or []) if f}
            if "fooocus_inpaint_v2.6_lora_q8p.ckpt" in inv_files and not any(
                "fooocus_inpaint" in str(lora.get("file") or "").lower() for lora in eff_loras
            ):
                eff_loras.append(
                    {
                        "file": "fooocus_inpaint_v2.6_lora_q8p.ckpt",
                        "weight": 1.0,
                        "mode": "all",
                    }
                )

        with Image.open(req.init_image_path) as src_orig:
            orig_full_im = src_orig.convert("RGB").copy()
        w, h = orig_full_im.size
        w = max(64, (w // 64) * 64)
        h = max(64, (h // 64) * 64)

        orig_mask_l: Image.Image | None = None
        if req.is_masked and req.mask_path is not None and req.mask_path.is_file():
            with Image.open(req.mask_path) as m_orig:
                orig_mask_l = extract_mask_luma(m_orig)
            if orig_mask_l.size != orig_full_im.size:
                resized_m = orig_mask_l.resize(
                    orig_full_im.size, Image.Resampling.BILINEAR
                )
                orig_mask_l.close()
                orig_mask_l = resized_m

        gen_w, gen_h = w, h
        downscale_qwen = bool(engine.device_limits and engine.device_limits.downscale_qwen)
        if is_qwen21 and downscale_qwen and (w * h) > 480_000:
            gen_w, gen_h = _compute_downscaled_qwen_dims(
                w, h, max_pixels=480_000, min_side=512
            )

        is_downscaled = (gen_w, gen_h) != (w, h)
        eff_panel_path = req.init_image_path
        eff_mask_path = req.mask_path if req.is_masked else None
        gen_out_path = req.out_path
        temp_files: list[Path] = []

        if is_downscaled:
            tmp_dir = Path(tempfile.mkdtemp(prefix="pp_inp_"))
            tmp_init = tmp_dir / "init.png"
            orig_full_im.resize((gen_w, gen_h), Image.Resampling.LANCZOS).save(
                tmp_init, format="PNG"
            )
            eff_panel_path = tmp_init
            temp_files.append(tmp_init)
            if orig_mask_l is not None:
                tmp_mask = tmp_dir / "mask.png"
                resized_tmp_mask = orig_mask_l.resize(
                    (gen_w, gen_h), Image.Resampling.BILINEAR
                )
                try:
                    resized_tmp_mask.save(tmp_mask, format="PNG")
                finally:
                    resized_tmp_mask.close()
                eff_mask_path = tmp_mask
                temp_files.append(tmp_mask)
            if orig_mask_l is not None:
                gen_out_path = tmp_dir / "out.png"
                temp_files.append(gen_out_path)
            temp_files.append(tmp_dir)

        def _sp_cb(stage: str, step: int, total: int) -> None:
            if emit_event is None:
                return
            pct = 100 if stage == "image_decoded" else (
                int(round((max(0, step) / float(max(1, total))) * 90)) + 5
                if step >= 0
                else 5
            )
            emit_event(
                "render.signpost",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "page_number": req.page_number,
                    "step": max(0, step),
                    "total_steps": int(total),
                    "pct": max(0, min(100, pct)),
                    "stage": stage,
                    "model": chosen_model,
                    "engine_id": engine.id,
                    "engine_name": engine.name,
                },
            )

        def _prev_cb(jpeg_bytes: bytes) -> None:
            if emit_event is None:
                return
            emit_event(
                "render.preview",
                {
                    "job_id": req.job_id,
                    "slot_id": req.slot_id,
                    "panel_id": req.panel_id,
                    "preview_b64_jpeg": base64.b64encode(jpeg_bytes).decode("ascii"),
                },
            )

        inp_first_signpost_timeout = 180.0 if is_qwen21 else 150.0
        use_cooldown = bool(engine.device_limits and engine.device_limits.use_cooldown)

        try:
            with acquire_drawthings_render_lock(
                engine,
                req.panel_id,
                cancel_event=req.cancel_event,
                model=chosen_model,
                use_cooldown=use_cooldown,
            ):
                try:
                    inpaint_on_drawthings(
                        panel_path=eff_panel_path,
                        mask_path=eff_mask_path,
                        prompt=req.prompt,
                        negative_prompt=req.negative_prompt,
                        seed=req.seed,
                        denoise=req.strength,
                        steps=int(knobs["steps"]),
                        cfg_scale=float(knobs["cfg_scale"]),
                        sampler=str(knobs["sampler"]),
                        model=chosen_model,
                        loras=eff_loras or None,
                        clip_skip=int(knobs["clip_skip"]),
                        shift=float(knobs["shift"]),
                        resolution_dependent_shift=bool(knobs["resolution_dependent_shift"]),
                        tiled_decoding=True,
                        first_signpost_timeout=inp_first_signpost_timeout,
                        signpost_cb=_sp_cb,
                        preview_cb=_prev_cb,
                        cancel_event=req.cancel_event,
                        host="auto",
                        host_id=engine.id,
                        engine=engine,
                        out_path=gen_out_path,
                    )
                    if is_downscaled and gen_out_path.is_file():
                        with Image.open(gen_out_path) as gen_im:
                            upscaled = gen_im.convert("RGB").resize(
                                orig_full_im.size, Image.Resampling.LANCZOS
                            )
                        req.out_path.parent.mkdir(parents=True, exist_ok=True)
                        if orig_mask_l is not None:
                            Image.composite(upscaled, orig_full_im, orig_mask_l).save(
                                req.out_path, format="PNG"
                            )
                        else:
                            upscaled.save(req.out_path, format="PNG")
                    clear_drawthings_wedged(engine.id)
                except Exception as exc:
                    if is_drawthings_wedge_error(exc) and not (
                        req.cancel_event and req.cancel_event.is_set()
                    ):
                        mark_drawthings_wedged(
                            engine.id, str(exc), panel_id=req.panel_id, label=engine.name
                        )
                    raise
                finally:
                    note_drawthings_render_finished(
                        engine.id, chosen_model, time.time() - t0
                    )
        finally:
            for tp in temp_files:
                try:
                    if tp.is_dir():
                        tp.rmdir()
                    else:
                        tp.unlink(missing_ok=True)
                except OSError:
                    pass

        return AdapterRenderResult(
            render_id=req.render_id,
            image_path=req.out_path,
            width=w,
            height=h,
            seed=req.seed,
            engine_id=engine.id,
            model=str(chosen_model or ""),
            sampler=str(knobs["sampler"]),
            steps=int(knobs["steps"]),
            cfg_scale=float(knobs["cfg_scale"]),
            is_inpaint=True,
            elapsed_sec=round(time.time() - t0, 2),
            metadata={"gen_size": [gen_w, gen_h], "is_masked": req.is_masked},
        )

    def cancel(self, engine_id: str, job_id: str | None = None) -> int:
        del job_id
        return cancel_active_grpc_streams_for_host(engine_id)

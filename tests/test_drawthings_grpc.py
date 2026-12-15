from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import threading
import time
import types
import zlib
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image, ImageDraw

from panelpress.adapters import drawthings_client, drawthings_grpc
from panelpress.adapters.base import AdapterInpaintRequest, AdapterRenderRequest, EngineProbeResult
from panelpress.models import EngineConfig


def _make_dt_engine(
    engine_id: str = "drawthings-gpu1",
    endpoint: str = "workstation.local:7859",
    **extra,
) -> EngineConfig:
    return EngineConfig(
        id=engine_id,
        name="Workstation Draw Things",
        role="image",
        adapter="draw_things_grpc",
        endpoint=endpoint,
        enabled=True,
        extra=extra,
    )


def _encode_mock_ccv_16f(arr_rgb: np.ndarray, *, compress_zlib: bool = False) -> bytes:
    h, w, c = arr_rgb.shape
    header = drawthings_grpc.build_ccv_tensor_header(w, h, c, is_mask=False)
    fp16 = ((arr_rgb.astype(np.float32) / 127.5) - 1.0).astype("<f2")
    payload = fp16.tobytes()
    if compress_zlib:
        header_mut = bytearray(header)
        struct.pack_into("<I", header_mut, 0, drawthings_grpc._ZLIB_MAGIC)
        header = bytes(header_mut)
        payload = zlib.compress(payload)
    return header + payload


# ---------------------------------------------------------------------------
# 1. Proto3 Codec & CAS Deduplication
# ---------------------------------------------------------------------------


def test_proto3_varint_and_field_roundtrip():
    buf = (
        drawthings_grpc._pb_varint_field(1, 0, emit_zero=True)
        + drawthings_grpc._pb_varint_field(2, 300)
        + drawthings_grpc._pb_str_field(3, "panelpress-test")
    )
    fields = drawthings_grpc._pb_decode_fields(buf)
    assert fields[0] == (1, 0, 0)
    assert fields[1] == (2, 0, 300)
    assert fields[2] == (3, 2, b"panelpress-test")


def test_echo_request_and_reply_decode():
    req = drawthings_grpc.encode_echo_request("PanelPress", shared_secret="s3cr3t")
    fields = drawthings_grpc._pb_decode_fields(req)
    assert (1, 2, b"PanelPress") in fields
    assert (2, 2, b"s3cr3t") in fields

    models_json = json.dumps(
        [{"file": "nova_anime_xl_v10.ckpt", "version": "sdxl_base_v0.9"}]
    ).encode()
    override_bytes = drawthings_grpc._pb_bytes_field(1, models_json)
    reply_raw = (
        drawthings_grpc._pb_str_field(1, "DrawThings v1")
        + drawthings_grpc._pb_str_field(2, "nova_anime_xl_v10.ckpt")
        + drawthings_grpc._pb_bytes_field(3, override_bytes)
        + drawthings_grpc._pb_varint_field(4, 0, emit_zero=True)
        + drawthings_grpc._pb_varint_field(6, 42)
    )
    decoded = drawthings_grpc.decode_echo_reply(reply_raw)
    assert decoded["message"] == "DrawThings v1"
    assert decoded["files"] == ["nova_anime_xl_v10.ckpt"]
    assert decoded["shared_secret_missing"] is False
    assert decoded["server_identifier"] == 42
    assert decoded["override"]["models"][0]["file"] == "nova_anime_xl_v10.ckpt"


def test_cas_deduplication_in_generation_request():
    big_blob = b"X" * 256
    digest = hashlib.sha256(big_blob).digest()
    cfg = drawthings_grpc.build_generation_configuration_fbs(width=512, height=512)
    req = drawthings_grpc.encode_image_generation_request(
        prompt="hero standing",
        negative_prompt="bad anatomy",
        configuration_fbs=cfg,
        image_tensor=big_blob,
        hints=[("shuffle", [(big_blob, 0.8)])],
    )
    fields = drawthings_grpc._pb_decode_fields(req)
    image_refs = [v for f, w, v in fields if f == 1 and w == 2]
    contents = [v for f, w, v in fields if f == 12 and w == 2]
    assert image_refs == [digest]
    assert contents == [big_blob]  # Deduplicated to 1 entry in field 12


def test_decode_generation_response_signposts_and_preview():
    sp_step = drawthings_grpc._pb_bytes_field(
        3, drawthings_grpc._pb_varint_field(1, 7, emit_zero=True)
    )
    raw = (
        drawthings_grpc._pb_bytes_field(1, b"chunkA")
        + drawthings_grpc._pb_bytes_field(2, sp_step)
        + drawthings_grpc._pb_bytes_field(4, b"preview_tensor")
        + drawthings_grpc._pb_varint_field(8, 1)
    )
    out = drawthings_grpc.decode_image_generation_response(raw)
    assert out["generated_images"] == [b"chunkA"]
    assert out["signpost"] == "sampling_step_7"
    assert out["preview_image"] == b"preview_tensor"
    assert out["chunk_state"] == 1


# ---------------------------------------------------------------------------
# 2. FlatBuffers GenerationConfiguration & Sampler Resolution
# ---------------------------------------------------------------------------


def test_sampler_resolution_and_flatbuffers_config():
    assert drawthings_grpc.resolve_sampler_enum("DPM++ 2M AYS") == 12
    assert drawthings_grpc.resolve_sampler_enum("Euler A Trailing") == 10
    assert drawthings_grpc.resolve_sampler_enum("UniPC AYS") == 18

    fbs = drawthings_grpc.build_generation_configuration_fbs(
        model="nova_anime_xl_v10.ckpt",
        width=1024,
        height=768,
        steps=24,
        cfg_scale=5.5,
        sampler="DPM++ 2M AYS",
        seed=12345,
        loras=[{"file": "fix_hands_slider_lora_f16.ckpt", "weight": 0.6}],
        controls=[{"file": "ip_adapter_plus_xl_base_open_clip_h14_f16.ckpt", "weight": 0.65}],
        hires_fix=True,
        upscaler="realesrgan_x2plus_f16.ckpt",
        tiled_decoding=True,
    )
    assert isinstance(fbs, bytes) and len(fbs) > 64
    assert b"nova_anime_xl_v10.ckpt" in fbs
    assert b"fix_hands_slider_lora_f16.ckpt" in fbs
    assert b"ip_adapter_plus_xl_base_open_clip_h14_f16.ckpt" in fbs
    assert b"realesrgan_x2plus_f16.ckpt" in fbs


# ---------------------------------------------------------------------------
# 3. CCV 68-Byte Tensor Codec
# ---------------------------------------------------------------------------


def test_ccv_image_tensor_encode_decode_raw_and_zlib():
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 1] = 80
    arr[:, :, 2] = 40
    im = Image.fromarray(arr, mode="RGB")

    tensor = drawthings_grpc.encode_image_to_ccv_tensor(im)
    assert len(tensor) == 68 + 128 * 128 * 3 * 2
    decoded = drawthings_grpc.decode_ccv_tensor_to_pil(tensor)
    assert decoded.size == (128, 128)
    dec_arr = np.asarray(decoded.convert("RGB"))
    assert abs(int(dec_arr[0, 0, 0]) - 200) <= 2

    z_tensor = _encode_mock_ccv_16f(arr, compress_zlib=True)
    decoded_z = drawthings_grpc.decode_ccv_tensor_to_pil(z_tensor)
    assert decoded_z.size == (128, 128)


def test_ccv_decode_rejects_nan_and_argb_unpack():
    # 4-channel Draw Things ARGB tensor with opaque alpha -> RGB
    h, w, c = 64, 64, 4
    header = drawthings_grpc.build_ccv_tensor_header(w, h, c, is_mask=False)
    argb = np.zeros((h, w, 4), dtype=np.float32)
    argb[:, :, 0] = 1.0   # A = 255
    argb[:, :, 1] = 1.0   # R = 255
    argb[:, :, 2] = -1.0  # G = 0
    argb[:, :, 3] = -1.0  # B = 0
    pil_rgb = drawthings_grpc.decode_ccv_tensor_to_pil(header + argb.astype("<f2").tobytes())
    assert pil_rgb.mode == "RGB"
    px = pil_rgb.getpixel((0, 0))
    assert px[0] >= 250 and px[1] <= 5 and px[2] <= 5

    # NaN tensor rejection
    nan_arr = np.full((h, w, 3), np.nan, dtype="<f2")
    nan_hdr = drawthings_grpc.build_ccv_tensor_header(w, h, 3, is_mask=False)
    with pytest.raises(ValueError, match="NaN"):
        drawthings_grpc.decode_ccv_tensor_to_pil(nan_hdr + nan_arr.tobytes())


# ---------------------------------------------------------------------------
# 4. Directive 5 Mask Encoder
# ---------------------------------------------------------------------------


def test_directive5_encode_mask_to_ccv_tensor():
    bad_dim = Image.new("L", (100, 128), 255)
    with pytest.raises(ValueError, match="64px"):
        drawthings_grpc.encode_mask_to_ccv_tensor(bad_dim)

    tiny_mask = Image.new("L", (128, 128), 0)
    for x in range(8):
        for y in range(8):
            tiny_mask.putpixel((x, y), 255)  # 64 pixels < 100
    with pytest.raises(ValueError, match="100"):
        drawthings_grpc.encode_mask_to_ccv_tensor(tiny_mask)

    rgba = Image.new("RGBA", (128, 128), (255, 255, 255, 0))
    for x in range(20, 40):
        for y in range(20, 40):
            rgba.putpixel((x, y), (0, 0, 0, 255))  # 400 active pixels in alpha!
    mask_bytes = drawthings_grpc.encode_mask_to_ccv_tensor(rgba)
    assert len(mask_bytes) == 68 + 128 * 128
    u8 = np.frombuffer(mask_bytes[68:], dtype=np.uint8)
    assert int((u8 == 2).sum()) == 400
    assert set(np.unique(u8).tolist()) == {0, 2}


# ---------------------------------------------------------------------------
# 5. TLS Root CA + Selective Insecure Retry (including wrapped WRONG_VERSION_NUMBER regression)
# ---------------------------------------------------------------------------


def test_open_grpc_channel_selective_insecure_retry(monkeypatch):
    calls = []

    class FakeGrpc:
        class StatusCode:
            UNAVAILABLE = "UNAVAILABLE"

        class RpcError(Exception):
            pass

        @staticmethod
        def ssl_channel_credentials(root_certificates=None):
            return ("ssl_creds", root_certificates)

        @staticmethod
        def secure_channel(target, creds, options=None):
            calls.append(("secure", target))
            return types.SimpleNamespace(target=target, mode="secure", close=lambda: None)

        @staticmethod
        def insecure_channel(target, options=None):
            calls.append(("insecure", target))
            return types.SimpleNamespace(target=target, mode="insecure", close=lambda: None)

    monkeypatch.setattr(drawthings_grpc, "grpc", FakeGrpc)

    # 1. TLS channel built with Root CA
    ch = drawthings_grpc._open_grpc_channel("workstation.local", 7859, use_tls=True)
    assert ch.mode == "secure"

    # Regression check for `_should_retry_insecure`:
    # grpcio wraps WRONG_VERSION_NUMBER inside "failed to connect to all addresses"
    wrapped_tls = RuntimeError(
        "failed to connect to all addresses; last error: UNKNOWN: ipv4:127.0.0.1:7859: "
        "Tls handshake failed (TSI_PROTOCOL_FAILURE): SSL_ERROR_SSL: WRONG_VERSION_NUMBER"
    )
    assert drawthings_grpc._should_retry_insecure(wrapped_tls) is True
    assert drawthings_grpc._should_retry_insecure(RuntimeError("Connection refused")) is False
    assert (
        drawthings_grpc._should_retry_insecure(
            RuntimeError("failed to connect to all addresses; tcp dial timeout")
        )
        is False
    )

    # 2. echo_drawthings_grpc retries insecure ONLY on TLS/SSL error, never masks ConnectionRefusedError
    seen_tls_flags = []

    def fake_echo_tls_err(host, port, *, shared_secret=None, use_tls=True, timeout=2.0):
        seen_tls_flags.append(use_tls)
        if use_tls:
            raise wrapped_tls
        return {"message": "ok", "files": [], "override": {}, "transport": "insecure"}

    monkeypatch.setattr(drawthings_grpc, "_echo_once", fake_echo_tls_err)
    out = drawthings_grpc.echo_drawthings_grpc("workstation.local", 7859)
    assert out["transport"] == "insecure"
    assert seen_tls_flags == [True, False]

    seen_tls_flags.clear()

    def fake_refused(host, port, *, shared_secret=None, use_tls=True, timeout=2.0):
        seen_tls_flags.append(use_tls)
        raise RuntimeError("Connection refused")

    monkeypatch.setattr(drawthings_grpc, "_echo_once", fake_refused)
    with pytest.raises(RuntimeError, match="Connection refused"):
        drawthings_grpc.echo_drawthings_grpc("workstation.local", 7859)
    assert seen_tls_flags == [True]


# ---------------------------------------------------------------------------
# 6. gRPC-first HTTP Fallback Guardrails
# ---------------------------------------------------------------------------


def test_generate_on_drawthings_grpc_first_and_strict_fallback(monkeypatch, tmp_path):
    out_p = tmp_path / "panel.png"
    eng = _make_dt_engine()

    # gRPC succeeds -> HTTP never touched
    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings_grpc",
        lambda **kw: {"path": str(out_p), "elapsed_sec": 0.2},
    )
    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_http_url",
        lambda *a, **k: pytest.fail("HTTP fallback should not run when gRPC succeeds"),
    )
    p = drawthings_client.generate_on_drawthings(
        prompt="cat",
        width=512,
        height=512,
        engine=eng,
        out_path=out_p,
    )
    assert p == out_p

    # gRPC raises DrawThingsGrpcUnavailableError -> HTTP fallback runs via urllib
    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings_grpc",
        lambda **kw: (_ for _ in ()).throw(
            drawthings_grpc.DrawThingsGrpcUnavailableError("unreachable")
        ),
    )
    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_http_url",
        lambda *a, **k: "http://workstation.local:7860",
    )
    png_buf = io.BytesIO()
    Image.new("RGB", (512, 512), (20, 40, 80)).save(png_buf, format="PNG")
    b64 = base64.b64encode(png_buf.getvalue()).decode()

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"images": [b64]}).encode("utf-8")

    monkeypatch.setattr(drawthings_client.urllib.request, "urlopen", lambda req, timeout=300: _FakeResp())
    p2 = drawthings_client.generate_on_drawthings(
        prompt="cat",
        width=512,
        height=512,
        engine=eng,
        out_path=out_p,
    )
    assert p2.is_file()

    # gRPC raises RuntimeError (non-transport) -> NO HTTP fallback!
    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings_grpc",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("OOM in stream")),
    )
    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_http_url",
        lambda *a, **k: pytest.fail("HTTP fallback MUST NOT run on non-unavailable errors"),
    )
    with pytest.raises(RuntimeError, match="OOM in stream"):
        drawthings_client.generate_on_drawthings(
            prompt="cat",
            width=512,
            height=512,
            engine=eng,
            out_path=out_p,
        )


# ---------------------------------------------------------------------------
# 7. _GRPC_ENDPOINT_CACHE Invalidation Regression
# ---------------------------------------------------------------------------


def test_grpc_endpoint_cache_invalidation_regression(monkeypatch, tmp_path):
    with drawthings_grpc._GRPC_CACHE_LOCK:
        drawthings_grpc._GRPC_ENDPOINT_CACHE.clear()

    eng = _make_dt_engine("dt_cache_test", "workstation.local:7859")
    norm_key = drawthings_grpc.normalize_engine_key(eng)

    with drawthings_grpc._GRPC_CACHE_LOCK:
        drawthings_grpc._GRPC_ENDPOINT_CACHE[norm_key] = {
            "ts": time.monotonic(),
            "data": {
                "host_id": norm_key,
                "host": "workstation.local",
                "port": 7859,
                "transport": "tls",
                "url": "grpc+tls://workstation.local:7859",
                "shared_secret_missing": False,
                "inventory": {"models": [], "files": []},
            },
        }

    ckpt = tmp_path / "custom_lora.ckpt"
    ckpt.write_bytes(b"weights" * 32)

    exist_calls = [0]

    def fake_files_exist(host, port=7859, filenames=None, **_kw):
        exist_calls[0] += 1
        fname = (filenames or [""])[0]
        return {fname: exist_calls[0] > 1}

    class FakeChan:
        def stream_stream(self, *a, **k):
            def _call(req_iter, timeout=None):
                for _req in req_iter:
                    yield (
                        drawthings_grpc._pb_varint_field(1, 1, emit_zero=True)
                        + drawthings_grpc._pb_varint_field(2, len(ckpt.read_bytes()))
                    )
                    break
            return _call

        def close(self):
            return None

    monkeypatch.setattr(drawthings_grpc, "files_exist_on_drawthings_grpc", fake_files_exist)
    monkeypatch.setattr(drawthings_grpc, "_open_grpc_channel", lambda *a, **k: FakeChan())

    try:
        res = drawthings_grpc.upload_file_to_drawthings_grpc(
            ckpt,
            host="auto",
            engine=eng,
            skip_if_exists=True,
        )
        assert res["ok"] is True
        assert res["verified"] is True
        with drawthings_grpc._GRPC_CACHE_LOCK:
            assert norm_key not in drawthings_grpc._GRPC_ENDPOINT_CACHE
            assert "ts" not in drawthings_grpc._GRPC_ENDPOINT_CACHE
            assert "data" not in drawthings_grpc._GRPC_ENDPOINT_CACHE
    finally:
        with drawthings_grpc._GRPC_CACHE_LOCK:
            drawthings_grpc._GRPC_ENDPOINT_CACHE.clear()


# ---------------------------------------------------------------------------
# 8. Tailscale Peer Discovery
# ---------------------------------------------------------------------------


def test_tailscale_peer_discovery_prunes_mullvad_and_cgnat(monkeypatch):
    cgnat_prefix = "100."
    mock_status = {
        "Self": {
            "HostName": "workstation",
            "DNSName": "workstation.tailnet.ts.net.",
            "OS": "linux",
            "Online": True,
            "CurAddr": "192.168.1.44:41641",
            "TailscaleIPs": [f"{cgnat_prefix}88.1.2"],
        },
        "Peer": {
            "node-mullvad": {
                "HostName": "us-lax-wg",
                "DNSName": "us-lax-wg.mullvad.ts.net.",
                "OS": "linux",
                "Online": True,
                "TailscaleIPs": [f"{cgnat_prefix}99.1.2"],
            },
            "node-tablet": {
                "HostName": "studio-tablet",
                "DNSName": "studio-tablet.tailnet.ts.net.",
                "OS": "iOS",
                "Online": True,
                "Addrs": ["192.168.1.99:41641", f"{cgnat_prefix}77.2.3:41641"],
                "TailscaleIPs": [f"{cgnat_prefix}77.2.3"],
            },
        },
    }
    monkeypatch.setattr(drawthings_client, "load_tailscale_status_json", lambda **_k: mock_status)
    hosts = drawthings_client.discover_tailscale_peer_hosts(
        match_tokens=("studio-tablet",),
        os_match="iOS",
    )
    assert "studio-tablet.tailnet.ts.net" in hosts
    assert "192.168.1.99" in hosts
    assert all("mullvad.ts.net" not in h for h in hosts)
    assert all(not h.startswith("100.") for h in hosts)


# ---------------------------------------------------------------------------
# 9. Model-Family Knob Guards
# ---------------------------------------------------------------------------


def test_model_family_knob_guards():
    # 1. SDXL Lightning -> clamped CFG <= 2.5 & steps <= 8
    g1 = drawthings_client.normalize_drawthings_knobs(
        model="nova_anime_xl.ckpt",
        loras=[{"file": "sdxl_lightning_8_step_lora_f16.ckpt", "weight": 1.0}],
        steps=28,
        cfg_scale=7.0,
    )
    assert g1["has_lightning"] is True
    assert g1["steps"] <= 8
    assert g1["cfg_scale"] <= 2.5

    # 2. V-pred SDXL -> Euler A Trailing, CFG >= 2.0, steps >= 12
    g2 = drawthings_client.normalize_drawthings_knobs(
        model="wai_shuffle_noob_v_pred.ckpt",
        sampler="DPM++ 2M AYS",
        steps=6,
        cfg_scale=1.0,
    )
    assert g2["is_vpred_sdxl"] is True
    assert g2["sampler"] == "Euler A Trailing"
    assert g2["cfg_scale"] >= 2.0
    assert g2["steps"] >= 12

    # 3. Qwen Image 2.1 -> CFG <= 2.0, shift >= 2.5, steps <= 12
    g3 = drawthings_client.normalize_drawthings_knobs(
        model="qwen_image_2.1_turbo_q8p.ckpt",
        steps=30,
        cfg_scale=7.0,
        shift=1.0,
    )
    assert g3["is_qwen21"] is True
    assert g3["cfg_scale"] <= 2.0
    assert g3["shift"] >= 2.5
    assert g3["steps"] <= 12

    # 4. Z-Image -> CFG <= 1.2, steps <= 12, shift in (1.2, 5.0]
    g4 = drawthings_client.normalize_drawthings_knobs(
        model="z_image_turbo_1.0_q8p.ckpt",
        steps=28,
        cfg_scale=6.0,
    )
    assert g4["is_zimage_turbo"] is True
    assert g4["cfg_scale"] <= 1.2
    assert g4["steps"] <= 12

    # 5. Standard SDXL -> restores CFG >= 2.0 & steps >= 12
    g5 = drawthings_client.normalize_drawthings_knobs(
        model="nova_anime_xl.ckpt",
        steps=4,
        cfg_scale=1.0,
        clip_skip=2,
    )
    assert g5["cfg_scale"] >= 2.0
    assert g5["steps"] >= 12

    # force_raw_knobs=True bypasses clamping
    raw = drawthings_client.normalize_drawthings_knobs(
        model="z_image_turbo_1.0_q8p.ckpt",
        steps=40,
        cfg_scale=9.5,
        force_raw_knobs=True,
    )
    assert raw["steps"] == 40
    assert raw["cfg_scale"] == 9.5


# ---------------------------------------------------------------------------
# 10. VIDEO_MODEL_VERSIONS Filtering
# ---------------------------------------------------------------------------


def test_video_model_filtering_and_default_selection():
    assert drawthings_grpc.is_video_model_spec({"version": "wan_v2.1_14b", "file": "wan2.1.ckpt"})
    assert not drawthings_grpc.is_video_model_spec({"version": "sdxl_base_v0.9", "file": "nova.ckpt"})
    inv = {
        "models": [
            {"file": "wan2.1_14b.ckpt", "version": "wan_v2.1_14b"},
            {"file": "svd_xt.ckpt", "version": "svd_i2v"},
            {"file": "nova_anime_xl_v10.ckpt", "version": "sdxl_base_v0.9"},
        ],
        "files": ["wan2.1_14b.ckpt", "svd_xt.ckpt", "nova_anime_xl_v10.ckpt"],
    }
    stills = drawthings_grpc.get_still_image_models(inv)
    assert [m["file"] for m in stills] == ["nova_anime_xl_v10.ckpt"]
    assert drawthings_grpc.pick_default_model_from_inventory(inv) == "nova_anime_xl_v10.ckpt"


# ---------------------------------------------------------------------------
# 11. PACK_MODEL_SPECS + Inventory Enrichment + MetadataOverride
# ---------------------------------------------------------------------------


def test_pack_model_specs_enrichment_and_metadata_override():
    inv = {
        "models": [],
        "loras": [],
        "control_nets": [],
        "files": [
            "z_image_turbo_1.0_q8p.ckpt",
            "qwen_3_vl_4b_instruct_q8p.ckpt",
            "flux_1_vae_f16.ckpt",
            "fooocus_inpaint_v2.6_lora_q8p.ckpt",
        ],
    }
    drawthings_grpc._enrich_inventory_from_files(inv)
    assert any(m["file"] == "z_image_turbo_1.0_q8p.ckpt" for m in inv["models"])
    assert any(lr["file"] == "fooocus_inpaint_v2.6_lora_q8p.ckpt" for lr in inv["loras"])

    # Community model triggers auto MetadataOverride protobuf bytes
    comm_model = "wai_shuffle_noob_v_pred_2.0_q8p.ckpt"
    ovr_bytes = drawthings_grpc.build_auto_metadata_override(
        model=comm_model,
        loras=[{"file": "sdxl_lightning_8_step_lora_f16.ckpt", "weight": 0.9}],
    )
    assert isinstance(ovr_bytes, bytes) and len(ovr_bytes) > 10


# ---------------------------------------------------------------------------
# 12. HuggingFace Model ID Remapping
# ---------------------------------------------------------------------------


def test_remap_hf_model_id():
    inv = {
        "models": [{"file": "qwen_image_2.1_turbo_q8p.ckpt"}],
        "files": ["qwen_image_2.1_turbo_q8p.ckpt"],
    }
    mapped = drawthings_client.remap_hf_model_id("abenzerps/Qwen-Image-2.1-Uncensored", inv)
    assert mapped == "qwen_image_2.1_turbo_q8p.ckpt"
    assert drawthings_client.remap_hf_model_id("nova_anime_xl_v10.ckpt", inv) == "nova_anime_xl_v10.ckpt"


# ---------------------------------------------------------------------------
# 13 & 22. Prompt Compiler (SDXL/Pony, Qwen 2.1 Kontext, Z-Image, Ref Labels)
# ---------------------------------------------------------------------------


def test_compile_drawthings_prompt_by_family_and_ref_labels():
    preset = {
        "id": "hana",
        "name": "Hana",
        "chunk1_identity": "1girl, short silver hair, amber eyes",
        "chunk2_wardrobe": "navy blazer, pleated skirt",
        "chunk3_accessories": "round glasses",
        "negative_prompt": "twintails",
    }

    # SDXL injects DNA + quality prefix + negative prompt
    sdxl_pos, sdxl_neg = drawthings_client.compile_drawthings_prompt(
        positive="hana sitting at desk, holding coffee cup",
        model_name="nova_anime_xl_v10.ckpt",
        cast=[preset],
    )
    assert "masterpiece" in sdxl_pos
    assert "short silver hair" in sdxl_pos
    assert "navy blazer" in sdxl_pos
    assert "twintails" in sdxl_neg

    # Wardrobe override suppresses default blazer/skirt
    w_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="hana wearing red hoodie sitting on bench",
        model_name="nova_anime_xl_v10.ckpt",
        cast=[preset],
    )
    assert "navy blazer" not in w_pos

    # Qwen 2.1 with 2 reference images emits anti-split-screen instructions & labels
    qw_pos, qw_neg = drawthings_client.compile_drawthings_prompt(
        positive="Both characters debating across a wooden table",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        cast=[preset],
        has_references=True,
        reference_labels=["Hana (left)", "Kenji (right)"],
    )
    assert "composite reference plate" in qw_pos.lower()
    assert "Hana (left)" in qw_pos
    assert "split screen" in qw_neg.lower()

    # Environment panel preserves prose cleanly without Booru character DNA
    env_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="A rainy Tokyo alley lit by neon signs.",
        panel_type="environment",
        model_name="z_image_turbo_1.0_q8p.ckpt",
    )
    assert env_pos == "A rainy Tokyo alley lit by neon signs."


# ---------------------------------------------------------------------------
# 14. Batch Slot Grouping Planner
# ---------------------------------------------------------------------------


def test_plan_drawthings_batch_slot_order():
    slots = [
        {"slot_id": "s1", "model": "qwen_image_2.1_turbo_q8p.ckpt"},
        {"slot_id": "s2", "model": "nova.ckpt"},
        {"slot_id": "s3", "model": "qwen_image_2.1_turbo_q8p.ckpt"},
        {"slot_id": "s4", "model": "nova.ckpt"},
    ]
    ordered = drawthings_client.plan_drawthings_batch_slot_order(slots)
    models_order = [s["model"] for s in ordered]
    # Non-Qwen models grouped before Qwen 2.1 to minimize Metal checkpoint swaps
    assert models_order == [
        "nova.ckpt",
        "nova.ckpt",
        "qwen_image_2.1_turbo_q8p.ckpt",
        "qwen_image_2.1_turbo_q8p.ckpt",
    ]


# ---------------------------------------------------------------------------
# 15. Kontext 2-4 Ref Composite Plate & Turnaround Crop
# ---------------------------------------------------------------------------


def test_kontext_composite_plate_and_turnaround_crop(tmp_path):
    r1 = tmp_path / "ref1.png"
    r2 = tmp_path / "ref2.png"
    r3 = tmp_path / "ref3.png"
    Image.new("RGB", (300, 400), (200, 50, 50)).save(r1)
    Image.new("RGB", (300, 400), (50, 200, 50)).save(r2)
    Image.new("RGB", (300, 400), (50, 50, 200)).save(r3)

    rw, rh = drawthings_grpc._compute_kontext_ref_size(r1, max_side=448)
    assert rw % 64 == 0 and rh % 64 == 0 and max(rw, rh) <= 448

    plate2 = drawthings_grpc._build_kontext_composite_ref_image([r1, r2])
    assert plate2.size == (512, 256)

    plate3 = drawthings_grpc._build_kontext_composite_ref_image([r1, r2, r3])
    assert plate3.size == (512, 512)

    sheet_path = tmp_path / "hero_sheet.png"
    sheet = Image.new("RGB", (900, 600), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    d.rectangle([80, 60, 220, 540], fill=(30, 40, 90))
    d.rectangle([380, 60, 520, 540], fill=(40, 90, 40))
    d.rectangle([680, 60, 820, 540], fill=(90, 40, 40))
    sheet.save(sheet_path)

    cropped_p = drawthings_grpc.extract_single_subject_ref_for_kontext(
        sheet_path, tmp_path / "cache", portrait_only=True
    )
    assert cropped_p != sheet_path
    assert cropped_p.is_file()
    with Image.open(cropped_p) as cim:
        assert cim.width < 400


# ---------------------------------------------------------------------------
# 16. GPU Mutex, Cooldowns, & Wedged Engine Tracking
# ---------------------------------------------------------------------------


def test_gpu_mutex_cooldown_and_wedged_ttl():
    key = "dt_mutex_unit"
    drawthings_client.clear_drawthings_wedged(key)
    drawthings_client.clear_drawthings_last_render(key)

    held = []

    def _worker():
        with drawthings_client.acquire_drawthings_render_lock(key):
            held.append("in")
            time.sleep(0.05)
            held.append("out")

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert held == ["in", "out", "in", "out"]

    assert (
        drawthings_client.compute_drawthings_cooldown_ms(
            "nova.ckpt", "qwen_image_2.1.ckpt", use_cooldown=True
        )
        >= 3000
    )
    assert (
        drawthings_client.compute_drawthings_cooldown_ms(
            "qwen_image_2.1.ckpt", "qwen_image_2.1.ckpt", use_cooldown=True
        )
        >= 1500
    )
    assert (
        drawthings_client.compute_drawthings_cooldown_ms(
            "nova.ckpt", "qwen.ckpt", use_cooldown=False
        )
        == 0
    )

    assert drawthings_client.is_drawthings_wedge_error(RuntimeError("stalled mid-render"))
    assert not drawthings_client.is_drawthings_wedge_error(ValueError("bad prompt"))

    drawthings_client.mark_drawthings_wedged(key, "stalled mid-render")
    w = drawthings_client.get_drawthings_wedged_state(key)
    assert w["wedged"] is True and w["reason"] == "stalled mid-render"

    # Simulate 30m TTL expiry
    with drawthings_client._WEDGED_LOCK:
        drawthings_client._DRAWTHINGS_WEDGED_INFO[key]["at"] = (
            time.time() - drawthings_client._DRAWTHINGS_WEDGED_TTL_SEC - 10
        )
    assert drawthings_client.get_drawthings_wedged_state(key)["wedged"] is False


# ---------------------------------------------------------------------------
# 17. Stall Watchdog & Active Stream Cancellation
# ---------------------------------------------------------------------------


def test_stall_watchdog_and_active_stream_cancellation(monkeypatch, tmp_path):
    eng = _make_dt_engine("dt_watchdog", "workstation.local:7859")
    cancel_calls = [0]
    gate = threading.Event()

    class BlockingStream:
        def __iter__(self):
            return self

        def __next__(self):
            gate.wait(timeout=2.0)
            raise RuntimeError("cancelled by watchdog")

        def cancel(self):
            cancel_calls[0] += 1
            gate.set()

    class FakeChan:
        def unary_stream(self, *a, **k):
            return lambda req, timeout=None: BlockingStream()

        def close(self):
            return None

    monkeypatch.setattr(
        drawthings_grpc,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **k: {
            "host": "workstation.local",
            "port": 7859,
            "transport": "tls",
            "url": "grpc+tls://workstation.local:7859",
            "shared_secret_missing": False,
            "model": "nova.ckpt",
            "inventory": {
                "models": [{"file": "nova.ckpt", "version": "sdxl_base_v0.9"}],
                "files": ["nova.ckpt"],
            },
        },
    )
    monkeypatch.setattr(drawthings_grpc, "_open_grpc_channel", lambda *a, **k: FakeChan())

    with pytest.raises(RuntimeError, match="stalled with no progress"):
        drawthings_grpc.generate_on_drawthings_grpc(
            prompt="test",
            width=512,
            height=512,
            engine=eng,
            out_path=tmp_path / "out.png",
            first_signpost_timeout=0.15,
            step_stall_timeout=1.0,
        )
    assert cancel_calls[0] >= 1

    dummy_stream = MagicMock()
    norm = drawthings_grpc.normalize_engine_key(eng)
    with drawthings_grpc._ACTIVE_GRPC_STREAMS_LOCK:
        drawthings_grpc._ACTIVE_GRPC_STREAMS.add(dummy_stream)
        drawthings_grpc._ACTIVE_GRPC_STREAMS_BY_HOST.setdefault(norm, set()).add(dummy_stream)
    try:
        cancelled_n = drawthings_grpc.cancel_active_grpc_streams_for_host(norm)
        assert cancelled_n == 1
        dummy_stream.cancel.assert_called_once()
    finally:
        with drawthings_grpc._ACTIVE_GRPC_STREAMS_LOCK:
            drawthings_grpc._ACTIVE_GRPC_STREAMS.clear()
            drawthings_grpc._ACTIVE_GRPC_STREAMS_BY_HOST.clear()


# ---------------------------------------------------------------------------
# 18. HTTP img2img & Fooocus Inpaint Swap
# ---------------------------------------------------------------------------


def test_http_inpaint_fooocus_lora_swap(monkeypatch, tmp_path):
    eng = _make_dt_engine("dt_http_inpaint", "http://workstation.local:7860")
    panel = tmp_path / "panel.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (512, 512), (25, 35, 45)).save(panel)
    m_im = Image.new("L", (512, 512), 0)
    for x in range(100, 150):
        for y in range(100, 150):
            m_im.putpixel((x, y), 255)
    m_im.save(mask)

    captured_payloads = []
    png_buf = io.BytesIO()
    Image.new("RGB", (512, 512), (99, 88, 77)).save(png_buf, format="PNG")
    b64 = base64.b64encode(png_buf.getvalue()).decode()

    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_http_url",
        lambda *a, **k: "http://workstation.local:7860",
    )

    class _FakeResp:
        def __init__(self, payload_obj):
            self._obj = payload_obj

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self._obj).encode("utf-8")

    def fake_urlopen(req, timeout=300):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/sdapi/v1/options"):
            return _FakeResp({"model": "nova_anime_xl_v10.ckpt"})
        body = json.loads(req.data.decode("utf-8"))
        captured_payloads.append(body)
        return _FakeResp({"images": [b64]})

    monkeypatch.setattr(drawthings_client.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, **_kw: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            protocol="http",
            url="http://workstation.local:7860",
            active_model="nova_anime_xl_v10.ckpt",
            models=["nova_anime_xl_v10.ckpt"],
            inventory={
                "models": [{"file": "nova_anime_xl_v10.ckpt", "version": "sdxl_base_v0.9"}],
                "files": ["nova_anime_xl_v10.ckpt", "fooocus_inpaint_v2.6_lora_q8p.ckpt"],
            },
        ),
    )
    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings_grpc",
        lambda **kw: (_ for _ in ()).throw(
            drawthings_grpc.DrawThingsGrpcUnavailableError("prefer http test")
        ),
    )
    adapter = drawthings_client.DrawThingsGrpcAdapter()
    res = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="job_inp",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_inp",
            chunks=("1girl", "", "", ""),
            init_image_path=panel,
            mask_path=mask,
            prompt="fix hand",
            model="nova_anime_xl_v10.ckpt",
            width=512,
            height=512,
            out_path=tmp_path / "inpainted.png",
            loras=[{"file": "style_lora.ckpt", "weight": 0.5}],
            is_masked=True,
        ),
    )
    assert res.image_path.is_file()
    assert len(captured_payloads) == 1
    assert any(
        lora["file"] == "fooocus_inpaint_v2.6_lora_q8p.ckpt"
        for lora in captured_payloads[0]["loras"]
    )
    assert len(captured_payloads[0]["loras"]) == 2


# ---------------------------------------------------------------------------
# 19. Probe Multi-Engine + Shared Secret Missing
# ---------------------------------------------------------------------------


def test_probe_drawthings_secret_missing_and_ready(monkeypatch):
    eng = _make_dt_engine("dt_secret", "workstation.local:7859")
    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **k: {
            "host": "workstation.local",
            "port": 7859,
            "url": "grpc+tls://workstation.local:7859",
            "shared_secret_missing": True,
            "model": None,
            "inventory": {"models": [], "files": []},
        },
    )
    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_http_url",
        lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no http")),
    )
    pr_secret = drawthings_client.probe_drawthings(eng)
    assert isinstance(pr_secret, EngineProbeResult)
    assert pr_secret.online is False
    assert pr_secret.shared_secret_missing is True

    monkeypatch.setattr(
        drawthings_client,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **k: {
            "host": "workstation.local",
            "port": 7859,
            "url": "grpc+tls://workstation.local:7859",
            "shared_secret_missing": False,
            "model": "nova.ckpt",
            "inventory": {
                "models": [{"file": "nova.ckpt", "version": "sdxl_base_v0.9"}],
                "loras": [],
                "files": ["nova.ckpt"],
            },
        },
    )
    pr_ok = drawthings_client.probe_drawthings(eng)
    assert pr_ok.online is True
    assert pr_ok.protocol == "grpc"
    assert "nova.ckpt" in pr_ok.models


# ---------------------------------------------------------------------------
# 20. FilesExist & Upload Validation
# ---------------------------------------------------------------------------


def test_upload_validation_and_skip_if_exists(monkeypatch, tmp_path):
    bad_ext = tmp_path / "not_a_model.safetensors"
    bad_ext.write_bytes(b"123")
    with pytest.raises(ValueError, match="only allows .ckpt"):
        drawthings_grpc.upload_file_to_drawthings_grpc(bad_ext)

    good_ckpt = tmp_path / "ok.ckpt"
    good_ckpt.write_bytes(b"ckpt-data")
    monkeypatch.setattr(
        drawthings_grpc,
        "discover_drawthings_grpc_endpoint",
        lambda *a, **k: {
            "host": "workstation.local",
            "port": 7859,
            "transport": "tls",
            "url": "grpc+tls://workstation.local:7859",
            "shared_secret_missing": False,
        },
    )
    monkeypatch.setattr(
        drawthings_grpc,
        "files_exist_on_drawthings_grpc",
        lambda *a, **k: {"ok.ckpt": True},
    )
    res = drawthings_grpc.upload_file_to_drawthings_grpc(good_ckpt, skip_if_exists=True)
    assert res["ok"] is True and res["skipped"] is True


# ---------------------------------------------------------------------------
# 21. DrawThingsGrpcAdapter Protocol Integration
# ---------------------------------------------------------------------------


def test_drawthings_grpc_adapter_protocol(monkeypatch, tmp_path):
    eng = _make_dt_engine("dt_proto", "workstation.local:7859")
    adapter = drawthings_client.DrawThingsGrpcAdapter()

    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, force_refresh=False: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            protocol="grpc",
            url="grpc+tls://workstation.local:7859",
            active_model="nova_anime_xl_v10.ckpt",
            models=["nova_anime_xl_v10.ckpt"],
            inventory={"models": [{"file": "nova_anime_xl_v10.ckpt"}], "files": ["nova_anime_xl_v10.ckpt"]},
        ),
    )
    pr = adapter.probe(eng)
    assert pr.status == "online"
    assert pr.models == ["nova_anime_xl_v10.ckpt"]

    out_p = tmp_path / "rendered.png"

    def fake_gen(**kw):
        Image.new("RGB", (512, 512), (40, 120, 200)).save(out_p)
        return out_p

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", fake_gen)
    res = adapter.render_panel(
        eng,
        AdapterRenderRequest(
            job_id="job_proto",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_proto",
            chunks=("test character", "", "", ""),
            prompt="test character",
            width=512,
            height=512,
            out_path=out_p,
        ),
    )
    assert res.image_path == out_p and out_p.is_file()

    inpaint_out = tmp_path / "inpainted.png"
    panel_src = tmp_path / "src.png"
    mask_src = tmp_path / "mask.png"
    Image.new("RGB", (512, 512), (10, 10, 10)).save(panel_src)
    m_im = Image.new("L", (512, 512), 0)
    for x in range(100, 120):
        for y in range(100, 120):
            m_im.putpixel((x, y), 255)
    m_im.save(mask_src)

    monkeypatch.setattr(
        drawthings_client,
        "inpaint_on_drawthings",
        lambda **kw: (
            Image.new("RGB", (512, 512), (80, 90, 100)).save(inpaint_out) or inpaint_out
        ),
    )
    ires = adapter.inpaint_panel(
        eng,
        AdapterInpaintRequest(
            job_id="job_inp_proto",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id="ren_inp_proto",
            chunks=("clean hand", "", "", ""),
            init_image_path=panel_src,
            mask_path=mask_src,
            prompt="clean hand",
            width=512,
            height=512,
            out_path=inpaint_out,
        ),
    )
    assert ires.image_path == inpaint_out and inpaint_out.is_file()


def test_drawthings_adapter_does_not_wedge_when_cancelled(monkeypatch, tmp_path):
    eng = _make_dt_engine("dt_cancel_nowedge", "workstation.local:7859")
    drawthings_client.clear_drawthings_wedged(eng.id)
    adapter = drawthings_client.DrawThingsGrpcAdapter()

    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, **_kw: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            protocol="grpc",
            url="grpc+tls://workstation.local:7859",
            active_model="nova.ckpt",
            models=["nova.ckpt"],
            inventory={"models": [{"file": "nova.ckpt"}], "files": ["nova.ckpt"]},
        ),
    )

    cancel_ev = threading.Event()
    cancel_ev.set()

    monkeypatch.setattr(
        drawthings_client,
        "generate_on_drawthings",
        lambda **kw: (_ for _ in ()).throw(
            RuntimeError("Draw Things gRPC returned 0 generated image tensors")
        ),
    )
    with pytest.raises(RuntimeError, match="0 generated image tensors"):
        adapter.render_panel(
            eng,
            AdapterRenderRequest(
                job_id="job_c_ren",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_c",
                chunks=("1girl", "", "", ""),
                prompt="1girl",
                width=512,
                height=512,
                out_path=tmp_path / "cancelled_render.png",
                cancel_event=cancel_ev,
            ),
        )
    assert drawthings_client.get_drawthings_wedged_state(eng.id)["wedged"] is False

    panel_src = tmp_path / "src_c.png"
    mask_src = tmp_path / "mask_c.png"
    Image.new("RGB", (512, 512), (10, 10, 10)).save(panel_src)
    m_im = Image.new("L", (512, 512), 0)
    for x in range(100, 120):
        for y in range(100, 120):
            m_im.putpixel((x, y), 255)
    m_im.save(mask_src)

    monkeypatch.setattr(
        drawthings_client,
        "inpaint_on_drawthings",
        lambda **kw: (_ for _ in ()).throw(
            RuntimeError("Draw Things gRPC returned 0 generated image tensors")
        ),
    )
    with pytest.raises(RuntimeError, match="0 generated image tensors"):
        adapter.inpaint_panel(
            eng,
            AdapterInpaintRequest(
                job_id="job_c_inp",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_ci",
                chunks=("clean hand", "", "", ""),
                init_image_path=panel_src,
                mask_path=mask_src,
                prompt="clean hand",
                width=512,
                height=512,
                out_path=tmp_path / "cancelled_inpaint.png",
                cancel_event=cancel_ev,
                is_masked=True,
            ),
        )
    assert drawthings_client.get_drawthings_wedged_state(eng.id)["wedged"] is False

    # Uncancelled 0-tensor error still marks engine wedged=True
    uncancelled_ev = threading.Event()
    with pytest.raises(RuntimeError, match="0 generated image tensors"):
        adapter.render_panel(
            eng,
            AdapterRenderRequest(
                job_id="job_u_ren",
                project_slug="demo",
                page_number=1,
                slot_id="s1",
                panel_id="p1_s1",
                render_id="ren_u",
                chunks=("1girl", "", "", ""),
                prompt="1girl",
                width=512,
                height=512,
                out_path=tmp_path / "uncancelled_render.png",
                cancel_event=uncancelled_ev,
            ),
        )
    assert drawthings_client.get_drawthings_wedged_state(eng.id)["wedged"] is True
    drawthings_client.clear_drawthings_wedged(eng.id)


def test_compile_drawthings_prompt_structural_identity_and_anticlone() -> None:
    """Track 4: avoid 1girl on creatures, guard 2-char panels against clones/crowds, keep Qwen non-ref DNA."""
    cast = {
        "wolf": {
            "id": "wolf",
            "name": "Wolf",
            "chunk1_identity": "large grey wolf, yellow eyes, furry beast",
        },
        "red": {
            "id": "red",
            "name": "Red",
            "chunk1_identity": "young girl, blonde hair, red hooded cloak",
        },
    }

    # 1. Non-human creature solo gets 'solo' and never '1girl'
    wolf_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="no humans, Wolf sprinting along cobblestone forest path",
        negative="",
        panel_type="character",
        model_name="hassaku_xl_illustrious_v3.ckpt",
        cast=cast,
        character_profile_ids=["wolf"],
    )
    assert "solo" in wolf_pos.lower()
    assert "1girl" not in wolf_pos.lower()

    # 2. Multi-char panel (Red + Wolf) adds anti-crowd / anti-clone negatives unless crowd requested
    _, two_neg = drawthings_client.compile_drawthings_prompt(
        positive="Red and Wolf facing each other in cottage",
        negative="",
        panel_type="character",
        model_name="hassaku_xl_illustrious_v3.ckpt",
        cast=cast,
        character_profile_ids=["red", "wolf"],
    )
    assert "crowd" in two_neg.lower()
    assert "clones" in two_neg.lower()
    assert "split screen" in two_neg.lower()

    _, crowd_neg = drawthings_client.compile_drawthings_prompt(
        positive="Red facing a crowd of villagers in town square",
        negative="",
        panel_type="character",
        model_name="hassaku_xl_illustrious_v3.ckpt",
        cast=cast,
        character_profile_ids=["red", "wolf"],
    )
    assert "crowd," not in crowd_neg.lower()

    # 3. Qwen Image 2.1 keeps chunk1_identity DNA when has_references=False
    qwen_pos_noref, _ = drawthings_client.compile_drawthings_prompt(
        positive="Red walking along wooded trail",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_bf16.ckpt",
        cast=cast,
        character_profile_ids=["red"],
        has_references=False,
    )
    assert "red hooded cloak" in qwen_pos_noref.lower()


def test_compile_drawthings_prompt_multi_char_wardrobe_and_qwen_refs() -> None:
    """Track B: inject identity + missing wardrobes for up to 4 cast members even on Qwen 2.1."""
    goldilocks_cast = {
        "goldilocks": {
            "id": "goldilocks",
            "name": "Goldilocks",
            "chunk1_identity": "long wavy golden-blonde hair in two braids",
            "chunk2_wardrobe": "soft blue peasant dress with white apron, brown boots",
        },
        "papa_bear": {
            "id": "papa_bear",
            "name": "Papa Bear",
            "chunk1_identity": "large brown grizzly bear, broad build",
            "chunk2_wardrobe": "blue plaid vest over bare chest, simple trousers",
        },
        "mama_bear": {
            "id": "mama_bear",
            "name": "Mama Bear",
            "chunk1_identity": "medium brown grizzly bear, gentle rounded figure",
            "chunk2_wardrobe": "green checkered apron over a simple dress, shawl over shoulders",
        },
        "baby_bear": {
            "id": "baby_bear",
            "name": "Baby Bear",
            "chunk1_identity": "small compact brown grizzly cub, big round ears",
            "chunk2_wardrobe": "tiny red striped shirt, tiny brown overalls",
        },
    }

    # 1. 4-character Qwen 2.1 scene where prompt only describes Goldilocks's dress still injects all 3 bears' outfits + 4 identities
    qwen_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="Goldilocks wearing a blue peasant dress bowing toward three bears in cozy cottage",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        cast=goldilocks_cast,
        character_profile_ids=["goldilocks", "papa_bear", "mama_bear", "baby_bear"],
        has_references=False,
    )
    low = qwen_pos.lower()
    assert "blue plaid vest" in low
    assert "green checkered apron" in low
    assert "tiny red striped shirt" in low
    assert "big round ears" in low  # 4th cast member identity not dropped at [:2]
    assert "goldilocks wearing soft blue peasant dress" not in low

    # 2. Single-character attire override still suppresses default wardrobe
    override_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="Goldilocks wearing a winter cloak walking in woods",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        cast=goldilocks_cast,
        character_profile_ids=["goldilocks"],
        has_references=False,
    )
    assert "blue peasant dress" not in override_pos.lower()

    # 3. Explicit nude scene suppresses wardrobe injection
    nude_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="completely nude Goldilocks, Papa Bear, Mama Bear, Baby Bear in steam bathhouse",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        cast=goldilocks_cast,
        character_profile_ids=["goldilocks", "papa_bear", "mama_bear", "baby_bear"],
        has_references=False,
    )
    assert "blue plaid vest" not in nude_pos.lower()
    assert "blue peasant dress" not in nude_pos.lower()

    # 4. Multi-char single-ref Qwen prompt uses plural phrasing and preserves missing wardrobes
    ref_pos, _ = drawthings_client.compile_drawthings_prompt(
        positive="Goldilocks smiling with the bears in cottage room",
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        cast=goldilocks_cast,
        character_profile_ids=["goldilocks", "papa_bear", "mama_bear", "baby_bear"],
        has_references=True,
        reference_labels=["bears_ref"],
    )
    ref_low = ref_pos.lower()
    assert "exact same characters from the reference image" in ref_low
    assert "blue plaid vest" in ref_low
    assert "green checkered apron" in ref_low
    assert "tiny red striped shirt" in ref_low


def test_encode_image_to_ccv_tensor_supports_zero_one_pose_range() -> None:
    import numpy as np
    from PIL import Image

    from panelpress.adapters.drawthings_grpc import encode_image_to_ccv_tensor

    im = Image.new("RGB", (64, 64), (0, 0, 0))
    im.putpixel((0, 0), (255, 255, 255))

    neg_one = np.frombuffer(encode_image_to_ccv_tensor(im)[68:], dtype="<f2").reshape(64, 64, 3)
    assert float(neg_one[1, 1, 0]) == -1.0
    assert float(neg_one[0, 0, 0]) == 1.0

    zero_one = np.frombuffer(
        encode_image_to_ccv_tensor(im, zero_one=True)[68:], dtype="<f2"
    ).reshape(64, 64, 3)
    assert float(zero_one[1, 1, 0]) == 0.0
    assert float(zero_one[0, 0, 0]) == 1.0


def test_compile_drawthings_prompt_strips_layout_meta_and_recognizes_painterly_styles() -> None:
    pos, neg = drawthings_client.compile_drawthings_prompt(
        positive=(
            "Diptych split-screen: Stacked close-up inset: Sofia leans in, "
            "floating inset of Lucas, whisper-balloon hovering, speech bubble, "
            "small corner teaser inset: raindrops on glass"
        ),
        negative="",
        panel_type="character",
        model_name="qwen_image_2.1_turbo_q8p.ckpt",
        art_style="Painted realism, Arcane gouache texture, dramatic chiaroscuro",
    )
    low = pos.lower()
    assert "diptych" not in low
    assert "split-screen" not in low
    assert "floating inset" not in low
    assert "speech bubble" not in low
    assert "stacked close-up inset" not in low
    assert "whisper-balloon hovering" not in low
    assert "corner teaser inset" not in low
    assert "sofia leans in" in low
    assert "photorealistic, 3d, realistic" not in neg.lower()


def test_build_auto_metadata_override_skips_native_echo_models() -> None:
    model_file = "ideogram_4.6_dev_q8p.ckpt"

    # Direct native Echo inventory -> do not inject stub override
    native_inv = {"models": [{"file": model_file, "version": "ideogram_4.6"}]}
    drawthings_grpc._enrich_inventory_from_files(native_inv)
    assert drawthings_grpc.build_auto_metadata_override(model=model_file, inventory=native_inv) is None

    # Empty inventory -> inject override from PACK_MODEL_SPECS
    empty_ovr = drawthings_grpc.build_auto_metadata_override(
        model=model_file, inventory={"models": []}
    )
    assert isinstance(empty_ovr, bytes) and len(empty_ovr) > 10

    # File-only Echo.files entry synthesized by _enrich_inventory_from_files still gets override
    files_only_inv: dict[str, object] = {
        "models": [],
        "files": [
            model_file,
            "flux_2_vae_f16.ckpt",
            "qwen_3_vl_8b_instruct_q8p.ckpt",
        ],
    }
    drawthings_grpc._enrich_inventory_from_files(files_only_inv)
    synth_ovr = drawthings_grpc.build_auto_metadata_override(
        model=model_file, inventory=files_only_inv
    )
    assert isinstance(synth_ovr, bytes) and len(synth_ovr) > 10


def test_generate_on_drawthings_grpc_wraps_rpc_error_and_evicts_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import grpc

    class _FakeRpcError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

        def details(self) -> str:
            return "Socket closed"

    class _FailingStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise _FakeRpcError()

    class _FakeChannel:
        def unary_stream(self, *_args, **_kwargs):
            return lambda *_a, **_k: _FailingStream()

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        drawthings_grpc,
        "discover_drawthings_grpc_endpoint",
        lambda *_a, **_k: {
            "host": "127.0.0.1",
            "port": 7859,
            "transport": "tls",
            "inventory": {"models": [{"file": "krea_2_turbo_q8p.ckpt"}]},
            "model": "krea_2_turbo_q8p.ckpt",
        },
    )
    monkeypatch.setattr(drawthings_grpc, "_open_grpc_channel", lambda *_a, **_k: _FakeChannel())

    with drawthings_grpc._GRPC_CACHE_LOCK:
        drawthings_grpc._GRPC_ENDPOINT_CACHE["test-rpc-host"] = {"cached_at": 9999999999.0}

    with pytest.raises(RuntimeError, match=r"gRPC stream error \(UNAVAILABLE\): Socket closed"):
        drawthings_grpc.generate_on_drawthings_grpc(
            prompt="rainy alley",
            model="krea_2_turbo_q8p.ckpt",
            width=512,
            height=512,
            steps=4,
            host="127.0.0.1:7859",
            host_id="test-rpc-host",
            out_path=tmp_path / "fail.png",
        )

    with drawthings_grpc._GRPC_CACHE_LOCK:
        assert "test-rpc-host" not in drawthings_grpc._GRPC_ENDPOINT_CACHE


def test_krea2_and_ideogram46_pack_specs_and_fbs_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    krea_spec = drawthings_grpc.PACK_MODEL_SPECS["models"]["krea_2_turbo_q8p.ckpt"]
    assert krea_spec["clip_encoder"] == "krea_2_turbo_q8p.ckpt"
    assert krea_spec["padded_text_encoding_length"] == 0
    assert krea_spec["hires_fix_scale"] == 32
    assert "modifier" not in krea_spec

    captured_fbs: list[dict[str, object]] = []
    orig_builder = drawthings_grpc.build_generation_configuration_fbs

    def _spy_fbs(**kwargs):
        captured_fbs.append(dict(kwargs))
        return orig_builder(**kwargs)

    monkeypatch.setattr(drawthings_grpc, "build_generation_configuration_fbs", _spy_fbs)

    tensor_hdr = drawthings_grpc.build_ccv_tensor_header(64, 64, 3)
    raw_px = np.full((64, 64, 3), 0.5, dtype="<f2").tobytes()

    class _DoneStream:
        def __iter__(self):
            yield {"signpost": "sampling_step_1", "generated_images": [tensor_hdr + raw_px], "chunk_state": 0}

    monkeypatch.setattr(
        drawthings_grpc,
        "decode_image_generation_response",
        lambda item: item,
    )
    monkeypatch.setattr(
        drawthings_grpc,
        "encode_image_generation_request",
        lambda **_k: b"req",
    )

    class _OkChannel:
        def unary_stream(self, *_args, **_kwargs):
            return lambda *_a, **_k: _DoneStream()

        def close(self) -> None:
            pass

    monkeypatch.setattr(drawthings_grpc, "_open_grpc_channel", lambda *_a, **_k: _OkChannel())
    monkeypatch.setattr(
        drawthings_grpc,
        "discover_drawthings_grpc_endpoint",
        lambda *_a, **_k: {
            "host": "127.0.0.1",
            "port": 7859,
            "transport": "tls",
            "url": "grpc+tls://127.0.0.1:7859",
            "inventory": {"models": [], "files": []},
            "model": "ideogram_4.6_dev_q8p.ckpt",
        },
    )

    drawthings_grpc.generate_on_drawthings_grpc(
        prompt="cyberpunk sign",
        model="ideogram_4.6_dev_q8p.ckpt",
        width=512,
        height=512,
        steps=12,
        cfg_scale=1.0,
        shift=3.85,
        sampler="DDIM Trailing",
        out_path=tmp_path / "id46.png",
    )
    drawthings_grpc.generate_on_drawthings_grpc(
        prompt="neon alley",
        model="krea_2_turbo_q8p.ckpt",
        width=512,
        height=512,
        steps=8,
        cfg_scale=1.0,
        shift=3.0,
        sampler="Euler A Trailing",
        out_path=tmp_path / "krea2.png",
    )
    assert len(captured_fbs) == 2
    for call_kwargs in captured_fbs:
        assert call_kwargs["tiled_decoding"] is False
        assert call_kwargs["resolution_dependent_shift"] is False
        assert call_kwargs["speed_up_with_guidance_embed"] is False
        assert call_kwargs["zero_negative_prompt"] is True


def test_modern_dit_inpaint_strips_and_skips_fooocus_inpaint_lora(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    panel = tmp_path / "panel.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (512, 512), (25, 35, 45)).save(panel)
    m_im = Image.new("L", (512, 512), 0)
    m_im.paste(255, (100, 100, 140, 140))
    m_im.save(mask)

    captured_loras: dict[str, list[dict[str, object]] | None] = {}

    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda e, **_kw: EngineProbeResult(
            engine_id=e.id,
            adapter=e.adapter,
            status="online",
            online=True,
            protocol="grpc",
            url="grpc+tls://127.0.0.1:7859",
            inventory={
                "models": [
                    {"file": "flux_3_klein_q8p.ckpt", "version": "flux3_5b"},
                    {"file": "z_image_turbo_1.0_q8p.ckpt", "version": "z_image"},
                    {"file": "wai_shuffle_noob_f16.ckpt", "version": "sdxl_base_v0.9"},
                ],
                "loras": [
                    {"file": "fooocus_inpaint_v2.6_lora_q8p.ckpt", "version": "sdxl_base_v0.9"}
                ],
                "files": ["fooocus_inpaint_v2.6_lora_q8p.ckpt"],
            },
        ),
    )

    def _fake_inpaint(*, model, loras, out_path, **_kw):
        captured_loras[str(model)] = loras
        Image.new("RGB", (512, 512), (40, 60, 80)).save(out_path, format="PNG")
        return Path(out_path)

    monkeypatch.setattr(drawthings_client, "inpaint_on_drawthings", _fake_inpaint)
    eng = EngineConfig(
        id="mac-dt",
        name="Mac DT",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
    )
    adapter = drawthings_client.DrawThingsGrpcAdapter()

    for mdl in (
        "flux_3_klein_q8p.ckpt",
        "z_image_turbo_1.0_q8p.ckpt",
        "wai_shuffle_noob_f16.ckpt",
    ):
        req = AdapterInpaintRequest(
            job_id=f"j_{mdl}",
            project_slug="demo",
            page_number=1,
            slot_id="s1",
            panel_id="p1_s1",
            render_id=f"ren_{mdl}",
            out_path=tmp_path / f"out_{mdl}.png",
            width=512,
            height=512,
            chunks=("a", "b", "c", "d"),
            prompt="emerald holographic cube",
            negative_prompt="",
            panel_type="character",
            shot_scale="medium",
            model=mdl,
            init_image_path=panel,
            mask_path=mask,
            strength=0.75,
            is_masked=True,
            loras=[{"file": "fooocus_inpaint_v2.6_lora_q8p.ckpt", "weight": 1.0}],
        )
        adapter.inpaint_panel(eng, req)

    assert captured_loras["flux_3_klein_q8p.ckpt"] is None
    assert captured_loras["z_image_turbo_1.0_q8p.ckpt"] is None
    sdxl_loras = captured_loras["wai_shuffle_noob_f16.ckpt"] or []
    assert any(item["file"] == "fooocus_inpaint_v2.6_lora_q8p.ckpt" for item in sdxl_loras)






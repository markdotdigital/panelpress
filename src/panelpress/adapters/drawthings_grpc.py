"""
Native gRPC Client for Draw Things (`ImageGenerationService`) (`src/panelpress/adapters/drawthings_grpc.py`).

Implements:
- Embedded Draw Things Root CA certificate (`DRAWTHINGS_ROOT_CA_PEM`) with TLS + selective
  insecure fallback when TLS is disabled on the server.
- Pure-Python Protobuf 3 wire codec for `Echo`, `FilesExist`, `UploadFile`, and `GenerateImage`
  with content-addressable storage (CAS field 12) deduplication.
- FlatBuffers `GenerationConfiguration` / `LoRA` / `Control` serializer aligned with Draw Things
  `config.fbs` (vtable size 86).
- 68-byte CCV NCHW `CCV_16F` image & `CCV_8U` binary mask tensor encoder/decoder supporting
  `fpzip`, `zlib`, and raw float16 streams plus Directive 5 fail-fast mask assertions.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from panelpress.adapters.base import extract_mask_luma
from panelpress.models import EngineConfig

try:
    import flatbuffers  # type: ignore
except ImportError:
    flatbuffers = None  # type: ignore

try:
    import grpc  # type: ignore
except ImportError:
    grpc = None  # type: ignore

try:
    import fpzip  # type: ignore
except ImportError:
    fpzip = None  # type: ignore


DEFAULT_GRPC_PORT = 7859
_TENSOR_HEADER_SIZE = 68
_FPZIP_MAGIC = 1012247
_ZLIB_MAGIC = 0x217A6970
_MAX_GRPC_MSG_BYTES = 128 * 1024 * 1024

_GRPC_CACHE_LOCK = threading.Lock()
_GRPC_ENDPOINT_CACHE: dict[str, dict[str, Any]] = {}
_GRPC_CACHE_TTL_SEC = 8.0

# Exact Draw Things Root CA certificate from drawthingsai/draw-things-community (`root_ca.crt`)
DRAWTHINGS_ROOT_CA_PEM = """-----BEGIN CERTIFICATE-----
MIIFHTCCAwWgAwIBAgIUWxJuoygy7Hsb9bcSfggNGLGZJW4wDQYJKoZIhvcNAQEL
BQAwHjEcMBoGA1UEAwwTRHJhdyBUaGluZ3MgUm9vdCBDQTAeFw0yNDEwMTUxNzI3
NTJaFw0zNDEwMTMxNzI3NTJaMB4xHDAaBgNVBAMME0RyYXcgVGhpbmdzIFJvb3Qg
Q0EwggIiMA0GCSqGSIb3DQEBAQUAA4ICDwAwggIKAoICAQDe/RKAuabH2pEadZj6
JRTOaEIMYXsAI7ZIG+LSAEkyK/QZAMdLq+wBq6uJDIEvTXMyyhNgkI3oUnS2PJqi
y9lzGAh1s2y6MDG17BFboyriW0y6BKd42amX/g9A40ZC1cBs2NI9e0zjy/vhHLw1
EHK1XDLsIYAZvqQLJR3zRslHTHN6BysNWNmO/s1myLHQzbjyg4+/JHqma5Xatz0W
I5Wi6zxu/G1IdWeO6tlWWBSArDbhru+rb2U9p9/jKGW7fOom7sH9oBpj7q+xcrr5
h2Aoam4xRqxc3SG7TRc1inEki86/FoWCARSqGo2t7q/brkwwGbeZsuwKhIuhWGzW
CJKp0NvD11HyCqsJsLMTx9PXzEsCDFsios+zI6zu1aIVomO5h8d59oxMGEvNozIc
gSHJI3pCiHmJt0o9xoRi0UGiB6PP3k4ZzxTV30wt0oMOzS8dgMdl1u0zpAc2aEGG
4cdWQaDP2UgZlNQyzGbGUC2Q2ln1ghTlEBAs23/yDZyEbtWj+Qo1Isk80CXISs8/
H4cdM9Xw/Rt5fGxSaNzHJZJ9gK8YFI0z7IDiQp9nWkMqyDhGjhT4ZR847Nz52gcK
zuqmSK6B7ksumilchQ8hq79VAAvZqQoyVIvLvkbb6pXZbH0qTK5yk0YQVJ49JU1L
XnB4Iu8IuDxTLmtW2WoCjUZaqQIDAQABo1MwUTAdBgNVHQ4EFgQUhmFk2qHWAU6/
3u6FyCnk2vaV0fswHwYDVR0jBBgwFoAUhmFk2qHWAU6/3u6FyCnk2vaV0fswDwYD
VR0TAQH/BAUwAwEB/zANBgkqhkiG9w0BAQsFAAOCAgEAdvryE1xbhpyDjtP+I95Z
tgmlkmIWTPoHL5WO20SWtWjryHTs0XGXkohqSFKBqYTOVTyRCTtUTF4nWoNfBhlz
aOExf64UgvYHO4NxcPNjUH2Yx/AKFWBeHx50jfjz/zTSqhAHv8rlYDt6rlLs1aFm
rNj3DObqmTfDoI8qkdLK8bekjhul6PusmezhW+qa/DMvDRy3moUugpXwzvyG5GRW
C3+nNbBdCdblUyiEgFu5htH6hSSu2IX5t/ryoKNjAAfUxMKcNFdYCnzWiHKOlrmp
wYL4YhVQZZYmis8ZIFOQ+BKVQHJcqE5bdrbNbCpurMNODEuDDB/VkbGHEVFVgB0n
x+ZtaGnfTeJJ6h7IIl+Gnpx0u9k+2pu78cEQ+6ZYKaGUoOKccxgipsSXWL75qHl9
7/scB3imqRq0Q7/jKP6mvcB3/5irQwVmczsFwELLP0LJdsCZMcQQQsSCGuskzcAJ
iiiGzRVTfYFUu2hJ5JIgewg+NEzMCwzR5yyWacBcrrDxQTymTNW9NWahHxvdZJHd
zRd4Y3HNLPikGg37mCYIPWtUxJCU7/lZleNSqlMBhDdbIZcAqaHOQlYJQSZaTMwK
kWF1y/C6TdCKWyXhAEV8zp/0q4b6vC1ynn/GfopROPXceLbGA+BLG9JEQ1AiGae3
ejQ40oILyZjEclMPGLYjqoQ=
-----END CERTIFICATE-----
"""

SAMPLER_NAME_TO_ENUM: dict[str, int] = {
    "DPM++ 2M Karras": 0,
    "Euler A": 1,
    "DDIM": 2,
    "PLMS": 3,
    "DPM++ SDE Karras": 4,
    "UniPC": 5,
    "LCM": 6,
    "Euler A Substep": 7,
    "DPM++ SDE Substep": 8,
    "TCD": 9,
    "Euler A Trailing": 10,
    "DPM++ SDE Trailing": 11,
    "DPM++ 2M AYS": 12,
    "Euler A AYS": 13,
    "DPM++ SDE AYS": 14,
    "DPM++ 2M Trailing": 15,
    "DDIM Trailing": 16,
    "UniPC Trailing": 17,
    "UniPC AYS": 18,
    "TCD Trailing": 19,
}

SAMPLER_NAME_LIST: list[str] = list(SAMPLER_NAME_TO_ENUM.keys())

_SAMPLER_NORMALIZED_LOOKUP: dict[str, int] = {
    "".join(ch for ch in name.lower() if ch.isalnum()): val
    for name, val in SAMPLER_NAME_TO_ENUM.items()
}
_SAMPLER_NORMALIZED_LOOKUP.update(
    {
        "dpmpp2mkarras": 0,
        "eulera": 1,
        "euleraancestral": 1,
        "dpmppsdekarras": 4,
        "eulerasubstep": 7,
        "dpmppsdesubstep": 8,
        "euleratrailing": 10,
        "dpmppsdetrailing": 11,
        "dpmpp2mays": 12,
        "euleraays": 13,
        "dpmppsdeays": 14,
        "dpmpp2mtrailing": 15,
        "ddimtrailing": 16,
        "unipctrailing": 17,
        "unipcays": 18,
        "tcdtrailing": 19,
    }
)

CONTROL_INPUT_TYPE_MAP: dict[str, int] = {
    "unspecified": 0,
    "custom": 1,
    "depth": 2,
    "canny": 3,
    "scribble": 4,
    "pose": 5,
    "normalbae": 6,
    "color": 7,
    "lineart": 8,
    "softedge": 9,
    "seg": 10,
    "inpaint": 11,
    "ip2p": 12,
    "shuffle": 13,
    "mlsd": 14,
    "tile": 15,
    "blur": 16,
    "lowquality": 17,
    "gray": 18,
}


def normalize_engine_key(engine_or_id: EngineConfig | str | None) -> str:
    if isinstance(engine_or_id, EngineConfig):
        return engine_or_id.id.strip().lower()
    raw = str(engine_or_id or "default").strip().lower()
    return raw or "default"


def resolve_sampler_enum(sampler: str | int | None, default: int = 12) -> int:
    """Resolve human sampler label (e.g. 'DPM++ 2M AYS') or integer to Draw Things SamplerType enum."""
    if isinstance(sampler, int) and not isinstance(sampler, bool):
        return max(0, min(19, sampler))
    raw = str(sampler or "").strip()
    if not raw:
        return default
    if raw.isdigit():
        return max(0, min(19, int(raw)))
    if raw in SAMPLER_NAME_TO_ENUM:
        return SAMPLER_NAME_TO_ENUM[raw]
    norm = "".join(ch for ch in raw.lower() if ch.isalnum())
    return _SAMPLER_NORMALIZED_LOOKUP.get(norm, default)


# ---------------------------------------------------------------------------
# Pure-Python Proto3 Wire Codec (matches `imageService.proto` field numbers)
# ---------------------------------------------------------------------------


def _pb_encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Truncated/corrupted protobuf varint")
    raise ValueError("Unexpected EOF while decoding protobuf varint")


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_encode_varint((field_num << 3) | wire_type)


def _pb_varint_field(field_num: int, val: int, *, emit_zero: bool = False) -> bytes:
    if not emit_zero and val == 0:
        return b""
    return _pb_tag(field_num, 0) + _pb_encode_varint(val)


def _pb_bytes_field(field_num: int, raw: bytes | None) -> bytes:
    if not raw:
        return b""
    return _pb_tag(field_num, 2) + _pb_encode_varint(len(raw)) + raw


def _pb_str_field(field_num: int, text: str | None) -> bytes:
    if not text:
        return b""
    raw = text.encode("utf-8")
    return _pb_tag(field_num, 2) + _pb_encode_varint(len(raw)) + raw


def _pb_float32_field(field_num: int, val: float, *, emit_zero: bool = True) -> bytes:
    if not emit_zero and val == 0.0:
        return b""
    return _pb_tag(field_num, 5) + struct.pack("<f", float(val))


def _pb_decode_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    total = len(buf)
    while pos < total:
        tag, pos = _pb_decode_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            v, pos = _pb_decode_varint(buf, pos)
            fields.append((field_num, wire_type, v))
        elif wire_type == 1:
            if pos + 8 > total:
                raise ValueError("Unexpected EOF in fixed64 field")
            v = buf[pos : pos + 8]
            pos += 8
            fields.append((field_num, wire_type, v))
        elif wire_type == 2:
            ln, pos = _pb_decode_varint(buf, pos)
            if pos + ln > total:
                raise ValueError("Unexpected EOF in length-delimited field")
            v = buf[pos : pos + ln]
            pos += ln
            fields.append((field_num, wire_type, v))
        elif wire_type == 5:
            if pos + 4 > total:
                raise ValueError("Unexpected EOF in fixed32 field")
            v = buf[pos : pos + 4]
            pos += 4
            fields.append((field_num, wire_type, v))
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
    return fields


def encode_echo_request(name: str = "PanelPress", shared_secret: str | None = None) -> bytes:
    parts = [_pb_str_field(1, name)]
    if shared_secret:
        parts.append(_pb_str_field(2, shared_secret))
    return b"".join(parts)


def _decode_json_list_bytes(raw: bytes) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except Exception:
        pass
    return []


def decode_echo_reply(raw: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {
        "message": "",
        "files": [],
        "shared_secret_missing": False,
        "server_identifier": 0,
        "override": {
            "models": [],
            "loras": [],
            "control_nets": [],
            "textual_inversions": [],
            "upscalers": [],
        },
    }
    for fnum, wtype, val in _pb_decode_fields(raw):
        if fnum == 1 and wtype == 2:
            out["message"] = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 2:
            out["files"].append(val.decode("utf-8", errors="replace"))
        elif fnum == 3 and wtype == 2:
            for mfnum, mwtype, mval in _pb_decode_fields(val):
                if mwtype != 2:
                    continue
                if mfnum == 1:
                    out["override"]["models"] = _decode_json_list_bytes(mval)
                elif mfnum == 2:
                    out["override"]["loras"] = _decode_json_list_bytes(mval)
                elif mfnum == 3:
                    out["override"]["control_nets"] = _decode_json_list_bytes(mval)
                elif mfnum == 4:
                    out["override"]["textual_inversions"] = _decode_json_list_bytes(mval)
                elif mfnum == 5:
                    out["override"]["upscalers"] = _decode_json_list_bytes(mval)
        elif fnum == 4 and wtype == 0:
            out["shared_secret_missing"] = bool(val)
        elif fnum == 6 and wtype == 0:
            out["server_identifier"] = int(val)
    return out


def encode_file_list_request(files: list[str], shared_secret: str | None = None) -> bytes:
    parts = [_pb_str_field(1, str(f)) for f in files if f]
    if shared_secret:
        parts.append(_pb_str_field(3, shared_secret))
    return b"".join(parts)


def decode_file_existence_response(raw: bytes) -> dict[str, Any]:
    files: list[str] = []
    existences: list[bool] = []
    for fnum, wtype, val in _pb_decode_fields(raw):
        if fnum == 1 and wtype == 2:
            files.append(val.decode("utf-8", errors="replace"))
        elif fnum == 2:
            if wtype == 0:
                existences.append(bool(val))
            elif wtype == 2:
                pos = 0
                while pos < len(val):
                    bval, pos = _pb_decode_varint(val, pos)
                    existences.append(bool(bval))
    mapping = {
        fname: (existences[i] if i < len(existences) else False)
        for i, fname in enumerate(files)
    }
    return {"files": files, "existences": existences, "map": mapping}


def encode_metadata_override(
    *,
    models: list[dict[str, Any]] | None = None,
    loras: list[dict[str, Any]] | None = None,
    control_nets: list[dict[str, Any]] | None = None,
    textual_inversions: list[dict[str, Any]] | None = None,
    upscalers: list[dict[str, Any]] | None = None,
) -> bytes:
    """Encode Draw Things `MetadataOverride` (JSON lists matching Swift snake_case Zoo decoders)."""
    parts: list[bytes] = []
    for fnum, seq in (
        (1, models),
        (2, loras),
        (3, control_nets),
        (4, textual_inversions),
        (5, upscalers),
    ):
        if seq:
            parts.append(
                _pb_bytes_field(fnum, json.dumps(list(seq), ensure_ascii=False).encode("utf-8"))
            )
    return b"".join(parts)


def encode_init_upload_request(filename: str, sha256_bytes: bytes, total_size: int) -> bytes:
    return (
        _pb_str_field(1, str(filename))
        + _pb_bytes_field(2, bytes(sha256_bytes))
        + _pb_varint_field(3, int(total_size), emit_zero=True)
    )


def encode_file_chunk(content: bytes, filename: str = "", offset: int = 0) -> bytes:
    parts = [_pb_bytes_field(1, content)]
    if filename:
        parts.append(_pb_str_field(2, str(filename)))
    parts.append(_pb_varint_field(3, int(offset), emit_zero=True))
    return b"".join(parts)


def encode_file_upload_request(
    *,
    init_request: bytes | None = None,
    chunk: bytes | None = None,
    shared_secret: str | None = None,
) -> bytes:
    parts: list[bytes] = []
    if init_request is not None:
        parts.append(_pb_bytes_field(1, init_request))
    elif chunk is not None:
        parts.append(_pb_bytes_field(2, chunk))
    if shared_secret:
        parts.append(_pb_str_field(3, shared_secret))
    return b"".join(parts)


def decode_upload_response(raw: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {
        "chunk_upload_success": False,
        "received_offset": 0,
        "message": "",
        "filename": "",
    }
    for fnum, wtype, val in _pb_decode_fields(raw):
        if fnum == 1 and wtype == 0:
            out["chunk_upload_success"] = bool(val)
        elif fnum == 2 and wtype == 0:
            out["received_offset"] = int(val)
        elif fnum == 3 and wtype == 2:
            out["message"] = val.decode("utf-8", errors="replace")
        elif fnum == 4 and wtype == 2:
            out["filename"] = val.decode("utf-8", errors="replace")
    return out


def encode_tensor_and_weight(tensor_ref: bytes, weight: float = 1.0) -> bytes:
    return _pb_bytes_field(1, tensor_ref) + _pb_float32_field(2, float(weight), emit_zero=True)


def encode_hint_proto(hint_type: str, tensor_entries: list[tuple[bytes, float]]) -> bytes:
    parts = [_pb_str_field(1, hint_type)]
    for t_ref, wt in tensor_entries:
        parts.append(_pb_bytes_field(2, encode_tensor_and_weight(t_ref, wt)))
    return b"".join(parts)


def encode_image_generation_request(
    *,
    prompt: str,
    negative_prompt: str,
    configuration_fbs: bytes,
    override_proto: bytes | None = None,
    image_tensor: bytes | None = None,
    mask_tensor: bytes | None = None,
    hints: list[tuple[str, list[tuple[bytes, float]]]] | None = None,
    scale_factor: int = 1,
    user: str = "PanelPress",
    device: int = 2,
    shared_secret: str | None = None,
    chunked: bool = True,
) -> bytes:
    """
    Encode `ImageGenerationRequest` proto3 message.
    Stores raw CCV payloads (> 32 bytes) in `contents` (CAS field 12) and puts their
    32-byte SHA-256 digests in the referencing fields.
    """
    contents_by_hash: dict[bytes, bytes] = {}
    ordered_contents: list[bytes] = []

    def _to_cas_ref(blob: bytes | None) -> bytes | None:
        if not blob:
            return None
        if len(blob) == 32:
            return blob
        digest = hashlib.sha256(blob).digest()
        if digest not in contents_by_hash:
            contents_by_hash[digest] = blob
            ordered_contents.append(blob)
        return digest

    parts: list[bytes] = []
    if image_tensor:
        parts.append(_pb_bytes_field(1, _to_cas_ref(image_tensor)))
    parts.append(_pb_varint_field(2, int(scale_factor), emit_zero=False))
    if mask_tensor:
        parts.append(_pb_bytes_field(3, _to_cas_ref(mask_tensor)))
    for h_type, t_list in hints or []:
        cas_entries: list[tuple[bytes, float]] = []
        for t_blob, wt in t_list:
            cas_ref = _to_cas_ref(t_blob)
            if cas_ref:
                cas_entries.append((cas_ref, float(wt)))
        if cas_entries:
            parts.append(_pb_bytes_field(4, encode_hint_proto(h_type, cas_entries)))
    parts.append(_pb_str_field(5, prompt))
    parts.append(_pb_str_field(6, negative_prompt))
    parts.append(_pb_bytes_field(7, configuration_fbs))
    if override_proto:
        parts.append(_pb_bytes_field(8, override_proto))
    parts.append(_pb_str_field(10, user))
    parts.append(_pb_varint_field(11, int(device), emit_zero=True))
    for c_blob in ordered_contents:
        parts.append(_pb_bytes_field(12, c_blob))
    if shared_secret:
        parts.append(_pb_str_field(13, shared_secret))
    if chunked:
        parts.append(_pb_varint_field(14, 1, emit_zero=False))
    return b"".join(parts)


def _decode_signpost(raw: bytes) -> str:
    for fnum, wtype, val in _pb_decode_fields(raw):
        if fnum == 1:
            return "text_encoded"
        if fnum == 2:
            return "image_encoded"
        if fnum == 3 and wtype == 2:
            step = 0
            for sf, sw, sv in _pb_decode_fields(val):
                if sf == 1 and sw == 0:
                    step = int(sv)
            return f"sampling_step_{step}"
        if fnum == 4:
            return "image_decoded"
        if fnum == 5:
            return "second_pass_encoded"
        if fnum == 6 and wtype == 2:
            step = 0
            for sf, sw, sv in _pb_decode_fields(val):
                if sf == 1 and sw == 0:
                    step = int(sv)
            return f"second_pass_step_{step}"
        if fnum == 7:
            return "second_pass_decoded"
        if fnum == 8:
            return "face_restored"
        if fnum == 9:
            return "image_upscaled"
    return ""


def decode_image_generation_response(raw: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {
        "generated_images": [],
        "signpost": "",
        "preview_image": None,
        "scale_factor": 1,
        "download_size": 0,
        "chunk_state": 0,
    }
    for fnum, wtype, val in _pb_decode_fields(raw):
        if fnum == 1 and wtype == 2:
            out["generated_images"].append(val)
        elif fnum == 2 and wtype == 2:
            out["signpost"] = _decode_signpost(val)
        elif fnum == 4 and wtype == 2:
            out["preview_image"] = val
        elif fnum == 5 and wtype == 0:
            out["scale_factor"] = int(val)
        elif fnum == 7 and wtype == 0:
            out["download_size"] = int(val)
        elif fnum == 8 and wtype == 0:
            out["chunk_state"] = int(val)
    return out


# ---------------------------------------------------------------------------
# FlatBuffers `GenerationConfiguration` Builder (`config.fbs` exact slots)
# ---------------------------------------------------------------------------


def build_generation_configuration_fbs(
    *,
    width: int,
    height: int,
    seed: int = 94104,
    steps: int = 26,
    cfg_scale: float = 5.5,
    strength: float = 1.0,
    model: str | None = None,
    sampler: str | int | None = "DPM++ 2M AYS",
    loras: list[dict[str, Any]] | None = None,
    controls: list[dict[str, Any]] | None = None,
    clip_skip: int = 2,
    seed_mode: int = 2,
    shift: float = 1.0,
    hires_fix: bool = False,
    hires_fix_width: int = 0,
    hires_fix_height: int = 0,
    hires_fix_strength: float = 0.7,
    upscaler: str | None = None,
    face_restoration: str | None = None,
    mask_blur: float = 1.5,
    mask_blur_outset: int = 0,
    preserve_original_after_inpaint: bool = True,
    zero_negative_prompt: bool = False,
    sharpness: float = 0.0,
    guidance_embed: float = 3.5,
    speed_up_with_guidance_embed: bool = True,
    resolution_dependent_shift: bool = True,
    tiled_decoding: bool = True,
    decoding_tile_width: int = 8,
    decoding_tile_height: int = 8,
    decoding_tile_overlap: int = 2,
) -> bytes:
    """
    Serialize a `GenerationConfiguration` FlatBuffer matching Draw Things `config.fbs`.
    """
    if flatbuffers is None:
        raise RuntimeError(
            "Python `flatbuffers` package is not installed. Run `pip install flatbuffers` to use Draw Things gRPC."
        )
    if width < 64 or height < 64 or width % 64 != 0 or height % 64 != 0:
        raise ValueError(f"Width and height must be 64px-aligned >= 64, got {width}x{height}")

    b = flatbuffers.Builder(1024)

    model_off = b.CreateString(str(model)) if model else 0
    upscaler_off = b.CreateString(str(upscaler)) if upscaler else 0
    face_rest_off = b.CreateString(str(face_restoration)) if face_restoration else 0

    lora_offsets: list[int] = []
    for item in loras or []:
        if not isinstance(item, dict):
            continue
        l_file = str(item.get("file") or "").strip()
        if not l_file:
            continue
        l_weight = float(item.get("weight", 0.6))
        l_mode_raw = item.get("mode", 0)
        if isinstance(l_mode_raw, str):
            l_mode = {"all": 0, "base": 1, "refiner": 2}.get(l_mode_raw.strip().lower(), 0)
        else:
            l_mode = int(l_mode_raw or 0)
        f_off = b.CreateString(l_file)
        b.StartObject(3)
        b.PrependUOffsetTRelativeSlot(0, f_off, 0)
        b.PrependFloat32Slot(1, l_weight, 0.6)
        b.PrependInt8Slot(2, l_mode, 0)
        lora_offsets.append(b.EndObject())

    loras_vec = 0
    if lora_offsets:
        b.StartVector(4, len(lora_offsets), 4)
        for off in reversed(lora_offsets):
            b.PrependUOffsetTRelative(off)
        loras_vec = b.EndVector()

    ctrl_offsets: list[int] = []
    for ctrl in controls or []:
        if not isinstance(ctrl, dict):
            continue
        c_file = str(ctrl.get("file") or "").strip()
        cf_off = b.CreateString(c_file) if c_file else 0
        tb_vec = 0
        t_blocks = ctrl.get("target_blocks")
        if isinstance(t_blocks, list) and t_blocks:
            tb_offs = [b.CreateString(str(t)) for t in t_blocks if str(t)]
            if tb_offs:
                b.StartVector(4, len(tb_offs), 4)
                for toff in reversed(tb_offs):
                    b.PrependUOffsetTRelative(toff)
                tb_vec = b.EndVector()
        c_weight = float(ctrl.get("weight", 1.0))
        g_start = float(ctrl.get("guidance_start", 0.0))
        g_end = float(ctrl.get("guidance_end", 1.0))
        no_prompt = bool(ctrl.get("no_prompt", False))
        gap = bool(ctrl.get("global_average_pooling", True))
        dsr = float(ctrl.get("down_sampling_rate", 1.0))
        cmode_raw = ctrl.get("control_mode", 0)
        if isinstance(cmode_raw, str):
            cmode = {"balanced": 0, "prompt": 1, "control": 2}.get(
                cmode_raw.strip().lower(), 0
            )
        else:
            cmode = int(cmode_raw or 0)
        inp_raw = ctrl.get("input_override", 0)
        if isinstance(inp_raw, str):
            inp_type = CONTROL_INPUT_TYPE_MAP.get(inp_raw.strip().lower(), 0)
        else:
            inp_type = int(inp_raw or 0)

        b.StartObject(10)
        if cf_off:
            b.PrependUOffsetTRelativeSlot(0, cf_off, 0)
        b.PrependFloat32Slot(1, c_weight, 1.0)
        b.PrependFloat32Slot(2, g_start, 0.0)
        b.PrependFloat32Slot(3, g_end, 1.0)
        b.PrependBoolSlot(4, no_prompt, False)
        b.PrependBoolSlot(5, gap, True)
        b.PrependFloat32Slot(6, dsr, 1.0)
        b.PrependInt8Slot(7, cmode, 0)
        if tb_vec:
            b.PrependUOffsetTRelativeSlot(8, tb_vec, 0)
        b.PrependInt8Slot(9, inp_type, 0)
        ctrl_offsets.append(b.EndObject())

    controls_vec = 0
    if ctrl_offsets:
        b.StartVector(4, len(ctrl_offsets), 4)
        for off in reversed(ctrl_offsets):
            b.PrependUOffsetTRelative(off)
        controls_vec = b.EndVector()

    sampler_enum = resolve_sampler_enum(sampler, default=12)
    start_w_units = max(1, int(width) // 64)
    start_h_units = max(1, int(height) // 64)
    safe_seed = int(seed) & 0xFFFFFFFF

    b.StartObject(86)
    b.PrependUint16Slot(1, start_w_units, 0)
    b.PrependUint16Slot(2, start_h_units, 0)
    b.PrependUint32Slot(3, safe_seed, 0)
    b.PrependUint32Slot(4, max(1, int(steps)), 0)
    b.PrependFloat32Slot(5, float(cfg_scale), 0.0)
    b.PrependFloat32Slot(6, float(strength), 0.0)
    if model_off:
        b.PrependUOffsetTRelativeSlot(7, model_off, 0)
    b.PrependInt8Slot(8, sampler_enum, 0)
    b.PrependUint32Slot(9, 1, 1)
    b.PrependUint32Slot(10, 1, 1)
    b.PrependBoolSlot(11, bool(hires_fix), False)
    if hires_fix and hires_fix_width >= 64:
        b.PrependUint16Slot(12, int(hires_fix_width) // 64, 0)
    if hires_fix and hires_fix_height >= 64:
        b.PrependUint16Slot(13, int(hires_fix_height) // 64, 0)
    b.PrependFloat32Slot(14, float(hires_fix_strength), 0.7)
    if upscaler_off:
        b.PrependUOffsetTRelativeSlot(15, upscaler_off, 0)
    b.PrependFloat32Slot(16, 1.5, 1.5)
    b.PrependInt8Slot(17, int(seed_mode), 0)
    b.PrependUint32Slot(18, max(1, int(clip_skip)), 1)
    if controls_vec:
        b.PrependUOffsetTRelativeSlot(19, controls_vec, 0)
    if loras_vec:
        b.PrependUOffsetTRelativeSlot(20, loras_vec, 0)
    b.PrependFloat32Slot(21, float(mask_blur), 0.0)
    if face_rest_off:
        b.PrependUOffsetTRelativeSlot(22, face_rest_off, 0)
    b.PrependFloat32Slot(25, 1.0, 1.0)
    b.PrependBoolSlot(26, True, True)
    b.PrependUint32Slot(27, 5, 5)
    b.PrependUint32Slot(29, int(height), 0)
    b.PrependUint32Slot(30, int(width), 0)
    b.PrependUint32Slot(33, int(height), 0)
    b.PrependUint32Slot(34, int(width), 0)
    b.PrependBoolSlot(37, bool(zero_negative_prompt), False)
    b.PrependInt32Slot(47, int(mask_blur_outset), 0)
    b.PrependFloat32Slot(48, float(sharpness), 0.0)
    b.PrependFloat32Slot(49, float(shift), 1.0)
    b.PrependBoolSlot(53, bool(tiled_decoding), False)
    if tiled_decoding:
        b.PrependUint16Slot(54, max(4, int(decoding_tile_width)), 10)
        b.PrependUint16Slot(55, max(4, int(decoding_tile_height)), 10)
        b.PrependUint16Slot(56, max(1, int(decoding_tile_overlap)), 2)
    b.PrependBoolSlot(58, bool(preserve_original_after_inpaint), True)
    b.PrependBoolSlot(64, True, True)
    b.PrependBoolSlot(69, bool(speed_up_with_guidance_embed), True)
    b.PrependFloat32Slot(70, float(guidance_embed), 3.5)
    b.PrependBoolSlot(71, bool(resolution_dependent_shift), True)
    root = b.EndObject()
    b.Finish(root)
    return bytes(b.Output())


# ---------------------------------------------------------------------------
# 68-Byte CCV Tensor Codec (`CCV_16F` images + `CCV_8U` binary masks)
# ---------------------------------------------------------------------------


def build_ccv_tensor_header(
    width: int, height: int, channels: int, *, is_mask: bool = False
) -> bytes:
    header = bytearray(_TENSOR_HEADER_SIZE)
    if is_mask:
        struct.pack_into(
            "<9I",
            header,
            0,
            0,
            0x1,      # CCV_TENSOR_CPU_MEMORY
            0x2,      # CCV_TENSOR_FORMAT_NCHW
            0x01000,  # CCV_8U
            0,
            height,
            width,
            0,
            0,
        )
    else:
        struct.pack_into(
            "<9I",
            header,
            0,
            0,
            0x1,      # CCV_TENSOR_CPU_MEMORY
            0x2,      # CCV_TENSOR_FORMAT_NCHW
            0x20000,  # CCV_16F
            0,
            1,
            height,
            width,
            channels,
        )
    return bytes(header)


def encode_image_to_ccv_tensor(
    image_or_path: Path | str | Image.Image,
    *,
    width: int | None = None,
    height: int | None = None,
    zero_one: bool = False,
) -> bytes:
    """
    Convert an RGB image (or path) into a 68-byte CCV header + float16 tensor.
    Uses [-1.0, 1.0] by default, or [0.0, 1.0] when `zero_one=True` (e.g. Draw Things Pose hints).
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            rgb = im.convert("RGB")
            if width and height and (rgb.width != width or rgb.height != height):
                rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
    else:
        rgb = image_or_path.convert("RGB")
        if width and height and (rgb.width != width or rgb.height != height):
            rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.uint8)

    h, w, c = arr.shape
    if w % 64 != 0 or h % 64 != 0:
        raise ValueError(f"CCV image tensor dimensions must be 64px aligned, got {w}x{h}")
    if zero_one:
        fp16 = (arr.astype(np.float32) / 255.0).astype("<f2")
    else:
        fp16 = ((arr.astype(np.float32) / 127.5) - 1.0).astype("<f2")
    header = build_ccv_tensor_header(w, h, c, is_mask=False)
    return header + fp16.tobytes()


def encode_mask_to_ccv_tensor(
    mask_or_path: Path | str | Image.Image,
    *,
    width: int | None = None,
    height: int | None = None,
    threshold: int = 127,
) -> bytes:
    """
    Fail-fast CCV binary mask tensor encoder (Directive 5):
    - Enforces 64px alignment
    - Converts palette ('P'/'PA') or transparency-keyed images to RGBA before channel selection
    - Reads alpha channel when non-uniform (`lo < hi`), else luminance `L`
    - Asserts active mask pixel count >= 100 before sending.
    """
    if isinstance(mask_or_path, (str, Path)):
        with Image.open(mask_or_path) as raw_im:
            mask_l = extract_mask_luma(raw_im)
    else:
        mask_l = extract_mask_luma(mask_or_path)

    try:
        if width and height and (mask_l.width != width or mask_l.height != height):
            resized = mask_l.resize((width, height), Image.Resampling.BILINEAR)
            mask_l.close()
            mask_l = resized

        w, h = mask_l.size
        if w < 64 or h < 64 or w % 64 != 0 or h % 64 != 0:
            raise ValueError(f"CCV mask dimensions must be 64px aligned, got {w}x{h}")

        gray = np.asarray(mask_l, dtype=np.uint8)
    finally:
        mask_l.close()

    active_bool = gray > int(threshold)
    active_pixels = int(np.count_nonzero(active_bool))
    if active_pixels < 100:
        raise ValueError(
            f"Fail-fast mask assertion failed: mask contains only {active_pixels} active pixels (< 100)."
        )

    binary = active_bool.astype(np.uint8) * 2
    header = build_ccv_tensor_header(w, h, 1, is_mask=True)
    return header + binary.tobytes()


def decode_ccv_tensor_to_pil(tensor: bytes) -> Image.Image:
    """Decode a CCV `CCV_16F` tensor (uncompressed, zlib, or fpzip) into a PIL RGB/RGBA Image."""
    if len(tensor) < _TENSOR_HEADER_SIZE:
        raise ValueError(f"Tensor buffer too short ({len(tensor)} < {_TENSOR_HEADER_SIZE})")

    int_buffer = np.frombuffer(tensor, dtype="<u4", count=17)
    magic = int(int_buffer[0])
    height, width, channels = map(int, int_buffer[6:9])
    if width <= 0 or height <= 0 or channels not in (1, 3, 4):
        raise ValueError(f"Invalid CCV tensor dimensions: {width}x{height}x{channels}")

    expected_values = width * height * channels
    payload = tensor[_TENSOR_HEADER_SIZE:]

    if magic == _FPZIP_MAGIC:
        if fpzip is None:
            raise RuntimeError(
                "Received fpzip-compressed tensor from Draw Things gRPC, but `fpzip` is not installed."
            )
        decompressed = fpzip.decompress(payload, order="C")
        fp16_data = np.asarray(decompressed, dtype=np.float16).reshape(-1)[:expected_values]
    elif magic == _ZLIB_MAGIC or (
        len(tensor) < _TENSOR_HEADER_SIZE + expected_values * 2
        and len(payload) >= 2
        and payload[0] == 0x78
    ):
        raw_bytes = zlib.decompress(payload)
        fp16_data = np.frombuffer(raw_bytes, dtype="<f2", count=expected_values)
    else:
        expected_bytes = _TENSOR_HEADER_SIZE + expected_values * 2
        if len(tensor) < expected_bytes:
            raise ValueError(
                f"Truncated CCV tensor: expected {expected_bytes} bytes, got {len(tensor)}"
            )
        fp16_data = np.frombuffer(
            tensor, dtype="<f2", count=expected_values, offset=_TENSOR_HEADER_SIZE
        )

    if fp16_data.size != expected_values:
        raise ValueError(
            f"Tensor payload size mismatch: expected {expected_values}, got {fp16_data.size}"
        )
    if np.isnan(fp16_data).any():
        raise ValueError("Tensor payload contains NaN values")

    pixels = np.clip(np.round((fp16_data.astype(np.float32) + 1.0) * 127.5), 0, 255).astype(
        np.uint8
    )
    if channels == 1:
        arr = pixels.reshape((height, width))
        return Image.fromarray(arr, mode="L").convert("RGB")
    arr = pixels.reshape((height, width, channels))
    if channels == 4:
        rgba = arr[:, :, [1, 2, 3, 0]]
        if int(rgba[:, :, 3].min()) >= 180:
            return Image.fromarray(rgba[:, :, :3], mode="RGB")
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(arr, mode="RGB")


def _encode_preview_jpeg(raw_preview: bytes, max_edge: int = 512) -> bytes | None:
    """Decode a Draw Things gRPC `preview_image` frame (CCV tensor or encoded image) into JPEG bytes."""
    if not raw_preview:
        return None
    pil_im: Image.Image | None = None
    try:
        pil_im = decode_ccv_tensor_to_pil(raw_preview)
    except Exception:
        try:
            pil_im = Image.open(io.BytesIO(raw_preview))
            pil_im.load()
        except Exception:
            pil_im = None
    if pil_im is None:
        return None
    try:
        rgb = pil_im.convert("RGB")
        if max(rgb.width, rgb.height) > max_edge:
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=78)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# gRPC Transport, Inventory Packs & Endpoint Discovery
# ---------------------------------------------------------------------------


def _open_grpc_channel(host: str, port: int, *, use_tls: bool = True):
    if grpc is None:
        raise RuntimeError("Python `grpcio` package is not installed.")
    target = f"{host}:{int(port)}"
    options = [
        ("grpc.max_send_message_length", _MAX_GRPC_MSG_BYTES),
        ("grpc.max_receive_message_length", _MAX_GRPC_MSG_BYTES),
        ("grpc.enable_http_proxy", 0),
    ]
    if use_tls:
        creds = grpc.ssl_channel_credentials(
            root_certificates=DRAWTHINGS_ROOT_CA_PEM.encode("ascii")
        )
        options.append(("grpc.ssl_target_name_override", "localhost"))
        return grpc.secure_channel(target, creds, options=options)
    return grpc.insecure_channel(target, options=options)


def _should_retry_insecure(err: Exception) -> bool:
    msg = str(err).lower()
    # Check TLS/SSL/HTTP2 handshake tokens BEFORE generic connection errors because
    # grpcio wraps WRONG_VERSION_NUMBER inside `"failed to connect to all addresses; ... Tls handshake failed ... WRONG_VERSION_NUMBER"`.
    if any(
        tok in msg
        for tok in (
            "wrong_version_number",
            "wrong version number",
            "tls handshake",
            "ssl",
            "tls",
            "handshake",
            "certificate",
            "http2",
            "http/2",
            "record layer",
            "eof",
            "frame",
        )
    ):
        return True
    if "connection refused" in msg or "failed to connect to all addresses" in msg:
        return False
    return False


def _echo_once(
    host: str,
    port: int,
    *,
    shared_secret: str | None,
    use_tls: bool,
    timeout: float,
) -> dict[str, Any]:
    req_bytes = encode_echo_request("PanelPress", shared_secret=shared_secret)
    chan = _open_grpc_channel(host, port, use_tls=use_tls)
    try:
        call = chan.unary_unary(
            "/ImageGenerationService/Echo",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        raw_reply = call(req_bytes, timeout=timeout)
        parsed = decode_echo_reply(raw_reply)
        parsed["host"] = host
        parsed["port"] = int(port)
        parsed["transport"] = "tls" if use_tls else "insecure"
        parsed["shared_secret_used"] = bool(shared_secret)
        return parsed
    finally:
        try:
            chan.close()
        except Exception:
            pass


def _resolve_secret(
    *,
    engine: EngineConfig | None = None,
    shared_secret: str | None = None,
) -> str | None:
    if shared_secret is not None:
        return shared_secret or None
    if engine is not None and engine.secret_env:
        return (os.environ.get(engine.secret_env) or "").strip() or None
    return None


def echo_drawthings_grpc(
    host: str,
    port: int = DEFAULT_GRPC_PORT,
    *,
    engine: EngineConfig | None = None,
    shared_secret: str | None = None,
    use_tls: bool | None = None,
    timeout: float = 2.0,
) -> dict[str, Any]:
    """
    Call Draw Things `ImageGenerationService/Echo` on `host:port`.
    Tries TLS (using Draw Things Root CA) first, and retries insecure if TLS fails cleanly.
    """
    secret = _resolve_secret(engine=engine, shared_secret=shared_secret)
    if use_tls is False:
        return _echo_once(host, port, shared_secret=secret, use_tls=False, timeout=timeout)
    if use_tls is True:
        return _echo_once(host, port, shared_secret=secret, use_tls=True, timeout=timeout)

    try:
        return _echo_once(host, port, shared_secret=secret, use_tls=True, timeout=timeout)
    except Exception as tls_err:
        if _should_retry_insecure(tls_err):
            return _echo_once(host, port, shared_secret=secret, use_tls=False, timeout=timeout)
        raise


def _parse_host_port(spec: str, default_port: int = DEFAULT_GRPC_PORT) -> tuple[str, int]:
    s = spec.strip()
    if "://" in s:
        u = urllib.parse.urlparse(s)
        return (u.hostname or s), int(u.port or default_port)
    if ":" in s and not s.startswith("["):
        h, p = s.rsplit(":", 1)
        if p.isdigit():
            return h.strip(), int(p)
    return s, default_port


class DrawThingsGrpcUnavailableError(ConnectionError):
    """Raised when the Draw Things gRPC socket/endpoint cannot be reached (safe for HTTP fallback)."""


PACK_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "models": {
        "qwen_image_2.1_turbo_q8p.ckpt": {
            "name": "Qwen Image 2.1 Turbo",
            "file": "qwen_image_2.1_turbo_q8p.ckpt",
            "version": "qwen_image_2.1",
            "modifier": "kontext",
            "autoencoder": "qwen_image_2.1_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_i8x.ckpt",
            "default_scale": 24,
            "hires_fix_scale": 40,
            "upcast_attention": False,
            "high_precision_autoencoder": True,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "noise_discretization": {
                "rf": {"_0": {"sigma_min": 0, "sigma_max": 1, "condition_scale": 1000}}
            },
            "media_type": "image",
            "_community": True,
            "_companions": ("qwen_image_2.1_vae_f16.ckpt", "qwen_3_vl_8b_instruct_i8x.ckpt"),
        },
        "qwen_image_2.1_q8p.ckpt": {
            "name": "Qwen Image 2.1",
            "file": "qwen_image_2.1_q8p.ckpt",
            "version": "qwen_image_2.1",
            "modifier": "kontext",
            "autoencoder": "qwen_image_2.1_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_i8x.ckpt",
            "default_scale": 24,
            "hires_fix_scale": 40,
            "upcast_attention": False,
            "high_precision_autoencoder": True,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "noise_discretization": {
                "rf": {"_0": {"sigma_min": 0, "sigma_max": 1, "condition_scale": 1000}}
            },
            "media_type": "image",
            "_community": True,
            "_companions": ("qwen_image_2.1_vae_f16.ckpt", "qwen_3_vl_8b_instruct_i8x.ckpt"),
        },
        "flux_3_klein_q8p.ckpt": {
            "name": "FLUX.3 [klein] 5.6B",
            "file": "flux_3_klein_q8p.ckpt",
            "version": "flux3_5b",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_4b_instruct_i8x.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 24,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "media_type": "image",
            "_community": True,
            "_companions": ("flux_2_vae_f16.ckpt", "qwen_3_vl_4b_instruct_i8x.ckpt"),
        },
        "ideogram_4.6_dev_q8p.ckpt": {
            "name": "Ideogram 4.6 [dev]",
            "file": "ideogram_4.6_dev_q8p.ckpt",
            "version": "ideogram_4.6",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 0,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": ("flux_2_vae_f16.ckpt", "qwen_3_vl_8b_instruct_q8p.ckpt"),
        },
        "ideogram_4.6_dev_q6p.ckpt": {
            "name": "Ideogram 4.6 [dev] (6-bit)",
            "file": "ideogram_4.6_dev_q6p.ckpt",
            "version": "ideogram_4.6",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 0,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": ("flux_2_vae_f16.ckpt", "qwen_3_vl_8b_instruct_q8p.ckpt"),
        },
        "ideogram_4.6_dev_i4x.ckpt": {
            "name": "Ideogram 4.6 [dev] (4-bit S)",
            "file": "ideogram_4.6_dev_i4x.ckpt",
            "version": "ideogram_4.6",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 0,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": ("flux_2_vae_f16.ckpt", "qwen_3_vl_8b_instruct_q8p.ckpt"),
        },
        "krea_2_turbo_q8p.ckpt": {
            "name": "Krea 2 Turbo",
            "file": "krea_2_turbo_q8p.ckpt",
            "version": "krea_2",
            "autoencoder": "qwen_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_4b_q8p.ckpt",
            "clip_encoder": "krea_2_turbo_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 0,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": ("qwen_image_vae_f16.ckpt", "qwen_3_vl_4b_q8p.ckpt"),
        },
        "flux_2_klein_9b_kv_q8p.ckpt": {
            "name": "FLUX.2 [klein] 9B KV",
            "file": "flux_2_klein_9b_kv_q8p.ckpt",
            "version": "flux2_9b",
            "modifier": "kontext_kv",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_8b_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 512,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "media_type": "image",
            "_community": True,
            "_companions": ("flux_2_vae_f16.ckpt", "qwen_3_8b_q8p.ckpt"),
        },
        "minimax_h3_image_q8p.ckpt": {
            "name": "MiniMax H3 Image",
            "file": "minimax_h3_image_q8p.ckpt",
            "version": "minimax_h3_image",
            "modifier": "kontext",
            "autoencoder": "minimax_h3_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_32b_50_i8x.ckpt",
            "default_scale": 64,
            "hires_fix_scale": 96,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "media_type": "image",
            "_community": True,
            "_companions": ("minimax_h3_image_vae_f16.ckpt", "qwen_3_vl_32b_50_i8x.ckpt"),
        },
        "nova_anime_xl_f16.ckpt": {
            "name": "Nova-Anime-XL",
            "file": "nova_anime_xl_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "none",
            "autoencoder": "sdxl_vae_v1.0_f16.ckpt",
            "clip_encoder": "nova_anime_xl_clip_vit_l14_f16.ckpt",
            "text_encoder": "nova_anime_xl_open_clip_vit_bigg14_f16.ckpt",
            "default_scale": 16,
            "upcast_attention": False,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": (
                "nova_anime_xl_clip_vit_l14_f16.ckpt",
                "nova_anime_xl_open_clip_vit_bigg14_f16.ckpt",
                "sdxl_vae_v1.0_f16.ckpt",
            ),
        },
        "wai_shuffle_noob_f16.ckpt": {
            "name": "WAI-SHUFFLE-NOOB",
            "file": "wai_shuffle_noob_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "none",
            "autoencoder": "sdxl_vae_v1.0_f16.ckpt",
            "clip_encoder": "wai_shuffle_noob_clip_vit_l14_f16.ckpt",
            "text_encoder": "wai_shuffle_noob_open_clip_vit_bigg14_f16.ckpt",
            "default_scale": 16,
            "upcast_attention": False,
            "prefix": "",
            "objective": {"v": {}},
            "media_type": "image",
            "_community": True,
            "_companions": (
                "wai_shuffle_noob_clip_vit_l14_f16.ckpt",
                "wai_shuffle_noob_open_clip_vit_bigg14_f16.ckpt",
                "sdxl_vae_v1.0_f16.ckpt",
            ),
        },
        "z_image_turbo_1.0_q8p.ckpt": {
            "name": "Z Image Turbo 1.0",
            "file": "z_image_turbo_1.0_q8p.ckpt",
            "version": "z_image",
            "modifier": "none",
            "autoencoder": "flux_1_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_4b_instruct_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 24,
            "upcast_attention": False,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1000}},
            "media_type": "image",
            "_community": False,
            "_companions": ("qwen_3_vl_4b_instruct_q8p.ckpt", "flux_1_vae_f16.ckpt"),
        },
        "anima_turbo_1.0_q8p.ckpt": {
            "name": "Anima Turbo 1.0 (8-bit)",
            "file": "anima_turbo_1.0_q8p.ckpt",
            "version": "cosmos2.5_2b",
            "autoencoder": "qwen_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_0.6b_q8p.ckpt",
            "clip_encoder": "anima_turbo_1.0_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 512,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1}},
            "media_type": "image",
            "_community": True,
            "_companions": ("qwen_image_vae_f16.ckpt", "qwen_3_0.6b_q8p.ckpt"),
        },
        "anima_aesthetic_1.1_q8p.ckpt": {
            "name": "Anima Aesthetic 1.1 (8-bit)",
            "file": "anima_aesthetic_1.1_q8p.ckpt",
            "version": "cosmos2.5_2b",
            "autoencoder": "qwen_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_0.6b_q8p.ckpt",
            "clip_encoder": "anima_aesthetic_1.1_q8p.ckpt",
            "default_scale": 16,
            "hires_fix_scale": 32,
            "upcast_attention": False,
            "high_precision_autoencoder": False,
            "padded_text_encoding_length": 512,
            "prefix": "",
            "objective": {"u": {"condition_scale": 1}},
            "media_type": "image",
            "_community": True,
            "_companions": ("qwen_image_vae_f16.ckpt", "qwen_3_0.6b_q8p.ckpt"),
        },
        "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt": {
            "name": "DreamShaper XL v2.1 Turbo (8-bit)",
            "file": "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "none",
            "autoencoder": "sdxl_vae_v1.0_f16.ckpt",
            "clip_encoder": "dreamshaper_xl_v2.1_turbo_clip_vit_l14_f16.ckpt",
            "text_encoder": "dreamshaper_xl_v2.1_turbo_open_clip_vit_bigg14_f16.ckpt",
            "default_scale": 16,
            "upcast_attention": False,
            "prefix": "",
            "media_type": "image",
            "_community": True,
            "_companions": (
                "sdxl_vae_v1.0_f16.ckpt",
                "dreamshaper_xl_v2.1_turbo_clip_vit_l14_f16.ckpt",
                "dreamshaper_xl_v2.1_turbo_open_clip_vit_bigg14_f16.ckpt",
            ),
        },
        "playground_v2.5_q6p_q8p.ckpt": {
            "name": "Playground v2.5 (8-bit)",
            "file": "playground_v2.5_q6p_q8p.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "none",
            "conditioning": "noise",
            "autoencoder": "sdxl_vae_v1.0_f16.ckpt",
            "clip_encoder": "clip_vit_l14_f16.ckpt",
            "text_encoder": "open_clip_vit_bigg14_f16.ckpt",
            "default_scale": 16,
            "upcast_attention": False,
            "prefix": "",
            "objective": {"edm": {"sigma_data": 0.5}},
            "noise_discretization": {
                "edm": {"_0": {"sigma_min": 0.002, "sigma_data": 0.5, "sigma_max": 80}}
            },
            "latents_mean": [-1.6574, 1.886, -1.383, 2.5155],
            "latents_std": [8.4927, 5.9022, 6.5498, 5.2299],
            "latents_scaling_factor": 0.5,
            "media_type": "image",
            "_community": True,
            "_companions": (
                "sdxl_vae_v1.0_f16.ckpt",
                "clip_vit_l14_f16.ckpt",
                "open_clip_vit_bigg14_f16.ckpt",
            ),
        },
    },
    "loras": {
        "fooocus_inpaint_v2.6_lora_q8p.ckpt": {
            "name": "Fooocus Inpaint v2.6 (8-bit)",
            "file": "fooocus_inpaint_v2.6_lora_q8p.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": False,
            "_companions": (),
        },
        "sdxl_lightning_8_step_lora_f16.ckpt": {
            "name": "SDXL Lightning 8-Step",
            "file": "sdxl_lightning_8_step_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "is_consistency_model": True,
            "_community": True,
            "_companions": (),
        },
        "dmd2_sdxl_4_step_lora_f16.ckpt": {
            "name": "DMD2 SDXL 4-Step",
            "file": "dmd2_sdxl_4_step_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "fix_hands_slider_lora_f16.ckpt": {
            "name": "Fix Hands Slider",
            "file": "fix_hands_slider_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "pixel_art_xl_v1.1_lora_f16.ckpt": {
            "name": "Pixel Art XL v1.1",
            "file": "pixel_art_xl_v1.1_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "papercut_sdxl_lora_f16.ckpt": {
            "name": "Papercut SDXL",
            "file": "papercut_sdxl_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "papercut ",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "ccxl_mucha_art_style_lora_f16.ckpt": {
            "name": "CCXL-Mucha Art Style",
            "file": "ccxl_mucha_art_style_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "ccxl-mucha ",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "qwen_edit_2509_relight_lora_f16.ckpt": {
            "name": "Qwen Edit Relight",
            "file": "qwen_edit_2509_relight_lora_f16.ckpt",
            "version": "qwen_image",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "qwen_edit_2509_multiple_angles_lora_f16.ckpt": {
            "name": "Qwen Edit Multiple Angles",
            "file": "qwen_edit_2509_multiple_angles_lora_f16.ckpt",
            "version": "qwen_image",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "qwen_edit_2509_fusion_lora_f16.ckpt": {
            "name": "Qwen Edit 2509 Fusion",
            "file": "qwen_edit_2509_fusion_lora_f16.ckpt",
            "version": "qwen_image",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "qwen_edit_2509_white_to_scene_lora_f16.ckpt": {
            "name": "Qwen Edit 2509 White to Scene",
            "file": "qwen_edit_2509_white_to_scene_lora_f16.ckpt",
            "version": "qwen_image",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "pony__people_s_works_v8_illusv_2.0_stable_lora_f16.ckpt": {
            "name": "Pony People's Works v8 Illusv 2.0",
            "file": "pony__people_s_works_v8_illusv_2.0_stable_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "hyper_sdxl_8_step_lora_f16.ckpt": {
            "name": "Hyper SDXL 8-Step",
            "file": "hyper_sdxl_8_step_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "is_consistency_model": True,
            "_community": True,
            "_companions": (),
        },
        "smiling_slider_lora_f16.ckpt": {
            "name": "Smiling Slider",
            "file": "smiling_slider_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "surprised_look_slider_lora_f16.ckpt": {
            "name": "Surprised Look Slider",
            "file": "surprised_look_slider_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
        "age_slider_lora_f16.ckpt": {
            "name": "Age Slider",
            "file": "age_slider_lora_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "prefix": "",
            "is_lo_ha": False,
            "_community": True,
            "_companions": (),
        },
    },
    "control_nets": {
        "ip_adapter_plus_xl_base_open_clip_h14_f16.ckpt": {
            "name": "IP Adapter Plus (SDXL Base)",
            "file": "ip_adapter_plus_xl_base_open_clip_h14_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "shuffle",
            "type": "ipadapterplus",
            "image_encoder": "open_clip_vit_h14_vision_model_f16.ckpt",
            "global_average_pooling": False,
            "_community": False,
            "_companions": ("open_clip_vit_h14_vision_model_f16.ckpt",),
        },
        "ip_adapter_plus_face_xl_base_open_clip_h14_f16.ckpt": {
            "name": "IP Adapter Plus Face (SDXL Base)",
            "file": "ip_adapter_plus_face_xl_base_open_clip_h14_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "modifier": "shuffle",
            "type": "ipadapterplus",
            "image_encoder": "open_clip_vit_h14_vision_model_f16.ckpt",
            "global_average_pooling": False,
            "_community": False,
            "_companions": ("open_clip_vit_h14_vision_model_f16.ckpt",),
        },
        "controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt": {
            "name": "Xinsir Union ProMax (SDXL, ControlNet)",
            "file": "controlnet_xinsir_union_promax_sdxl_1.0_f16.ckpt",
            "version": "sdxl_base_v0.9",
            "type": "controlnetunion",
            "global_average_pooling": False,
            "transformer_blocks": [],
            "_community": True,
            "_companions": (),
        },
    },
    "upscalers": {
        "realesrgan_x4plus_anime_6b_f16.ckpt": {
            "name": "Real-ESRGAN X4+ Anime",
            "file": "realesrgan_x4plus_anime_6b_f16.ckpt",
            "scale_factor": 4,
            "blocks": 6,
            "_community": False,
            "_companions": (),
        },
        "esrgan_4x_universal_upscaler_v2_sharp_f16.ckpt": {
            "name": "UniversalUpscaler V2 Sharp",
            "file": "esrgan_4x_universal_upscaler_v2_sharp_f16.ckpt",
            "scale_factor": 4,
            "blocks": 23,
            "_community": False,
            "_companions": (),
        },
    },
}


def _clean_zoo_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in spec.items() if not str(k).startswith("_")}


def _enrich_inventory_from_files(inv: dict[str, Any]) -> dict[str, Any]:
    """
    Synthesize known built-in & community Draw Things Zoo entries into `inv` when their
    `.ckpt` + required companion files exist in `Echo.files`.
    """
    files_set = {str(f).strip() for f in (inv.get("files") or []) if f}
    native_map = inv.setdefault("_native_inventory_files", {})
    for bucket in ("models", "loras", "control_nets", "upscalers"):
        existing_list = inv.setdefault(bucket, [])
        existing_files = {
            str(x.get("file") or "").strip() for x in existing_list if isinstance(x, dict)
        }
        if bucket not in native_map:
            native_map[bucket] = sorted(f for f in existing_files if f)
        if not files_set:
            continue
        for fname, spec in PACK_MODEL_SPECS.get(bucket, {}).items():
            if fname in existing_files or fname not in files_set:
                continue
            companions = spec.get("_companions") or ()
            if all(comp in files_set for comp in companions):
                existing_list.append(_clean_zoo_spec(spec))
                existing_files.add(fname)
    return inv


def build_auto_metadata_override(
    *,
    model: str | None = None,
    loras: list[dict[str, Any]] | None = None,
    controls: list[dict[str, Any]] | None = None,
    extra_override: dict[str, Any] | None = None,
    inventory: dict[str, Any] | None = None,
) -> bytes | None:
    """
    Build `MetadataOverride` protobuf bytes for community models/LoRAs/ControlNets so Draw Things
    accepts uploaded community `.ckpt` files cleanly over gRPC without clobbering native
    server-reported Echo metadata.
    """
    models_ovr: list[dict[str, Any]] = list((extra_override or {}).get("models") or [])
    loras_ovr: list[dict[str, Any]] = list((extra_override or {}).get("loras") or [])
    cns_ovr: list[dict[str, Any]] = list((extra_override or {}).get("control_nets") or [])
    tis_ovr: list[dict[str, Any]] = list(
        (extra_override or {}).get("textual_inversions") or []
    )
    ups_ovr: list[dict[str, Any]] = list((extra_override or {}).get("upscalers") or [])

    def _native_files_for(bucket: str) -> set[str]:
        if not isinstance(inventory, dict):
            return set()
        native_map = inventory.get("_native_inventory_files")
        if isinstance(native_map, dict) and bucket in native_map:
            raw = native_map.get(bucket) or []
            return {str(f).strip().lower() for f in raw if str(f or "").strip()}
        return {
            str(x.get("file") or "").strip().lower()
            for x in (inventory.get(bucket) or [])
            if isinstance(x, dict) and str(x.get("file") or "").strip()
        }

    native_models = _native_files_for("models")
    native_loras = _native_files_for("loras")
    native_controls = _native_files_for("control_nets")

    if model:
        spec = PACK_MODEL_SPECS["models"].get(str(model).strip())
        if (
            spec
            and spec.get("_community")
            and spec["file"].lower() not in native_models
            and not any(m.get("file") == spec["file"] for m in models_ovr)
        ):
            clean = _clean_zoo_spec(spec)
            clean.pop("media_type", None)
            models_ovr.append(clean)

    for l_item in loras or []:
        lf = str(l_item.get("file") or "").strip() if isinstance(l_item, dict) else ""
        spec = PACK_MODEL_SPECS["loras"].get(lf)
        if (
            spec
            and spec.get("_community")
            and spec["file"].lower() not in native_loras
            and not any(x.get("file") == spec["file"] for x in loras_ovr)
        ):
            loras_ovr.append(_clean_zoo_spec(spec))

    for c_item in controls or []:
        cf = str(c_item.get("file") or "").strip() if isinstance(c_item, dict) else ""
        spec = PACK_MODEL_SPECS["control_nets"].get(cf)
        if (
            spec
            and spec.get("_community")
            and spec["file"].lower() not in native_controls
            and not any(x.get("file") == spec["file"] for x in cns_ovr)
        ):
            cns_ovr.append(_clean_zoo_spec(spec))

    if not (models_ovr or loras_ovr or cns_ovr or tis_ovr or ups_ovr):
        return None
    return encode_metadata_override(
        models=models_ovr or None,
        loras=loras_ovr or None,
        control_nets=cns_ovr or None,
        textual_inversions=tis_ovr or None,
        upscalers=ups_ovr or None,
    )


VIDEO_MODEL_VERSIONS: set[str] = {
    "wan_v2.1_1.3b",
    "wan_v2.1_14b",
    "wan_v2.2_5b",
    "hunyuan_video",
    "ltx2",
    "ltx2.3",
    "svd_i2v",
}
_VIDEO_FILE_TOKENS = (
    "wan_v2",
    "wan2",
    "_t2v_",
    "_i2v_",
    "hunyuan_video",
    "ltx_2",
    "ltx2",
    "svd_i2v",
)


def is_video_model_spec(spec: dict[str, Any] | str | None) -> bool:
    """Return True if a Draw Things model spec/filename is a video model."""
    if isinstance(spec, dict):
        ver = str(spec.get("version") or "").strip().lower()
        if ver in VIDEO_MODEL_VERSIONS:
            return True
        fname = str(spec.get("file") or spec.get("name") or "").strip().lower()
    else:
        fname = str(spec or "").strip().lower()
    return any(tok in fname for tok in _VIDEO_FILE_TOKENS)


def get_still_image_models(inventory: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Filter Draw Things inventory `models` to still-image checkpoints (excluding video models)."""
    models = (inventory or {}).get("models") or []
    return [
        m
        for m in models
        if isinstance(m, dict) and m.get("file") and not is_video_model_spec(m)
    ]


def get_compatible_loras(
    inventory: dict[str, Any] | None, model_spec: dict[str, Any] | str | None = None
) -> list[dict[str, Any]]:
    """Filter installed Draw Things LoRAs matching the selected base model's `version`."""
    loras = [
        lora for lora in ((inventory or {}).get("loras") or []) if isinstance(lora, dict) and lora.get("file")
    ]
    if not model_spec:
        return loras
    target_ver = ""
    if isinstance(model_spec, dict):
        target_ver = str(model_spec.get("version") or "").strip().lower()
    else:
        fname = str(model_spec).strip().lower()
        for m in (inventory or {}).get("models") or []:
            if isinstance(m, dict) and str(m.get("file") or "").strip().lower() == fname:
                target_ver = str(m.get("version") or "").strip().lower()
                break
    if not target_ver:
        return loras
    return [
        lora
        for lora in loras
        if not str(lora.get("version") or "").strip()
        or str(lora.get("version") or "").strip().lower() == target_ver
    ]


def pick_default_model_from_inventory(inventory: dict[str, Any]) -> str | None:
    """Choose a sensible default STILL-IMAGE model filename from a gRPC Echo inventory."""
    still_models = get_still_image_models(inventory)
    preferred_tokens = (
        "qwen_image_2.1",
        "flux_3_klein",
        "ideogram_4.6",
        "flux_2_klein",
        "illustrious",
        "nova",
        "hassaku",
        "pony",
        "sdxl",
        "flux",
        "qwen",
        "z_image",
        "chroma",
    )
    for tok in preferred_tokens:
        for m in still_models:
            fname = str(m.get("file") or "").strip()
            name = str(m.get("name") or "").strip()
            if fname and (tok in fname.lower() or tok in name.lower()):
                return fname
    for m in still_models:
        fname = str(m.get("file") or "").strip()
        if fname:
            return fname
    for f in inventory.get("files") or []:
        f_str = str(f)
        if f_str.lower().endswith(".ckpt") and not is_video_model_spec(f_str):
            if any(
                skip in f_str.lower()
                for skip in ("lora", "vae", "clip_", "umt5", "siglip", "moondream", "esrgan", "vace")
            ):
                continue
            return f_str
    return None


def _build_candidates_for_engine(
    explicit_target: str | None,
    ports: tuple[int, ...] | None,
    *,
    engine: EngineConfig | None = None,
) -> list[tuple[str, int]]:
    extra = (engine.extra if engine else {}) or {}
    default_port = int(extra.get("default_port") or DEFAULT_GRPC_PORT)
    resolved_ports = ports if ports is not None else (default_port,)

    target_arg = str(explicit_target or "").strip()
    if (not target_arg or target_arg == "auto") and engine and engine.endpoint:
        target_arg = engine.endpoint.strip()

    candidates: list[tuple[str, int]] = []
    if target_arg and target_arg.lower() != "auto" and not target_arg.startswith("ts://"):
        host, port = _parse_host_port(target_arg, default_port)
        candidates.append((host, port))
        if extra.get("tailscale_discover") or host.lower().endswith(".ts.net"):
            try:
                from panelpress.adapters.drawthings_client import discover_tailscale_peer_hosts

                match_tokens = tuple(str(t) for t in (extra.get("match_tokens") or ()) if t)
                os_match = str(extra.get("os_match") or "").strip() or None
                for h in discover_tailscale_peer_hosts(
                    match_tokens=match_tokens,
                    os_match=os_match,
                    primary_hostname=str(extra.get("primary_hostname") or host),
                ):
                    for p in resolved_ports:
                        if (h, int(p)) not in candidates:
                            candidates.append((h, int(p)))
            except Exception:
                pass
        return candidates

    # Tailscale discovery mode (`auto` or `ts://token1,token2`)
    match_tokens_list = [str(t) for t in (extra.get("match_tokens") or ()) if t]
    if target_arg.startswith("ts://"):
        raw_tokens = target_arg[5:].strip()
        for tok in raw_tokens.split(","):
            t = tok.strip()
            if t and t not in match_tokens_list:
                match_tokens_list.append(t)
    os_match = str(extra.get("os_match") or "").strip() or None
    primary_hostname = str(extra.get("primary_hostname") or "").strip() or None

    try:
        from panelpress.adapters.drawthings_client import discover_tailscale_peer_hosts

        for h in discover_tailscale_peer_hosts(
            match_tokens=tuple(match_tokens_list),
            os_match=os_match,
            primary_hostname=primary_hostname,
        ):
            for p in resolved_ports:
                if (h, int(p)) not in candidates:
                    candidates.append((h, int(p)))
    except Exception:
        pass
    return candidates


def discover_drawthings_grpc_endpoint(
    explicit_target: str | None = "auto",
    ports: tuple[int, ...] | None = None,
    *,
    host_id: str = "default",
    engine: EngineConfig | None = None,
    shared_secret: str | None = None,
    timeout: float = 1.5,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Locate a live Draw Things gRPC endpoint (`Echo` RPC) from `EngineConfig` or explicit target.
    Caches per normalized engine key (`norm_host_id`).
    """
    if grpc is None:
        raise DrawThingsGrpcUnavailableError("Python `grpcio` package is not installed.")

    norm_host_id = normalize_engine_key(engine if engine is not None else host_id)
    eff_target = (explicit_target or "").strip()
    is_auto_cacheable = (not eff_target or eff_target == "auto")

    if is_auto_cacheable and not force_refresh:
        with _GRPC_CACHE_LOCK:
            entry = _GRPC_ENDPOINT_CACHE.get(norm_host_id)
            if isinstance(entry, dict):
                ts = float(entry.get("ts") or 0.0)
                cached = entry.get("data")
                if isinstance(cached, dict) and (time.monotonic() - ts) < _GRPC_CACHE_TTL_SEC:
                    return json.loads(json.dumps(cached))

    candidates = _build_candidates_for_engine(eff_target, ports, engine=engine)
    last_err: Exception | None = None
    saw_secret_missing: dict[str, Any] | None = None

    for host, port in candidates:
        try:
            echo = echo_drawthings_grpc(
                host,
                port,
                engine=engine,
                shared_secret=shared_secret,
                timeout=timeout,
            )
            inv = echo.get("override") or {
                "models": [],
                "loras": [],
                "control_nets": [],
                "textual_inversions": [],
                "upscalers": [],
            }
            inv["files"] = list(echo.get("files") or [])
            _enrich_inventory_from_files(inv)
            for m in inv.get("models") or []:
                if isinstance(m, dict):
                    m.setdefault(
                        "media_type", "video" if is_video_model_spec(m) else "image"
                    )
            default_model = pick_default_model_from_inventory(inv)
            result = {
                "host_id": norm_host_id,
                "host": host,
                "port": port,
                "transport": echo.get("transport", "tls"),
                "url": f"grpc+{echo.get('transport', 'tls')}://{host}:{port}",
                "message": echo.get("message", ""),
                "server_identifier": echo.get("server_identifier", 0),
                "shared_secret_missing": bool(echo.get("shared_secret_missing")),
                "model": default_model,
                "inventory": inv,
            }
            if result["shared_secret_missing"]:
                saw_secret_missing = result
                continue
            if is_auto_cacheable:
                with _GRPC_CACHE_LOCK:
                    _GRPC_ENDPOINT_CACHE[norm_host_id] = {
                        "ts": time.monotonic(),
                        "data": json.loads(json.dumps(result)),
                    }
            return result
        except Exception as err:
            last_err = err
            continue

    if saw_secret_missing is not None:
        return saw_secret_missing

    label = engine.name if engine else norm_host_id
    raise DrawThingsGrpcUnavailableError(
        f"{label} gRPC server unreachable on {[f'{h}:{p}' for h, p in candidates]}: {last_err}"
    )


def invalidate_drawthings_grpc_cache(engine_or_id: EngineConfig | str | None = None) -> None:
    """Invalidate cached gRPC discovery/inventory for a specific engine or all engines."""
    with _GRPC_CACHE_LOCK:
        if engine_or_id is None:
            _GRPC_ENDPOINT_CACHE.clear()
        else:
            _GRPC_ENDPOINT_CACHE.pop(normalize_engine_key(engine_or_id), None)


def files_exist_on_drawthings_grpc(
    host: str,
    port: int = DEFAULT_GRPC_PORT,
    filenames: list[str] | None = None,
    *,
    shared_secret: str | None = None,
    use_tls: bool = True,
    timeout: float = 4.0,
) -> dict[str, bool]:
    req = encode_file_list_request(list(filenames or []), shared_secret=shared_secret)
    chan = _open_grpc_channel(host, port, use_tls=use_tls)
    try:
        call = chan.unary_unary(
            "/ImageGenerationService/FilesExist",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        raw = call(req, timeout=timeout)
        return decode_file_existence_response(raw)["map"]
    finally:
        try:
            chan.close()
        except Exception:
            pass


def _compute_file_sha256_and_size(path: Path) -> tuple[bytes, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
            total += len(blk)
    return h.digest(), total


def upload_file_to_drawthings_grpc(
    local_path: Path | str,
    *,
    remote_filename: str | None = None,
    host: str | None = "auto",
    host_id: str = "default",
    engine: EngineConfig | None = None,
    shared_secret: str | None = None,
    chunk_size: int = 1024 * 1024,
    max_inflight_chunks: int = 16,
    skip_if_exists: bool = True,
    timeout: float = 3600.0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """
    Stream a `.ckpt` or `.ckpt-tensordata` file directly into Draw Things via
    `/ImageGenerationService/UploadFile` with SHA-256 verification and proper per-host cache invalidation.
    """
    norm_host_id = normalize_engine_key(engine if engine is not None else host_id)
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"Upload source file not found: {src}")
    fname = str(remote_filename or src.name).strip()
    if not (fname.endswith(".ckpt") or fname.endswith(".ckpt-tensordata")):
        raise ValueError(
            f"Draw Things UploadFile only allows .ckpt or .ckpt-tensordata filenames, got '{fname}'"
        )

    endpoint = discover_drawthings_grpc_endpoint(
        host or "auto",
        host_id=norm_host_id,
        engine=engine,
        shared_secret=shared_secret,
        timeout=3.0,
    )
    if endpoint.get("shared_secret_missing"):
        secret_var = engine.secret_env if engine and engine.secret_env else "secret"
        raise PermissionError(
            f"{norm_host_id} gRPC server requires a Shared Secret (`{secret_var}`)."
        )

    ep_host = str(endpoint["host"])
    ep_port = int(endpoint["port"])
    use_tls = endpoint.get("transport", "tls") == "tls"
    secret = _resolve_secret(engine=engine, shared_secret=shared_secret)

    if skip_if_exists:
        pre = files_exist_on_drawthings_grpc(
            ep_host, ep_port, [fname], shared_secret=secret, use_tls=use_tls, timeout=5.0
        )
        if pre.get(fname):
            return {
                "ok": True,
                "skipped": True,
                "verified": True,
                "filename": fname,
                "bytes": src.stat().st_size,
                "elapsed_sec": 0.0,
                "url": endpoint["url"],
            }

    t0 = time.time()
    sha_digest, total_size = _compute_file_sha256_and_size(src)
    c_size = max(64 * 1024, min(4 * 1024 * 1024, int(chunk_size)))
    max_inflight_bytes = max(c_size, int(max_inflight_chunks) * c_size)

    cv = threading.Condition()
    state: dict[str, Any] = {
        "init_acked": False,
        "acked_offset": 0,
        "sent_offset": 0,
        "stop": False,
    }

    def _req_iter():
        init_msg = encode_init_upload_request(fname, sha_digest, total_size)
        yield encode_file_upload_request(init_request=init_msg, shared_secret=secret)

        with cv:
            while not state["init_acked"] and not state["stop"]:
                cv.wait(timeout=0.5)
            if state["stop"]:
                return

        offset = 0
        with src.open("rb") as fh:
            while offset < total_size:
                with cv:
                    while (offset - state["acked_offset"]) >= max_inflight_bytes and not state[
                        "stop"
                    ]:
                        cv.wait(timeout=0.5)
                    if state["stop"]:
                        return
                buf = fh.read(c_size)
                if not buf:
                    break
                chunk_msg = encode_file_chunk(buf, "", offset)
                yield encode_file_upload_request(chunk=chunk_msg, shared_secret=secret)
                offset += len(buf)
                with cv:
                    state["sent_offset"] = offset

    chan = _open_grpc_channel(ep_host, ep_port, use_tls=use_tls)
    try:
        call = chan.stream_stream(
            "/ImageGenerationService/UploadFile",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        resp_iter = call(_req_iter(), timeout=timeout)
        for raw_resp in resp_iter:
            parsed = decode_upload_response(raw_resp)
            if not parsed.get("chunk_upload_success"):
                msg = parsed.get("message") or "UploadFile chunk rejected by server"
                raise RuntimeError(f"Draw Things UploadFile failed for '{fname}': {msg}")
            rx_off = int(parsed.get("received_offset") or 0)
            with cv:
                state["init_acked"] = True
                if rx_off > state["acked_offset"]:
                    state["acked_offset"] = rx_off
                cv.notify_all()
            if progress_cb is not None:
                try:
                    progress_cb(rx_off, total_size)
                except Exception:
                    pass
    finally:
        with cv:
            state["stop"] = True
            cv.notify_all()
        try:
            chan.close()
        except Exception:
            pass

    post = files_exist_on_drawthings_grpc(
        ep_host, ep_port, [fname], shared_secret=secret, use_tls=use_tls, timeout=8.0
    )
    verified = bool(post.get(fname))
    if not verified:
        raise RuntimeError(
            f"UploadFile finished for '{fname}', but FilesExist returned False."
        )

    # Proper per-host cache invalidation without polluting top-level dict keys
    with _GRPC_CACHE_LOCK:
        _GRPC_ENDPOINT_CACHE.pop(norm_host_id, None)

    return {
        "ok": True,
        "skipped": False,
        "verified": verified,
        "filename": fname,
        "sha256": sha_digest.hex(),
        "bytes": total_size,
        "elapsed_sec": round(time.time() - t0, 2),
        "url": endpoint["url"],
    }


_ACTIVE_GRPC_STREAMS_LOCK = threading.Lock()
_ACTIVE_GRPC_STREAMS: set[Any] = set()
_ACTIVE_GRPC_STREAMS_BY_HOST: dict[str, set[Any]] = {}


def cancel_active_grpc_streams_for_host(host_id: str = "default") -> int:
    """Cancel currently-open Draw Things gRPC generation streams for a specific engine/host."""
    norm = normalize_engine_key(host_id)
    with _ACTIVE_GRPC_STREAMS_LOCK:
        streams = list(_ACTIVE_GRPC_STREAMS_BY_HOST.get(norm) or ())
    cancelled = 0
    has_real_stream = False
    for st in streams:
        try:
            if hasattr(st, "cancel"):
                st.cancel()
                cancelled += 1
                if "mock" not in type(st).__module__.lower():
                    has_real_stream = True
        except Exception:
            pass
    if cancelled > 0 and has_real_stream:
        # Yield 25ms so gRPC iomgr flushes HTTP/2 RST_STREAM to the peer before DELETE /approval returns (well under 50ms SLA).
        time.sleep(0.025)
    return cancelled


def cancel_all_active_grpc_streams() -> int:
    """Cancel every currently-open Draw Things gRPC generation stream immediately."""
    with _ACTIVE_GRPC_STREAMS_LOCK:
        streams = list(_ACTIVE_GRPC_STREAMS)
    cancelled = 0
    for st in streams:
        try:
            if hasattr(st, "cancel"):
                st.cancel()
                cancelled += 1
        except Exception:
            pass
    return cancelled


def _compute_kontext_ref_size(ref_path: Path, *, max_side: int) -> tuple[int, int]:
    """Compute aspect-preserving 64px-aligned reference dimensions bounded to `max_side`."""
    try:
        with Image.open(ref_path) as im:
            rw, rh = im.size
    except Exception:
        rw, rh = max_side, max_side
    rw = max(64, int(rw))
    rh = max(64, int(rh))
    longest = max(rw, rh)
    if longest > max_side:
        scale = float(max_side) / float(longest)
    elif longest < 256:
        scale = 256.0 / float(longest)
    else:
        scale = 1.0
    tw = max(128, min(max_side, int(round((rw * scale) / 64.0)) * 64))
    th = max(128, min(max_side, int(round((rh * scale) / 64.0)) * 64))
    return (tw, th)


def _build_kontext_composite_ref_image(
    ref_paths: list[Path], *, tile_size: int = 256
) -> Image.Image:
    """Stitch 2-4 reference images onto one compact 64px-aligned RGB contact plate (`refs=1`)."""
    capped = [Path(p) for p in ref_paths[:4] if p]
    cols = 2
    rows = 1 if len(capped) <= 2 else 2
    canvas_w = cols * tile_size
    canvas_h = rows * tile_size
    canvas = Image.new("RGB", (canvas_w, canvas_h), (240, 240, 240))
    pad = 8
    box_dim = max(64, tile_size - 2 * pad)
    for idx, rp in enumerate(capped):
        col = idx % cols
        row = idx // cols
        with Image.open(rp) as src_im:
            rgb = src_im.convert("RGB")
            rw, rh = rgb.size
            if rw > 0 and rh > 0:
                scale = min(float(box_dim) / float(rw), float(box_dim) / float(rh))
                nw = max(1, int(round(rw * scale)))
                nh = max(1, int(round(rh * scale)))
                resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                ox = col * tile_size + (tile_size - nw) // 2
                oy = row * tile_size + (tile_size - nh) // 2
                canvas.paste(resized, (ox, oy))
    return canvas


def extract_single_subject_ref_for_kontext(
    ref_path: Path,
    cache_dir: Path,
    *,
    portrait_only: bool = True,
    head_only: bool = False,
) -> Path:
    """
    Crop a multi-view character turnaround sheet down to a clean single front-facing
    head/neck (`head_only=True`), upper bust (`portrait_only=True`), or full front figure,
    avoiding Qwen 2.1 Kontext cloning the 3-view turnaround grid or leaking attire.
    Returns `ref_path` unchanged if it does not look like a light-bg turnaround sheet.
    """
    try:
        with Image.open(ref_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # Support 832x1216 (0.68) portraits, 1024x1024 (1.0), 1344x768 (1.75), and 1920x1024 (1.875) sheets
            if w < 256 or h < 256 or not (0.50 <= (w / float(h)) <= 2.35):
                return ref_path
            arr = np.asarray(rgb, dtype=np.float32)

        patch = 12
        corners = [
            arr[:patch, :patch],
            arr[:patch, -patch:],
            arr[-patch:, :patch],
            arr[-patch:, -patch:],
        ]
        light_corners = [
            c for c in corners if float(c.mean()) >= 195.0 and float(c.std()) <= 28.0
        ]
        name_low = f"{ref_path.parent.name}/{ref_path.name}".lower()
        looks_like_sheet = (
            ("sheet" in name_low)
            or ("turnaround" in name_low)
            or (len(light_corners) >= 3)
        )
        if not looks_like_sheet or len(light_corners) < 3:
            return ref_path

        bg_color = np.median(
            np.concatenate([c.reshape(-1, 3) for c in light_corners], axis=0), axis=0
        )
        # Threshold 28.0 ignores subtle studio divider hairlines (~RGB 230 vs 255) on stitched sheets
        ink_mask = np.max(np.abs(arr - bg_color), axis=2) > 28.0
        # Exclude narrow top/bottom header/footer label strips when searching for gutters
        y_band_top = int(0.055 * h) if (w / float(h)) >= 1.65 else 0
        y_band_bot = int(0.945 * h) if (w / float(h)) >= 1.65 else h
        body_ink = ink_mask[y_band_top:y_band_bot, :]

        # Detect multi-row studio grids (e.g. 2x3 chubby-character sheets) and isolate Row 1 first
        row1_bot = y_band_bot
        has_row_split = False
        if body_ink.size:
            row_ink = body_ink.mean(axis=1)
            bh = body_ink.shape[0]
            mid_lo, mid_hi = int(0.28 * bh), int(0.72 * bh)
            empty_rows = row_ink < 0.015
            min_gutter_h = max(8, int(0.015 * bh))
            run = 0
            for y in range(mid_lo, mid_hi):
                if empty_rows[y]:
                    run += 1
                    if (
                        run >= min_gutter_h
                        and float(row_ink[: max(1, y - run + 1)].max()) > 0.08
                        and float(row_ink[min(bh - 1, y + 1) :].max()) > 0.08
                    ):
                        row1_bot = y_band_top + max(1, y - run // 2)
                        has_row_split = True
                        break
                else:
                    run = 0

        row1_ink = ink_mask[y_band_top:row1_bot, :]
        col_ink = row1_ink.mean(axis=0) if row1_ink.size else ink_mask.mean(axis=0)

        lo = max(1, int(0.24 * w))
        hi = min(w - 2, int(0.50 * w))
        if hi <= lo:
            return ref_path
        gutter_rel = int(np.argmin(col_ink[lo:hi]))
        x_split = lo + gutter_rel
        has_col_split = not (
            float(col_ink[x_split]) > 0.08
            or float(col_ink[:x_split].max()) < 0.08
            or float(col_ink[min(w - 1, x_split + 8) :].max()) < 0.08
        )
        if not has_col_split and not has_row_split and not head_only and not portrait_only:
            return ref_path

        crop_x_limit = x_split if has_col_split else w
        left_mask = np.zeros_like(ink_mask[:, :crop_x_limit])
        left_mask[y_band_top:row1_bot, :] = ink_mask[y_band_top:row1_bot, :crop_x_limit]
        ys, xs = np.where(left_mask)
        if len(ys) < 64 or len(xs) < 64:
            return ref_path
        y0, y1 = int(ys.min()), int(ys.max())
        fig_h = max(1, y1 - y0 + 1)

        y_end = y1
        if head_only:
            y_end = min(y1, y0 + max(88, int(0.195 * fig_h)))
            head_mask = left_mask[y0 : y_end + 1, :]
            hys, hxs = np.where(head_mask)
            if len(hxs) >= 32 and len(hys) >= 32:
                x0 = int(hxs.min())
                x1 = int(hxs.max())
                y0 = y0 + int(hys.min())
                y1 = y_end
            else:
                x0, x1 = int(xs.min()), int(xs.max())
                y1 = y_end
        elif portrait_only:
            y_end = min(y1, y0 + max(96, int(0.30 * fig_h)))
            head_mask = left_mask[y0 : y_end + 1, :]
            hys, hxs = np.where(head_mask)
            if len(hxs) >= 32 and len(hys) >= 32:
                x0 = int(hxs.min())
                x1 = int(hxs.max())
                y0 = y0 + int(hys.min())
                y1 = y_end
            else:
                x0, x1 = int(xs.min()), int(xs.max())
                y1 = y_end
        else:
            x0, x1 = int(xs.min()), int(xs.max())

        crop_w = max(1, x1 - x0 + 1)
        crop_h = max(1, y1 - y0 + 1)
        pad_x = max(12, int(0.12 * crop_w))
        pad_y_top = max(10, int(0.08 * crop_h)) if head_only else max(12, int(0.10 * crop_h))
        pad_y_bot = 4 if head_only else max(12, int(0.10 * crop_h))
        cx0 = max(0, x0 - pad_x)
        cy0 = max(0, y0 - pad_y_top)
        cx1 = min(crop_x_limit, x1 + pad_x)
        cy1 = min(row1_bot, y_end + 4) if head_only else min(row1_bot, y1 + pad_y_bot)
        if (cx1 - cx0) < 64 or (cy1 - cy0) < 64:
            return ref_path

        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            mtime_ns = ref_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        tag = "head" if head_only else ("portrait" if portrait_only else "front")
        out_p = cache_dir / f"{ref_path.stem}_{tag}_r2_{mtime_ns}.png"
        if not out_p.is_file():
            with Image.open(ref_path) as im:
                cropped = im.convert("RGB").crop((cx0, cy0, cx1, cy1))
                cropped.save(out_p, format="PNG")
        return out_p
    except Exception:
        return ref_path


_KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS = (
    "bra",
    "panties",
    "thong",
    "naked",
    "nude",
    "pajamas",
    "lingerie",
    "towel",
    "bathrobe",
    "swimsuit",
    "bikini",
    "bare skin",
    "bare shoulders",
    "exposed",
    "cleavage",
    "midriff",
    "topless",
    "undressed",
    "unclothed",
    "sheets pooled",
)

_KONTEXT_ORDINARY_WARDROBE_TOKENS = (
    "hoodie",
    "dress",
    "gown",
    "ballgown",
    "skirt",
    "shorts",
    "shirt",
    "blouse",
    "jacket",
    "coat",
    "trenchcoat",
    "trench coat",
    "sweater",
    "uniform",
    "bodysuit",
    "jumpsuit",
    "flightsuit",
    "spacesuit",
    "suit",
    "tuxedo",
    "jeans",
    "trousers",
    "pants",
    "tank top",
    "t-shirt",
    "apron",
    "overalls",
    "rags",
    "tunic",
    "pajamas",
    "armor",
    "robe",
    "kimono",
    "cloak",
    "cape",
    "vest",
)


def _has_wardrobe_token(text: str, token: str) -> bool:
    return bool(re.search(rf"\b{re.escape(token)}s?\b", text))


def _count_wardrobe_token(text: str, token: str) -> int:
    return len(re.findall(rf"\b{re.escape(token)}s?\b", text))


def _extract_character_prompt_clauses(
    pos_low: str,
    reference_labels: list[str] | tuple[str, ...],
) -> dict[int, str]:
    """Segment prompt text into spans attributed to each referenced character by name mention."""
    mentions: list[tuple[int, int]] = []
    for idx, raw_lbl in enumerate(reference_labels):
        lbl = str(raw_lbl or "").strip().lower()
        if not lbl:
            continue
        pats = [lbl]
        parts = [p for p in re.findall(r"[a-z0-9]+", lbl) if len(p) >= 3]
        for p in parts:
            if p not in pats and p not in {"the", "lady", "lord", "sir", "captain", "doctor", "detective", "officer", "agent"}:
                pats.append(p)
        for pat in pats:
            for m in re.finditer(rf"\b{re.escape(pat)}\b", pos_low):
                mentions.append((m.start(), idx))
    if not mentions:
        return {}
    mentions.sort(key=lambda item: item[0])
    # Deduplicate overlapping/adjacent mentions for the same character within 20 chars
    dedup: list[tuple[int, int]] = []
    for pos_i, cid in mentions:
        if dedup and dedup[-1][1] == cid and (pos_i - dedup[-1][0]) < 24:
            continue
        dedup.append((pos_i, cid))
    clauses: dict[int, list[str]] = {}
    for i, (start_pos, cid) in enumerate(dedup):
        end_pos = dedup[i + 1][0] if (i + 1) < len(dedup) else len(pos_low)
        clauses.setdefault(cid, []).append(pos_low[start_pos:end_pos])
    return {cid: " ".join(segs) for cid, segs in clauses.items()}


def prepare_kontext_reference_images(
    ref_paths: list[Path],
    cache_dir: Path,
    *,
    shot_scale: str = "",
    prompt: str = "",
    canonical_wardrobes: list[str] | tuple[str, ...] = (),
    reference_labels: list[str] | tuple[str, ...] = (),
) -> list[Path]:
    """
    Shared Kontext / Qwen-Image reference sheet preparation for both Draw Things and Tiiny:
    - Crops close-ups (`portrait_only=True`) and real wardrobe overrides (`head_only=True`),
      evaluating wardrobe swaps per reference character on multi-character scenes so only
      the character changing outfits is cropped to `head_only=True`.
    - Crops defective multi-view sheets (`>=2` rows or `>=4` figures, even at landscape aspect)
      and square grids down to a single clean Row-1 Front figure so Qwen never clones characters.
    - Preserves clean single-row landscape 3-view turnarounds (`1.45 <= w/h <= 2.35`, <=3 views)
      uncropped on wide/medium canonical-wardrobe shots so Qwen retains 3D side/back silhouettes.
    """
    if not ref_paths:
        return []
    from panelpress.qa_service import _count_studio_sheet_figures

    shot_low = str(shot_scale or "").strip().lower()
    pos_low = str(prompt or "").lower()
    per_ref_wardrobes = [str(w or "").lower() for w in (canonical_wardrobes or ())]
    canonical_blob = " ".join(w for w in per_ref_wardrobes if w).strip()
    is_closeup = any(k in shot_low for k in ("close", "head", "bust", "inset"))
    has_explicit_override = any(
        _has_wardrobe_token(pos_low, tok) for tok in _KONTEXT_EXPLICIT_ATTIRE_OVERRIDE_TOKENS
    )
    prompt_garment_counts = {
        tok: cnt
        for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS
        if (cnt := _count_wardrobe_token(pos_low, tok)) > 0
    }
    prompt_garments = list(prompt_garment_counts.keys())
    novel_garments = [
        tok for tok in prompt_garments if canonical_blob and not _has_wardrobe_token(canonical_blob, tok)
    ]
    global_wardrobe_swap = bool(novel_garments)

    canonical_wearers: dict[str, int] = {}
    if len(per_ref_wardrobes) == len(ref_paths):
        for tok in prompt_garments:
            canonical_wearers[tok] = sum(1 for w in per_ref_wardrobes if w and _has_wardrobe_token(w, tok))
    surplus_garments = [
        tok
        for tok, cnt in prompt_garment_counts.items()
        if cnt > canonical_wearers.get(tok, 0)
    ]
    char_clauses = (
        _extract_character_prompt_clauses(pos_low, reference_labels)
        if len(reference_labels) == len(ref_paths)
        else {}
    )

    prepared: list[Path] = []
    for idx, sr in enumerate(ref_paths):
        if has_explicit_override:
            ref_head_only = True
        elif len(ref_paths) == 1:
            ref_head_only = global_wardrobe_swap
        elif len(per_ref_wardrobes) == len(ref_paths) and per_ref_wardrobes[idx]:
            w_i = per_ref_wardrobes[idx]
            char_garments = [
                tok for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS if _has_wardrobe_token(w_i, tok)
            ]
            clause_i = char_clauses.get(idx, "")
            clause_garments = (
                [tok for tok in _KONTEXT_ORDINARY_WARDROBE_TOKENS if _has_wardrobe_token(clause_i, tok)]
                if clause_i
                else []
            )
            if clause_garments and any(tok not in char_garments for tok in clause_garments):
                # Prompt explicitly dresses this specific character in a non-canonical garment
                ref_head_only = True
            elif not surplus_garments:
                # Every garment mentioned in the prompt matches its canonical wearer count -> no swap!
                ref_head_only = False
            elif any(tok in char_garments for tok in surplus_garments):
                # This character is the canonical wearer of the duplicated garment (e.g. Tremaine's gown)
                ref_head_only = False
            elif not char_garments:
                ref_head_only = True
            elif not any(tok in prompt_garments for tok in char_garments):
                ref_head_only = True
            elif novel_garments and not all(tok in prompt_garments for tok in char_garments):
                ref_head_only = True
            else:
                ref_head_only = False
        else:
            ref_head_only = global_wardrobe_swap

        if is_closeup or ref_head_only:
            prepared.append(
                extract_single_subject_ref_for_kontext(
                    sr,
                    cache_dir,
                    portrait_only=is_closeup,
                    head_only=ref_head_only,
                )
            )
            continue

        should_crop = False
        preserve_landscape = False
        try:
            with Image.open(sr) as im:
                rgb = im.convert("RGB")
                rw, rh = rgb.size
                ratio = rw / float(max(1, rh))
                arr = np.asarray(rgb, dtype=np.float32)
            counts = _count_studio_sheet_figures(arr, studio_bg_cv_ok=True)
            if counts is not None and (counts[0] >= 2 or counts[1] >= 4):
                should_crop = True
            elif 1.45 <= ratio <= 2.35:
                preserve_landscape = True
            else:
                should_crop = True
        except Exception:
            should_crop = True

        if preserve_landscape and not should_crop:
            prepared.append(sr)
        else:
            prepared.append(
                extract_single_subject_ref_for_kontext(
                    sr,
                    cache_dir,
                    portrait_only=False,
                    head_only=False,
                )
            )
    return prepared


def generate_on_drawthings_grpc(
    *,
    prompt: str,
    negative_prompt: str = "",
    seed: int = 94104,
    width: int = 1024,
    height: int = 768,
    steps: int = 26,
    cfg_scale: float = 5.5,
    sampler: str | int | None = "DPM++ 2M AYS",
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
    override: dict[str, Any] | None = None,
    signpost_cb: Callable[[str, int, int], None] | None = None,
    preview_cb: Callable[[bytes], None] | None = None,
    cancel_event: threading.Event | None = None,
    host: str | None = "auto",
    host_id: str = "default",
    engine: EngineConfig | None = None,
    shared_secret: str | None = None,
    out_path: Path = Path("output/drawthings_render.png"),
    timeout: float = 1200.0,
    first_signpost_timeout: float | None = None,
    step_stall_timeout: float = 180.0,
) -> dict[str, Any]:
    """
    Execute text2img, img2img, or masked inpainting over Draw Things gRPC (`GenerateImage` stream),
    reassembling chunked tensor replies and writing the PNG to `out_path`.
    """
    norm_host_id = normalize_engine_key(engine if engine is not None else host_id)
    host_label = engine.name if engine else norm_host_id
    t0 = time.time()

    endpoint = discover_drawthings_grpc_endpoint(
        host or "auto",
        host_id=norm_host_id,
        engine=engine,
        shared_secret=shared_secret,
        timeout=2.0,
    )
    if endpoint.get("shared_secret_missing"):
        secret_var = engine.secret_env if engine and engine.secret_env else "secret"
        raise PermissionError(
            f"{host_label} gRPC server requires a Shared Secret (`{secret_var}`)."
        )

    inv = endpoint.get("inventory") or {}
    chosen_model = str(model or "").strip() or endpoint.get("model") or ""
    if not chosen_model:
        raise RuntimeError(f"No usable checkpoint reported by {host_label} gRPC Echo inventory.")

    is_img2img = init_image_path is not None and str(init_image_path).strip() != ""
    eff_strength = float(strength) if strength is not None else (0.45 if is_img2img else 1.0)

    chosen_spec = next(
        (
            m
            for m in (inv.get("models") or [])
            if isinstance(m, dict)
            and str(m.get("file") or "").strip().lower() == chosen_model.lower()
        ),
        None,
    ) or PACK_MODEL_SPECS["models"].get(chosen_model)
    from panelpress.model_registry import resolve_model_capability

    reg_spec = resolve_model_capability(chosen_model, adapter="draw_things_grpc")
    chosen_low = chosen_model.lower()
    chosen_ver = str((chosen_spec or {}).get("version") or (reg_spec.drawthings_version if reg_spec else "") or "").strip().lower()
    chosen_mod = str((chosen_spec or {}).get("modifier") or (reg_spec.drawthings_modifier if reg_spec else "") or "").strip().lower()
    is_kontext_ref = (
        chosen_mod in {"kontext", "kontext_kv"}
        or bool(reg_spec and reg_spec.supports_kontext)
        or any(
            tok in chosen_low
            for tok in (
                "qwen_image_2.1",
                "qwen-image-2.1",
                "flux_3_klein",
                "flux-3-klein",
                "flux_2_klein",
                "flux-2-klein",
                "flux_2_dev",
                "ideogram_4.6",
                "ideogram-4.6",
                "minimax_h3_image",
            )
        )
    )
    is_native_multi_ref = (
        bool(reg_spec and reg_spec.supports_multi_ref)
        or any(
            tok in chosen_low or tok in chosen_ver
            for tok in (
                "flux_3_klein",
                "flux3_",
                "flux_2_klein",
                "flux2_9b",
                "flux2_4b",
                "ideogram_4.6",
                "minimax_h3",
            )
        )
    )
    is_heavy_dit = is_kontext_ref or any(
        tok in chosen_low or tok in chosen_ver
        for tok in ("krea_2", "krea2", "ernie_image", "hidream", "ideogram_4", "flux_2")
    )
    eff_first_signpost_timeout = (
        (180.0 if is_heavy_dit else 95.0)
        if first_signpost_timeout is None
        else float(first_signpost_timeout)
    )
    is_illustrious_or_pony = (
        bool(reg_spec and reg_spec.prompt_syntax == "booru_tags")
        or any(
            tok in chosen_low
            for tok in ("illustrious", "hassaku", "pony", "noob", "wai", "nova")
        )
    )

    effective_controls: list[dict[str, Any]] = [
        dict(c) for c in (controls or []) if isinstance(c, dict)
    ]
    hints: list[tuple[str, list[tuple[bytes, float]]]] = []
    valid_ref_paths: list[Path] = [
        Path(r) for r in (reference_images or [])[:4] if r and Path(r).is_file()
    ]

    if valid_ref_paths:
        if is_kontext_ref:
            if len(valid_ref_paths) >= 2 and not is_native_multi_ref:
                comp_im = _build_kontext_composite_ref_image(valid_ref_paths)
                shuffle_tensors = [
                    (
                        encode_image_to_ccv_tensor(
                            comp_im, width=comp_im.width, height=comp_im.height
                        ),
                        1.0,
                    )
                ]
            else:
                shuffle_tensors = []
                ref_max_side = 320 if len(valid_ref_paths) >= 3 else 448
                for ref_p in valid_ref_paths:
                    ref_w, ref_h = _compute_kontext_ref_size(ref_p, max_side=ref_max_side)
                    shuffle_tensors.append(
                        (
                            encode_image_to_ccv_tensor(
                                ref_p, width=ref_w, height=ref_h
                            ),
                            1.0,
                        )
                    )
            if shuffle_tensors:
                hints.append(("shuffle", shuffle_tensors))
        else:
            installed_files = {str(f).strip() for f in (inv.get("files") or []) if f}
            has_explicit_ipa = any(
                "ip_adapter" in str(c.get("file") or "").lower()
                or "ipadapter" in str(c.get("file") or "").lower()
                for c in effective_controls
            )
            compat_ipa_file = None
            if not has_explicit_ipa and not is_illustrious_or_pony:
                for cn in inv.get("control_nets") or []:
                    if not isinstance(cn, dict):
                        continue
                    c_mod = str(cn.get("modifier") or "").strip().lower()
                    c_type = str(cn.get("type") or "").strip().lower()
                    c_ver = str(cn.get("version") or "").strip().lower()
                    c_enc = str(cn.get("image_encoder") or "").strip()
                    if (
                        (c_mod in ("shuffle", "ipadapter") or "ipadapter" in c_type)
                        and (not chosen_ver or not c_ver or c_ver == chosen_ver)
                        and (not c_enc or not installed_files or c_enc in installed_files)
                    ):
                        compat_ipa_file = str(cn.get("file") or "").strip()
                        if "face" not in compat_ipa_file.lower():
                            break
            if compat_ipa_file:
                effective_controls.append(
                    {
                        "file": compat_ipa_file,
                        "weight": 0.65,
                        "guidance_start": 0.0,
                        "guidance_end": 1.0,
                        "no_prompt": False,
                        "global_average_pooling": False,
                        "down_sampling_rate": 1.0,
                        "control_mode": "balanced",
                        "input_override": "shuffle",
                    }
                )
            if has_explicit_ipa or compat_ipa_file:
                shuffle_tensors = [
                    (encode_image_to_ccv_tensor(ref_p, width=width, height=height), 1.0)
                    for ref_p in valid_ref_paths
                ]
                if shuffle_tensors:
                    hints.append(("shuffle", shuffle_tensors))

    if pose_image_path is not None and str(pose_image_path).strip():
        pose_p = Path(pose_image_path)
        if pose_p.is_file():
            pose_cn = str(pose_controlnet_file or "").strip()
            if not pose_cn:
                for cn in inv.get("control_nets") or []:
                    if not isinstance(cn, dict):
                        continue
                    c_file = str(cn.get("file") or "").strip()
                    c_type = str(cn.get("type") or "").strip().lower()
                    c_ver = str(cn.get("version") or "").strip().lower()
                    blob = f"{c_file} {cn.get('name', '')} {c_type}".lower()
                    if chosen_ver and c_ver and c_ver != chosen_ver:
                        continue
                    if c_type in ("controlnetunion", "pose", "openpose") or any(
                        tok in blob for tok in ("openpose", "union_promax", "union-promax", "pose")
                    ):
                        pose_cn = c_file
                        if "openpose" in blob or c_type in ("pose", "openpose"):
                            break
            if pose_cn:
                has_pose_ctrl = any(
                    str(c.get("input_override") or "").strip().lower() == "pose"
                    or str(c.get("file") or "").strip().lower() == pose_cn.lower()
                    for c in effective_controls
                )
                if not has_pose_ctrl:
                    effective_controls.append(
                        {
                            "file": pose_cn,
                            "weight": 0.65,
                            "guidance_start": 0.0,
                            "guidance_end": 0.80,
                            "no_prompt": False,
                            "global_average_pooling": False,
                            "down_sampling_rate": 1.0,
                            "control_mode": "balanced",
                            "input_override": "pose",
                        }
                    )
                hints.append(
                    (
                        "pose",
                        [
                            (
                                encode_image_to_ccv_tensor(
                                    pose_p, width=width, height=height, zero_one=True
                                ),
                                1.0,
                            )
                        ],
                    )
                )

    is_ideogram46 = (
        "ideogram_4.6" in chosen_low
        or "ideogram-4.6" in chosen_low
        or chosen_ver == "ideogram_4.6"
    )
    is_krea2 = (
        "krea_2" in chosen_low
        or "krea-2" in chosen_low
        or "krea2" in chosen_low
        or chosen_ver == "krea_2"
    )
    is_anima = "anima" in chosen_low or chosen_ver == "cosmos2.5_2b"
    is_qwen21_non_turbo = (
        ("qwen_image_2.1" in chosen_low or "qwen-image-2.1" in chosen_low)
        and "turbo" not in chosen_low
        and "lightning" not in chosen_low
    )
    if resolution_dependent_shift is None:
        if is_ideogram46 or is_krea2 or is_anima:
            eff_res_dep_shift = False
        elif is_qwen21_non_turbo:
            eff_res_dep_shift = True
        elif is_kontext_ref:
            eff_res_dep_shift = False
        else:
            eff_res_dep_shift = True
    else:
        eff_res_dep_shift = bool(resolution_dependent_shift)
    if tiled_decoding is None:
        eff_tiled_decoding = False if (is_ideogram46 or is_krea2 or is_anima) else True
    else:
        eff_tiled_decoding = bool(tiled_decoding)
    eff_zero_neg = bool(
        is_ideogram46 or ((is_krea2 or is_anima) and float(cfg_scale) <= 1.0)
    )
    eff_speed_up_guidance = False if (is_ideogram46 or is_krea2 or is_anima) else True

    config_fbs = build_generation_configuration_fbs(
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
        strength=eff_strength,
        model=chosen_model,
        sampler=sampler,
        loras=loras,
        controls=effective_controls or None,
        clip_skip=clip_skip,
        shift=shift,
        hires_fix=hires_fix,
        upscaler=upscaler,
        face_restoration=face_restoration,
        zero_negative_prompt=eff_zero_neg,
        speed_up_with_guidance_embed=eff_speed_up_guidance,
        resolution_dependent_shift=eff_res_dep_shift,
        tiled_decoding=eff_tiled_decoding,
    )

    image_tensor = (
        encode_image_to_ccv_tensor(init_image_path, width=width, height=height)
        if is_img2img
        else None
    )
    mask_tensor = (
        encode_mask_to_ccv_tensor(mask_path, width=width, height=height)
        if mask_path is not None and str(mask_path).strip() != ""
        else None
    )

    override_proto = build_auto_metadata_override(
        model=chosen_model,
        loras=loras,
        controls=effective_controls or None,
        extra_override=override,
        inventory=inv,
    )

    secret = _resolve_secret(engine=engine, shared_secret=shared_secret)
    req_bytes = encode_image_generation_request(
        prompt=prompt,
        negative_prompt=negative_prompt,
        configuration_fbs=config_fbs,
        override_proto=override_proto,
        image_tensor=image_tensor,
        mask_tensor=mask_tensor,
        hints=hints or None,
        scale_factor=1,
        shared_secret=secret,
        chunked=True,
    )

    use_tls = endpoint.get("transport", "tls") == "tls"
    chan = _open_grpc_channel(endpoint["host"], int(endpoint["port"]), use_tls=use_tls)
    completed_tensors: list[bytes] = []
    partial_chunk = bytearray()
    last_signpost = ""
    last_activity = [time.monotonic()]
    saw_signpost = [False]
    stream_done = threading.Event()
    stall_error: list[str] = []

    stream = None
    try:
        call = chan.unary_stream(
            "/ImageGenerationService/GenerateImage",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        stream = call(req_bytes, timeout=timeout)
        with _ACTIVE_GRPC_STREAMS_LOCK:
            _ACTIVE_GRPC_STREAMS.add(stream)
            _ACTIVE_GRPC_STREAMS_BY_HOST.setdefault(norm_host_id, set()).add(stream)

        def _watchdog() -> None:
            while not stream_done.wait(0.1):
                if cancel_event is not None and cancel_event.is_set():
                    stall_error.append(f"{host_label} render cancelled.")
                    try:
                        if hasattr(stream, "cancel"):
                            stream.cancel()
                    except Exception:
                        pass
                    break
                idle = time.monotonic() - last_activity[0]
                if (
                    not saw_signpost[0]
                    and eff_first_signpost_timeout > 0
                    and idle >= eff_first_signpost_timeout
                ):
                    stall_error.append(
                        f"{host_label} stalled with no progress for {int(round(idle))}s "
                        "(check that Draw Things is active and Server Online is enabled)."
                    )
                    try:
                        if hasattr(stream, "cancel"):
                            stream.cancel()
                    except Exception:
                        pass
                    break
                if saw_signpost[0] and step_stall_timeout > 0 and idle >= step_stall_timeout:
                    stall_error.append(
                        f"{host_label} stalled mid-render after '{last_signpost or 'start'}' "
                        f"for {int(round(idle))}s."
                    )
                    try:
                        if hasattr(stream, "cancel"):
                            stream.cancel()
                    except Exception:
                        pass
                    break

        wd = threading.Thread(target=_watchdog, daemon=True)
        wd.start()

        try:
            for raw_resp in stream:
                last_activity[0] = time.monotonic()
                parsed = decode_image_generation_response(raw_resp)
                sp = str(parsed.get("signpost") or "").strip()
                if sp:
                    saw_signpost[0] = True
                if sp and sp != last_signpost:
                    last_signpost = sp
                    if signpost_cb is not None:
                        step_idx = -1
                        if sp.startswith("sampling_step_") or sp.startswith("second_pass_step_"):
                            try:
                                step_idx = int(sp.rsplit("_", 1)[-1])
                            except ValueError:
                                step_idx = -1
                        try:
                            signpost_cb(sp, step_idx, int(steps))
                        except Exception:
                            pass
                imgs = parsed.get("generated_images") or []
                raw_preview = parsed.get("preview_image")
                if raw_preview and preview_cb is not None:
                    saw_signpost[0] = True
                    jpeg_bytes = _encode_preview_jpeg(raw_preview)
                    if jpeg_bytes:
                        try:
                            preview_cb(jpeg_bytes)
                        except Exception:
                            pass
                chunk_state = int(parsed.get("chunk_state", 0))
                if imgs:
                    saw_signpost[0] = True
                    if len(imgs) > 1 and chunk_state == 0 and not partial_chunk:
                        completed_tensors.extend(imgs)
                    else:
                        for seg in imgs:
                            partial_chunk.extend(seg)
                        if chunk_state == 0:
                            completed_tensors.append(bytes(partial_chunk))
                            partial_chunk.clear()
        except Exception as exc:
            if stall_error:
                with _GRPC_CACHE_LOCK:
                    _GRPC_ENDPOINT_CACHE.pop(norm_host_id, None)
                raise RuntimeError(stall_error[0]) from exc
            if "cancelled" in str(exc).lower():
                raise RuntimeError(f"{host_label} render cancelled.") from exc
            if grpc is not None and isinstance(exc, grpc.RpcError):
                with _GRPC_CACHE_LOCK:
                    _GRPC_ENDPOINT_CACHE.pop(norm_host_id, None)
                code_obj = exc.code() if hasattr(exc, "code") and callable(exc.code) else None
                code = getattr(code_obj, "name", str(code_obj or "UNKNOWN"))
                details = exc.details() if hasattr(exc, "details") and callable(exc.details) else str(exc)
                raise RuntimeError(
                    f"{host_label} gRPC stream error ({code}): {details}"
                ) from exc
            raise
        if stall_error and not completed_tensors:
            with _GRPC_CACHE_LOCK:
                _GRPC_ENDPOINT_CACHE.pop(norm_host_id, None)
            raise RuntimeError(stall_error[0])
        if partial_chunk:
            completed_tensors.append(bytes(partial_chunk))
    finally:
        stream_done.set()
        if stream is not None:
            with _ACTIVE_GRPC_STREAMS_LOCK:
                _ACTIVE_GRPC_STREAMS.discard(stream)
                host_streams = _ACTIVE_GRPC_STREAMS_BY_HOST.get(norm_host_id)
                if host_streams is not None:
                    host_streams.discard(stream)
        try:
            chan.close()
        except Exception:
            pass

    if not completed_tensors:
        raise RuntimeError(
            f"Draw Things gRPC stream finished with 0 generated image tensors (last signpost: {last_signpost or 'none'})."
        )

    pil_im = decode_ccv_tensor_to_pil(completed_tensors[0])
    rgb_arr = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
    if rgb_arr.size > 0 and int(rgb_arr.min()) == 128 and int(rgb_arr.max()) == 128:
        raise RuntimeError(
            f"{host_label} returned a blank/zero-tensor image (128,128,128 flat grey)."
        )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pil_im.save(out_p, format="PNG")
    elapsed = round(time.time() - t0, 2)
    return {
        "ok": True,
        "host_id": norm_host_id,
        "protocol": "grpc",
        "transport": endpoint.get("transport", "tls"),
        "host": endpoint["host"],
        "port": int(endpoint["port"]),
        "url": endpoint["url"],
        "model": chosen_model,
        "sampler": sampler,
        "steps": int(steps),
        "cfg_scale": float(cfg_scale),
        "width": pil_im.width,
        "height": pil_im.height,
        "path": str(out_p),
        "elapsed_sec": elapsed,
        "inventory_models_count": len(inv.get("models") or []),
        "controls_used": [
            str(c.get("file") or "") for c in effective_controls if c.get("file")
        ],
        "reference_count": len(hints[0][1]) if hints else 0,
    }

"""Opaque-box E2E verification helpers (SSE, Pillow pixels, PDF geometry, Directive 5 masks)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image


@dataclass
class SSEEvent:
    id: int | None
    event: str
    data: dict[str, Any]
    raw_data: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_sse_events(
    base_url: str,
    slug: str,
    *,
    last_event_id: int | None = None,
    query_last_event_id: int | None = None,
    expected_count: int | None = None,
    stop_on_event: str | None = None,
    timeout: float = 5.0,
    trigger_fn: Any = None,
) -> list[SSEEvent]:
    """
    Open a real TCP SSE stream to /api/projects/{slug}/stream, optionally invoke
    `trigger_fn()` once connected/replayed, and collect events until `stop_on_event`
    is received and/or `expected_count` events are collected.
    """
    target_count = 1 if (expected_count is None and stop_on_event is None) else expected_count
    url = f"{base_url}/api/projects/{slug}/stream"
    if query_last_event_id is not None:
        url = f"{url}?last_event_id={int(query_last_event_id)}"
    headers: dict[str, str] = {}
    if last_event_id is not None:
        headers["Last-Event-ID"] = str(int(last_event_id))

    events: list[SSEEvent] = []
    cur_id: int | None = None
    cur_event: str = "message"
    cur_data_lines: list[str] = []

    triggered = False
    with httpx.Client(timeout=timeout, trust_env=False) as stream_client:
        with stream_client.stream("GET", url, headers=headers) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")
                raise AssertionError(f"SSE stream returned HTTP {resp.status_code}: {body}")

            if trigger_fn is not None and not triggered:
                triggered = True
                trigger_fn()

            for line in resp.iter_lines():
                if line == "":
                    if cur_data_lines:
                        raw_data = "\n".join(cur_data_lines)
                        try:
                            parsed = json.loads(raw_data)
                        except Exception:
                            parsed = {"raw": raw_data}
                        events.append(
                            SSEEvent(
                                id=cur_id,
                                event=cur_event,
                                data=parsed if isinstance(parsed, dict) else {"value": parsed},
                                raw_data=raw_data,
                            )
                        )
                    cur_id = None
                    cur_event = "message"
                    cur_data_lines = []
                    if stop_on_event is not None and events and events[-1].event == stop_on_event:
                        break
                    if target_count is not None and len(events) >= target_count:
                        break
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("id:"):
                    val = line[3:].strip()
                    cur_id = int(val) if val.isdigit() else None
                elif line.startswith("event:"):
                    cur_event = line[6:].strip()
                elif line.startswith("data:"):
                    cur_data_lines.append(line[5:].lstrip())
    return events


def verify_512_audit_crop(
    crop_bytes: bytes,
    full_bytes: bytes,
    crop_center: tuple[float, float] = (0.5, 0.35),
) -> Image.Image:
    """Verify crop PNG is 512x512 RGB and matches the native-resolution slice of full_bytes."""
    crop_im = Image.open(io.BytesIO(crop_bytes))
    assert crop_im.format == "PNG", f"Expected PNG crop, got {crop_im.format}"
    assert crop_im.size == (512, 512), f"Expected (512, 512) crop, got {crop_im.size}"
    assert crop_im.mode == "RGB", f"Expected RGB crop, got {crop_im.mode}"

    full_im = Image.open(io.BytesIO(full_bytes)).convert("RGB")
    w, h = full_im.size
    assert w >= 512 and h >= 512, f"Source image too small for native 512x512 crop: {w}x{h}"

    cx, cy = float(crop_center[0]), float(crop_center[1])
    x0 = max(0, min(w - 512, int(cx * w) - 256))
    y0 = max(0, min(h - 512, int(cy * h) - 256))
    expected_slice = full_im.crop((x0, y0, x0 + 512, y0 + 512))

    crop_arr = np.asarray(crop_im, dtype=np.uint8)
    exp_arr = np.asarray(expected_slice, dtype=np.uint8)
    assert np.array_equal(crop_arr, exp_arr), (
        f"512x512 audit crop pixels do not match native source slice at ({x0}, {y0})"
    )
    return crop_im


def verify_b5_composite(png_bytes: bytes) -> Image.Image:
    """Verify Koma-Wari B5 composite PNG is 1280x1816 RGB with #10131a trim frame & #f4f5f8 gutter."""
    im = Image.open(io.BytesIO(png_bytes))
    assert im.size == (1280, 1816), f"Expected B5 (1280, 1816), got {im.size}"
    assert im.mode == "RGB", f"Expected RGB composite, got {im.mode}"

    trim_px = im.getpixel((6, 6))
    assert trim_px == (16, 19, 26), f"Expected #10131a trim border at (6, 6), got {trim_px}"

    gutter_px = im.getpixel((16, 900))
    assert gutter_px == (244, 245, 248), f"Expected #f4f5f8 gutter at (16, 900), got {gutter_px}"
    return im


def verify_tankobon_pdf(pdf_bytes: bytes, expected_pages: int) -> None:
    """Verify PDF binary header, exact page count, and 300.0 DPI B5 MediaBox (~307.2 x 435.84 pt)."""
    assert pdf_bytes.startswith(b"%PDF-"), "PDF bytes missing %PDF- header"

    # Match `/Type /Page` excluding `/Type /Pages`
    page_matches = re.findall(rb"/Type\s*/Page(?!s)\b", pdf_bytes)
    assert len(page_matches) == expected_pages, (
        f"Expected {expected_pages} PDF pages, found {len(page_matches)}"
    )

    # Pillow 300 DPI: 1280 * 72 / 300 = 307.2 pt, 1816 * 72 / 300 = 435.84 pt
    mediaboxes = re.findall(
        rb"/MediaBox\s*\[\s*0(?:\.0+)?\s+0(?:\.0+)?\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*\]",
        pdf_bytes,
    )
    assert mediaboxes, "No /MediaBox entries found in PDF"
    for w_raw, h_raw in mediaboxes:
        w_pt = float(w_raw)
        h_pt = float(h_raw)
        assert abs(w_pt - 307.2) < 1.0, f"Expected 300 DPI width ~307.2pt, got {w_pt}"
        assert abs(h_pt - 435.84) < 1.0, f"Expected 300 DPI height ~435.84pt, got {h_pt}"


def verify_continuity_sheet(png_bytes: bytes, total_panels: int) -> Image.Image:
    """Verify 5-column Continuity Progression Sheet dimensions (1400 x (64 + ceil(N/5)*320))."""
    im = Image.open(io.BytesIO(png_bytes))
    expected_rows = max(1, math.ceil(total_panels / 5))
    expected_h = 64 + expected_rows * 320
    assert im.size == (1400, expected_h), (
        f"Expected continuity sheet (1400, {expected_h}) for {total_panels} panels, got {im.size}"
    )
    return im


def _encode_pil_to_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_rgba_alpha_mask_b64(width: int, height: int, active_pixels: int) -> str:
    """
    Create an RGBA PNG mask with transparent background (0,0,0,0) and exactly
    `active_pixels` black opaque pixels (0,0,0,255) to verify alpha precedence.
    """
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    count = 0
    for y in range(height):
        for x in range(width):
            if count >= active_pixels:
                break
            arr[y, x] = (0, 0, 0, 255)
            count += 1
        if count >= active_pixels:
            break
    return _encode_pil_to_b64(Image.fromarray(arr, mode="RGBA"))


def make_uniform_alpha_luminance_mask_b64(width: int, height: int, active_pixels: int) -> str:
    """
    Create an RGBA PNG mask with uniform opaque alpha=255 and black RGB (0,0,0,255),
    drawing exactly `active_pixels` white pixels (255,255,255,255) to test luminance fallback.
    """
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[:, :, 3] = 255
    count = 0
    for y in range(height):
        for x in range(width):
            if count >= active_pixels:
                break
            arr[y, x] = (255, 255, 255, 255)
            count += 1
        if count >= active_pixels:
            break
    return _encode_pil_to_b64(Image.fromarray(arr, mode="RGBA"))


def make_nonuniform_png_bytes(width: int, height: int, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, :] = color
    arr[: max(1, height // 3), : max(1, width // 3), 0] = 220
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()

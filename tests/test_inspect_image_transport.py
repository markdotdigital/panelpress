"""Transport-budgeted ``inspect_image`` formats + ``inspect_page_panels`` contact sheet."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageChops, ImageDraw

from panelpress.mcp_server import (
    DEFAULT_IMAGE_MAX_BYTES,
    IMAGE_MIN_EDGE,
    build_contact_sheet,
    encode_image_for_transport,
)
from test_mcp_server import _call_tool, _make_studio_client, _parse_text_json

PAGE_SIZE = (1280, 1816)


def _synthetic_page(size: tuple[int, int] = PAGE_SIZE) -> Image.Image:
    """Gradient + gaussian grain + panel borders: noisy like a real rendered page."""
    w, h = size
    grad = Image.linear_gradient("L").resize((w, h))
    grain = Image.effect_noise((w, h), 28)
    r = ImageChops.blend(grad, grain, 0.35)
    g = ImageChops.blend(grad.transpose(Image.Transpose.FLIP_TOP_BOTTOM), grain, 0.35)
    b = ImageChops.blend(grad.transpose(Image.Transpose.ROTATE_90).resize((w, h)), grain, 0.35)
    img = Image.merge("RGB", (r, g, b))
    draw = ImageDraw.Draw(img)
    for box in ((40, 40, 620, 800), (660, 40, 1240, 800), (40, 840, 1240, 1776)):
        draw.rectangle(box, outline=(0, 0, 0), width=6)
    return img


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _image_block(result: dict[str, Any]) -> dict[str, Any]:
    blocks = [c for c in result["content"] if c["type"] == "image"]
    assert len(blocks) == 1
    return blocks[0]


def _decode(block: dict[str, Any]) -> Image.Image:
    img = Image.open(io.BytesIO(base64.b64decode(block["data"])))
    img.load()
    return img


# ---------------------------------------------------------------------------
# Pure helper
# ---------------------------------------------------------------------------


def test_helper_auto_is_jpeg_and_within_default_budget() -> None:
    enc = encode_image_for_transport(_synthetic_page())
    assert enc["format"] == "jpeg"
    assert enc["mime_type"] == "image/jpeg"
    assert enc["data"][:2] == b"\xff\xd8"
    assert enc["quality"] == 85
    assert enc["bytes"] == len(enc["data"]) <= DEFAULT_IMAGE_MAX_BYTES
    assert enc["within_budget"] is True
    assert enc["downscaled_for_transport"] is False
    assert max(enc["size"]) == 1024


def test_helper_mime_types_for_each_format() -> None:
    img = _synthetic_page((300, 400))
    assert encode_image_for_transport(img, fmt="jpeg")["mime_type"] == "image/jpeg"
    assert encode_image_for_transport(img, fmt="jpg")["format"] == "jpeg"
    webp = encode_image_for_transport(img, fmt="webp")
    assert webp["mime_type"] == "image/webp" and webp["data"][8:12] == b"WEBP"
    png = encode_image_for_transport(img, fmt="png", max_bytes=3_000_000)
    assert png["mime_type"] == "image/png" and png["quality"] is None
    with pytest.raises(ValueError):
        encode_image_for_transport(img, fmt="gif")


def test_helper_png_is_lossless_roundtrip() -> None:
    src = Image.frombytes("RGB", (64, 48), os.urandom(64 * 48 * 3))
    enc = encode_image_for_transport(src, fmt="png", max_bytes=3_000_000)
    assert enc["size"] == (64, 48)
    out = Image.open(io.BytesIO(enc["data"]))
    assert ImageChops.difference(src, out.convert("RGB")).getbbox() is None


def test_helper_flattens_alpha_over_white() -> None:
    rgba = Image.new("RGBA", (64, 64), (255, 0, 0, 0))  # fully transparent red
    for fmt in ("png", "jpeg"):
        enc = encode_image_for_transport(rgba, fmt=fmt)
        out = Image.open(io.BytesIO(enc["data"])).convert("RGB")
        assert out.mode == "RGB"
        px = out.getpixel((10, 10))
        assert min(px) >= 250, (fmt, px)  # white, not black/red


def test_helper_budget_step_down_sets_flag_and_respects_max_bytes() -> None:
    noise = Image.frombytes("RGB", (1200, 900), os.urandom(1200 * 900 * 3))
    budget = 120_000
    unconstrained = encode_image_for_transport(noise, max_bytes=10_000_000)
    assert unconstrained["bytes"] > budget  # the budget really is binding
    assert unconstrained["downscaled_for_transport"] is False

    enc = encode_image_for_transport(noise, max_bytes=budget)
    assert enc["within_budget"] is True
    assert enc["downscaled_for_transport"] is True
    assert enc["bytes"] <= budget
    assert enc["size"][0] < 1024  # dimensions were reduced, not just quality
    assert enc["quality"] == 60

    # PNG can only shrink dimensions.
    png = encode_image_for_transport(noise, fmt="png", max_bytes=budget)
    assert png["downscaled_for_transport"] is True and png["within_budget"] is True
    assert png["bytes"] <= budget
    assert png["size"][0] < 1024


def test_helper_quality_stepdown_before_downscale() -> None:
    img = _synthetic_page((800, 800))
    q85 = encode_image_for_transport(img, max_bytes=10_000_000)["bytes"]
    # Budget a little under the q85 size: quality should drop but size must not.
    enc = encode_image_for_transport(img, max_bytes=int(q85 * 0.9))
    assert enc["downscaled_for_transport"] is True
    assert enc["quality"] < 85
    assert enc["size"] == (800, 800)
    assert enc["bytes"] <= int(q85 * 0.9)


def test_helper_respects_dimension_floor() -> None:
    noise = Image.frombytes("RGB", (2000, 1000), os.urandom(2000 * 1000 * 3))
    enc = encode_image_for_transport(noise, max_dim=2000, max_bytes=1)  # impossible budget
    assert enc["within_budget"] is False
    assert enc["downscaled_for_transport"] is True
    assert max(enc["size"]) == IMAGE_MIN_EDGE
    assert enc["bytes"] == len(enc["data"])

    # Images already below the floor are never upscaled.
    tiny = Image.frombytes("RGB", (100, 80), os.urandom(100 * 80 * 3))
    enc_tiny = encode_image_for_transport(tiny, max_bytes=1)
    assert enc_tiny["size"] == (100, 80)


def test_contact_sheet_layout_and_placeholder() -> None:
    red = Image.new("RGB", (300, 500), (200, 30, 30))
    tiles = [("s1", red), ("s2", None), ("s3", red), ("s4", red), ("s5", None)]
    sheet, cols, rows = build_contact_sheet(tiles, max_dim=900)
    assert (cols, rows) == (3, 2)  # ceil(sqrt(5)) columns
    assert max(sheet.size) <= 900
    pad = 6
    cell = (sheet.width - pad * (cols + 1)) // cols
    # s2 is tile index 1 (col 1,row 0): grey placeholder, centre pixel not the dark background.
    cx = pad + 1 * (cell + pad) + cell // 2
    cy = pad + cell - 8
    assert sheet.getpixel((cx, cy)) == (92, 96, 104)
    with pytest.raises(ValueError):
        build_contact_sheet([])


# ---------------------------------------------------------------------------
# MCP: inspect_image
# ---------------------------------------------------------------------------


def _write_project_image(tmp_path: Path, slug: str, rel: str, img: Image.Image) -> None:
    target = tmp_path / "projects" / slug / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target, format="PNG")


def test_mcp_inspect_image_defaults_to_budgeted_jpeg(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    assert _call_tool(client, "create_project", {"slug": "tx", "title": "TX"})["isError"] is False
    page = _synthetic_page()
    _write_project_image(tmp_path, "tx", "pages/noisy.png", page)
    old_png_b64_len = len(base64.b64encode(_png_bytes(page.resize((722, 1024), Image.Resampling.LANCZOS))))

    res = _call_tool(client, "inspect_image", {"slug": "tx", "rel_path": "pages/noisy.png"})
    assert res["isError"] is False
    meta = json.loads(res["content"][0]["text"])
    block = _image_block(res)
    assert block["mimeType"] == "image/jpeg"
    raw = base64.b64decode(block["data"])
    assert len(raw) <= DEFAULT_IMAGE_MAX_BYTES
    assert meta["format"] == "jpeg" and meta["mime_type"] == "image/jpeg"
    assert meta["bytes"] == len(raw)
    assert meta["quality"] == 85
    assert meta["downscaled_for_transport"] is False
    assert meta["original_size"] == list(PAGE_SIZE)
    assert meta["returned_size"] == [722, 1024]
    assert meta["slug"] == "tx" and meta["rel_path"] == "pages/noisy.png"
    assert len(block["data"]) < old_png_b64_len / 2  # old PNG path was far heavier
    assert _decode(block).size == (722, 1024)


def test_mcp_inspect_image_png_still_available_and_lossless(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _call_tool(client, "create_project", {"slug": "tx", "title": "TX"})
    src = Image.frombytes("RGB", (128, 96), os.urandom(128 * 96 * 3))
    _write_project_image(tmp_path, "tx", "pages/small.png", src)

    res = _call_tool(client, "inspect_image", {"slug": "tx", "rel_path": "pages/small.png", "format": "png"})
    assert res["isError"] is False
    block = _image_block(res)
    assert block["mimeType"] == "image/png"
    assert ImageChops.difference(src, _decode(block).convert("RGB")).getbbox() is None
    meta = json.loads(res["content"][0]["text"])
    assert meta["format"] == "png" and "quality" not in meta


def test_mcp_inspect_image_max_bytes_steps_down_and_is_clamped(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    _call_tool(client, "create_project", {"slug": "tx", "title": "TX"})
    noise = Image.frombytes("RGB", (1200, 900), os.urandom(1200 * 900 * 3))
    _write_project_image(tmp_path, "tx", "pages/noise.png", noise)

    # max_bytes below the minimum is clamped up to 50_000.
    res = _call_tool(
        client, "inspect_image", {"slug": "tx", "rel_path": "pages/noise.png", "max_bytes": 10}
    )
    meta = json.loads(res["content"][0]["text"])
    assert meta["downscaled_for_transport"] is True
    assert meta["bytes"] <= 50_000
    assert len(base64.b64decode(_image_block(res)["data"])) == meta["bytes"]

    bad = _call_tool(client, "inspect_image", {"slug": "tx", "rel_path": "pages/noise.png", "format": "gif"})
    assert bad["isError"] is True


# ---------------------------------------------------------------------------
# MCP: inspect_page_panels
# ---------------------------------------------------------------------------


def _setup_page_project(client: Any) -> tuple[int, str, list[str]]:
    """Create a project and return (page_number, template_id, ordered slot ids) of page 1."""
    created = _call_tool(
        client, "create_project", {"slug": "cs", "title": "CS", "include_covers": False}
    )
    assert created["isError"] is False
    summary = _parse_text_json(_call_tool(client, "get_project", {"slug": "cs"}))["project"]
    page = summary["pages"][0]
    return page["page_number"], page["template_id"], list(page["slots"].keys())


def test_mcp_inspect_page_panels_contact_sheet(tmp_path: Path) -> None:
    from panelpress.templates_meta import KOMA_TEMPLATES

    client = _make_studio_client(tmp_path)
    page_no, template_id, _ = _setup_page_project(client)
    expected_order = list(KOMA_TEMPLATES[template_id]["slot_ids"])
    assert len(expected_order) >= 3

    # Render the 3rd slot FIRST, then the 1st (twice): slot order must still follow the template,
    # and the CURRENT take of s1 must be the one switched back to, not the newest.
    def render(slot: str, seed: int) -> dict[str, Any]:
        out = _call_tool(
            client,
            "render_slot",
            {"slug": "cs", "slot_id": slot, "page_number": page_no, "seed": seed},
        )
        assert out["isError"] is False, out
        return _parse_text_json(out)["render"]

    r3 = render(expected_order[2], 3)
    first_take = render(expected_order[0], 11)
    second_take = render(expected_order[0], 22)
    sw = _call_tool(
        client,
        "switch_take",
        {
            "slug": "cs",
            "slot_id": expected_order[0],
            "page_number": page_no,
            "render_id": first_take["render_id"],
        },
    )
    assert sw["isError"] is False

    res = _call_tool(client, "inspect_page_panels", {"slug": "cs", "page_number": page_no})
    assert res["isError"] is False, res
    assert [c["type"] for c in res["content"]].count("image") == 1
    assert len(res["content"]) == 2
    meta = json.loads(res["content"][0]["text"])
    block = _image_block(res)
    assert block["mimeType"] == "image/jpeg"
    assert len(base64.b64decode(block["data"])) <= DEFAULT_IMAGE_MAX_BYTES
    assert max(_decode(block).size) <= 1024

    tiles = meta["tiles"]
    assert [t["slot_id"] for t in tiles] == expected_order
    assert [t["tile_index"] for t in tiles] == list(range(len(expected_order)))
    by_slot = {t["slot_id"]: t for t in tiles}
    s1, s3 = by_slot[expected_order[0]], by_slot[expected_order[2]]
    assert s1["take_id"] == first_take["render_id"] != second_take["render_id"]
    assert s1["rel_path"] == first_take["image_path"]
    assert s3["take_id"] == r3["render_id"] and s3["rel_path"] == r3["image_path"]
    assert "placeholder" not in s1 and "placeholder" not in s3
    assert meta["grid"]["columns"] * meta["grid"]["rows"] >= len(tiles)

    # Unrendered slot: placeholder tile, null rel_path/take_id.
    unrendered = by_slot[expected_order[1]]
    assert unrendered["rel_path"] is None and unrendered["take_id"] is None
    assert unrendered["placeholder"] == "no take"

    # The rel_path handed back is directly usable with inspect_image.
    detail = _call_tool(client, "inspect_image", {"slug": "cs", "rel_path": s1["rel_path"]})
    assert detail["isError"] is False


def test_mcp_inspect_page_panels_include_composite_and_png(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    page_no, _, slot_ids = _setup_page_project(client)

    # No composite yet: include_composite is a no-op.
    before = _call_tool(
        client, "inspect_page_panels", {"slug": "cs", "page_number": page_no, "include_composite": True}
    )
    assert before["isError"] is False
    assert all(t["kind"] == "slot" for t in json.loads(before["content"][0]["text"])["tiles"])
    assert all("placeholder" in t for t in json.loads(before["content"][0]["text"])["tiles"])

    out = _call_tool(
        client, "render_slot", {"slug": "cs", "slot_id": slot_ids[0], "page_number": page_no, "seed": 5}
    )
    assert out["isError"] is False
    comp = _call_tool(client, "composite_page", {"slug": "cs", "page_number": page_no})
    assert comp["isError"] is False
    comp_path = _parse_text_json(comp)["composite_path"]

    res = _call_tool(
        client,
        "inspect_page_panels",
        {
            "slug": "cs",
            "page_number": page_no,
            "include_composite": True,
            "format": "png",
            "max_bytes": 3_000_000,
            "max_dim": 512,
        },
    )
    assert res["isError"] is False
    meta = json.loads(res["content"][0]["text"])
    assert meta["tiles"][-1]["kind"] == "composite"
    assert meta["tiles"][-1]["rel_path"] == comp_path
    assert meta["tiles"][-1]["slot_id"] is None
    assert len(meta["tiles"]) == len(slot_ids) + 1
    assert meta["format"] == "png" and meta["mime_type"] == "image/png"
    block = _image_block(res)
    assert block["mimeType"] == "image/png"
    assert max(_decode(block).size) <= 512


def test_mcp_inspect_page_panels_invalid_page_errors_cleanly(tmp_path: Path) -> None:
    client = _make_studio_client(tmp_path)
    page_no, _, _ = _setup_page_project(client)

    for bad in (0, -1, 999, "two", None, True):
        res = _call_tool(client, "inspect_page_panels", {"slug": "cs", "page_number": bad})
        assert res["isError"] is True, bad
        payload = _parse_text_json(res)
        assert payload["ok"] is False and "page" in payload["error"].lower()
        assert all(c["type"] == "text" for c in res["content"])

    missing = _call_tool(client, "inspect_page_panels", {"slug": "nope-nope", "page_number": page_no})
    assert missing["isError"] is True

    bad_fmt = _call_tool(
        client, "inspect_page_panels", {"slug": "cs", "page_number": page_no, "format": "bmp"}
    )
    assert bad_fmt["isError"] is True

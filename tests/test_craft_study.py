"""Unit tests for the clean-room comic craft study analyzer using synthetic PIL pages."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from panelpress.craft_study import (
    analyze_page_cv,
    compute_volume_rhythm,
    distill_study_results,
    select_stratified_sample_indices,
    study_local_volume,
)


def _draw_textured_panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], base: tuple[int, int, int], accent: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=base, outline=(20, 20, 20), width=4)
    mx = (x0 + x1) // 2
    my = (y0 + y1) // 2
    draw.ellipse((mx - 40, my - 30, mx + 40, my + 30), fill=accent)
    draw.line((x0 + 10, y1 - 15, x1 - 10, y0 + 25), fill=(30, 30, 30), width=3)


def _make_widescreen_3tier_page() -> Image.Image:
    im = Image.new("RGB", (800, 1200), (255, 255, 255))
    d = ImageDraw.Draw(im)
    _draw_textured_panel(d, (28, 30, 772, 380), (45, 75, 130), (245, 175, 70))
    _draw_textured_panel(d, (28, 415, 772, 775), (70, 55, 110), (230, 90, 120))
    _draw_textured_panel(d, (28, 810, 772, 1170), (35, 95, 105), (250, 210, 110))
    return im


def _make_splash_page() -> Image.Image:
    im = Image.new("RGB", (800, 1200), (20, 25, 40))
    d = ImageDraw.Draw(im)
    for y in range(0, 1200, 40):
        d.rectangle((0, y, 800, y + 20), fill=(35 + (y % 90), 60, 120))
    d.ellipse((150, 250, 650, 850), fill=(230, 110, 60))
    return im


def _make_6panel_bw_grid() -> Image.Image:
    im = Image.new("RGB", (800, 1200), (252, 252, 252))
    d = ImageDraw.Draw(im)
    for r in range(3):
        for c in range(2):
            x0 = 30 + c * 380
            y0 = 30 + r * 385
            _draw_textured_panel(d, (x0, y0, x0 + 350, y0 + 355), (22, 22, 22), (210, 210, 210))
    return im


def test_analyze_page_cv_distinguishes_widescreen_splash_and_bw_grid() -> None:
    ws = analyze_page_cv(_make_widescreen_3tier_page())
    assert ws["panel_count"] == 3
    assert ws["has_widescreen_panel"] is True
    assert ws["is_splash"] is False
    assert ws["is_monochrome"] is False

    sp = analyze_page_cv(_make_splash_page())
    assert sp["is_splash"] is True
    assert sp["is_full_bleed"] is True

    bw = analyze_page_cv(_make_6panel_bw_grid())
    assert bw["panel_count"] == 6
    assert bw["is_monochrome"] is True
    assert bw["black_ink_ratio"] > 0.30


def test_rhythm_and_stratified_sampling() -> None:
    metrics = [
        analyze_page_cv(_make_widescreen_3tier_page()),
        analyze_page_cv(_make_splash_page()),
        analyze_page_cv(_make_6panel_bw_grid()),
        analyze_page_cv(_make_widescreen_3tier_page()),
        analyze_page_cv(_make_6panel_bw_grid()),
    ]
    rhythm = compute_volume_rhythm(metrics)
    assert rhythm["pages"] == 5
    assert rhythm["density_shift_ge2_pct"] > 50.0
    assert rhythm["splash_pct"] == 20.0

    picks = select_stratified_sample_indices(metrics, max_samples=3)
    assert len(picks) == 3
    assert 1 in picks  # splash page selected


def test_study_local_cbz_and_distill_with_mock_vlm(tmp_path: Path, monkeypatch: Any) -> None:
    cbz = tmp_path / "synthetic_study.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        for i, im in enumerate(
            [
                _make_splash_page(),
                _make_widescreen_3tier_page(),
                _make_6panel_bw_grid(),
            ]
        ):
            import io

            buf = io.BytesIO()
            im.save(buf, format="PNG")
            zf.writestr(f"page_{i:03d}.png", buf.getvalue())

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_vlm_reply = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "page_archetype": "widescreen_tiers",
                            "panel_count_visual": 3,
                            "camera_techniques": ["foreground silhouette framing", "low-angle establishing"],
                            "depth_layering": "dark foreground edge framing bright midground subject",
                            "lighting_and_color_script": "warm interior glow against cool night slate",
                            "negative_space_lettering": "quiet sky strip above horizon holds captions",
                            "dialogue_craft": "minimal_subtext",
                            "avg_words_per_balloon_est": 9,
                            "transition_type": "aspect_to_aspect",
                            "transferable_principles": ["Drop panel count on emotional turns."],
                        }
                    )
                }
            }
        ]
    }
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=0.0, context=None: _FakeResp(json.dumps(fake_vlm_reply).encode("utf-8")),
    )

    out_dir = tmp_path / "out"
    res = study_local_volume(
        cbz,
        volume_id="synth-01",
        tradition="widescreen_scifi",
        cv_jsonl=out_dir / "cv.jsonl",
        vlm_jsonl=out_dir / "vlm.jsonl",
        endpoint="http://127.0.0.1:9999/v1",
        model="mock-vlm",
        max_vlm_samples=2,
        skip_front=0,
        skip_back=0,
    )
    assert res["cv_pages"] == 3
    assert res["vlm_pages_new"] == 2
    assert res["vlm_errors"] == 0

    summary = distill_study_results(
        out_dir / "cv.jsonl",
        out_dir / "vlm.jsonl",
        out_summary_json=out_dir / "summary.json",
        out_yaml=out_dir / "craft_recipes.local.yaml",
    )
    assert summary["total_pages_cv"] == 3
    assert summary["total_pages_vlm"] == 2
    assert summary["vlm_summary"]["avg_words_per_balloon_est"] == 9.0
    loaded_yaml = yaml.safe_load((out_dir / "craft_recipes.local.yaml").read_text(encoding="utf-8"))
    assert loaded_yaml["source"] == "local_library_study"

"""Scene tone matching: pure grader, shared critic predicate, REST endpoint, MCP pass-through."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.app import create_app
from panelpress.compositor.koma import render_koma_page
from panelpress.mcp_server import MCP_TOOLS
from panelpress.models import PanelRender
from panelpress.page_critic import (
    audit_composited_page,
    patch_stats_from_rgb,
    scene_drift_metrics,
    scene_drift_tripped,
)
from panelpress.tone_match import (
    compute_tone_stats,
    median_tone_stats,
    tone_match_image,
)

SLUG = "tone-match"
W, H = 896, 832

# (background, face) base colours. A and B agree; C is the "rendered brighter" outlier
# (~+100 mean luma on the critic's face/torso patch, over the critic's 90 threshold).
DARK_A = ((40, 48, 78), (150, 118, 100))
DARK_B = ((46, 54, 84), (158, 124, 104))
BRIGHT_C = ((150, 165, 195), (250, 228, 205))


def _make_panel(path: Path, bg: tuple[int, int, int], face: tuple[int, int, int], seed: int) -> Path:
    """Textured portrait-ish panel (noise keeps per-channel std well above zero)."""
    rng = np.random.default_rng(seed)
    arr = np.empty((H, W, 3), dtype=np.float32)
    arr[:] = np.array(bg, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    inside = ((xx - 448) / 168.0) ** 2 + ((yy - 330) / 190.0) ** 2 <= 1.0
    arr[inside] = np.array(face, dtype=np.float32)
    arr += rng.normal(0.0, 9.0, size=arr.shape).astype(np.float32)
    arr += (yy[..., None] / H) * 10.0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path, "PNG")
    return path


def _patch_stats(img: Image.Image) -> dict[str, Any]:
    stats = patch_stats_from_rgb(img.convert("RGB"), (0.22, 0.12, 0.78, 0.72))
    assert stats is not None
    return stats


# ---------------------------------------------------------------------------
# Pure grader
# ---------------------------------------------------------------------------


def test_tone_match_pulls_bright_patch_toward_target_and_keeps_size_mode(tmp_path: Path) -> None:
    norm = (0.22, 0.12, 0.78, 0.72)
    dark = Image.open(_make_panel(tmp_path / "a.png", *DARK_A, seed=1))
    bright = Image.open(_make_panel(tmp_path / "c.png", *BRIGHT_C, seed=3))
    tgt = compute_tone_stats(dark, norm)
    src = compute_tone_stats(bright, norm)

    out = tone_match_image(bright, src, tgt, strength=1.0)
    assert out.size == bright.size
    assert out.mode == bright.mode == "RGB"

    before = abs(_patch_stats(bright)["mean_luma"] - _patch_stats(dark)["mean_luma"])
    after = abs(_patch_stats(out)["mean_luma"] - _patch_stats(dark)["mean_luma"])
    assert before > 90.0
    assert after < before * 0.2


def test_tone_match_strength_zero_is_identity_and_strength_blends(tmp_path: Path) -> None:
    norm = (0.22, 0.12, 0.78, 0.72)
    dark = Image.open(_make_panel(tmp_path / "a.png", *DARK_A, seed=1))
    bright = Image.open(_make_panel(tmp_path / "c.png", *BRIGHT_C, seed=3))
    tgt = compute_tone_stats(dark, norm)
    src = compute_tone_stats(bright, norm)

    same = tone_match_image(bright, src, tgt, strength=0.0)
    assert np.array_equal(np.asarray(same), np.asarray(bright))

    half = _patch_stats(tone_match_image(bright, src, tgt, strength=0.5))["mean_luma"]
    full = _patch_stats(tone_match_image(bright, src, tgt, strength=1.0))["mean_luma"]
    orig = _patch_stats(bright)["mean_luma"]
    assert full < half < orig


def test_tone_match_bw_stays_grayscale_and_handles_l_mode(tmp_path: Path) -> None:
    norm = (0.22, 0.12, 0.78, 0.72)
    dark = Image.open(_make_panel(tmp_path / "a.png", *DARK_A, seed=1)).convert("L")
    bright = Image.open(_make_panel(tmp_path / "c.png", *BRIGHT_C, seed=3)).convert("L")
    tgt = compute_tone_stats(dark, norm)
    src = compute_tone_stats(bright, norm)

    gray_rgb = bright.convert("RGB")
    out_rgb = tone_match_image(gray_rgb, src, tgt, strength=1.0, bw_manga=True)
    arr = np.asarray(out_rgb)
    assert out_rgb.size == gray_rgb.size and out_rgb.mode == "RGB"
    assert np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])
    assert float(arr.mean()) < float(np.asarray(gray_rgb).mean()) - 40.0

    out_l = tone_match_image(bright, src, tgt, strength=1.0, bw_manga=True)
    assert out_l.mode == "L" and out_l.size == bright.size


def test_tone_match_clamped_scale_never_blows_up_on_flat_source() -> None:
    norm = (0.22, 0.12, 0.78, 0.72)
    flat = Image.new("RGB", (64, 64), (120, 120, 120))
    busy_arr = np.random.default_rng(0).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    busy = Image.fromarray(busy_arr)
    out = tone_match_image(
        flat, compute_tone_stats(flat, norm), compute_tone_stats(busy, norm), strength=1.0
    )
    arr = np.asarray(out, dtype=np.float32)
    assert out.size == flat.size
    assert np.isfinite(arr).all()
    # a flat image stays flat per channel: no manufactured contrast
    assert float(arr.std(axis=(0, 1)).max()) < 1.0


def test_median_tone_stats_is_robust_to_one_outlier(tmp_path: Path) -> None:
    norm = (0.22, 0.12, 0.78, 0.72)
    stats = [
        compute_tone_stats(Image.open(_make_panel(tmp_path / f"{i}.png", *spec, seed=i)), norm)
        for i, spec in enumerate([DARK_A, DARK_B, BRIGHT_C])
    ]
    med = median_tone_stats(stats)
    assert abs(med.luma_mean - stats[0].luma_mean) < abs(med.luma_mean - stats[2].luma_mean)


# ---------------------------------------------------------------------------
# Shared critic predicate
# ---------------------------------------------------------------------------


def _stat(luma: float, rgb: tuple[float, float, float] | None = None, sat: float = 0.5, hue: float = 0.0) -> dict[str, Any]:
    return {
        "mean_luma": luma,
        "mean_rgb": rgb or (100.0, 100.0, 100.0),  # constant: isolates the luma rule by default
        "mean_sat": sat,
        "hue_angle": hue,
    }


def test_scene_drift_metrics_matches_legacy_thresholds() -> None:
    assert scene_drift_metrics([], False)["diverged"] is False
    assert scene_drift_metrics([_stat(10.0)], False) == {
        "luma_spread": 0.0,
        "rgb_spread": 0.0,
        "max_hue_diff": 0.0,
        "diverged": False,
    }
    # luma > 90 (color) / > 95 (bw)
    assert scene_drift_metrics([_stat(50.0), _stat(141.0)], False)["diverged"] is True
    assert scene_drift_metrics([_stat(50.0), _stat(139.0)], False)["diverged"] is False
    assert scene_drift_metrics([_stat(50.0), _stat(141.0)], True)["diverged"] is False
    assert scene_drift_metrics([_stat(50.0), _stat(146.0)], True)["diverged"] is True
    # rgb_spread > 85 even when luma is close
    rgb_hit = scene_drift_metrics([_stat(100.0, (100, 100, 100)), _stat(100.0, (100, 186, 100))], False)
    assert rgb_hit["rgb_spread"] == pytest.approx(86.0)
    assert rgb_hit["diverged"] is True
    # hue rule: saturated, > 95 deg apart, rgb spread > 55
    hue_hit = scene_drift_metrics(
        [_stat(100.0, (100, 100, 100), sat=0.4, hue=0.0), _stat(100.0, (100, 160, 100), sat=0.4, hue=2.0)],
        False,
    )
    assert hue_hit["max_hue_diff"] == pytest.approx(114.59, abs=0.1)
    assert hue_hit["diverged"] is True
    # same hue gap but low saturation: not flagged
    low_sat = scene_drift_metrics(
        [_stat(100.0, (100, 100, 100), sat=0.1, hue=0.0), _stat(100.0, (100, 160, 100), sat=0.1, hue=2.0)],
        False,
    )
    assert low_sat["diverged"] is False


def test_scene_drift_tripped_names_the_rules_and_matches_diverged() -> None:
    assert scene_drift_tripped([_stat(50.0)], False) == []
    assert scene_drift_tripped([_stat(50.0), _stat(141.0)], False) == ["luma"]
    assert scene_drift_tripped([_stat(50.0), _stat(141.0)], True) == []
    hue_pair = [_stat(100.0, (100, 100, 100), sat=0.4, hue=0.0), _stat(100.0, (100, 160, 100), sat=0.4, hue=2.0)]
    assert scene_drift_tripped(hue_pair, False) == ["hue"]
    rgb_pair = [_stat(100.0, (100, 100, 100)), _stat(100.0, (100, 186, 100))]
    assert scene_drift_tripped(rgb_pair, False) == ["rgb"]
    for pair in (hue_pair, rgb_pair, [_stat(50.0), _stat(139.0)]):
        assert bool(scene_drift_tripped(pair, False)) is scene_drift_metrics(pair, False)["diverged"]


# ---------------------------------------------------------------------------
# REST + critic round-trip
# ---------------------------------------------------------------------------


def _make_client(tmp_path: Path) -> TestClient:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        "server:\n"
        "  host: 127.0.0.1\n"
        "  port: 8090\n"
        f"  projects_dir: {tmp_path / 'projects'}\n"
        "engines:\n"
        "  - id: blueprint-local\n"
        "    name: Blueprint Local\n"
        "    role: image\n"
        "    adapter: blueprint\n"
        "    enabled: true\n",
        encoding="utf-8",
    )
    app = create_app(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    return TestClient(app)


def _seed_project(
    client: TestClient,
    *,
    specs: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
    model: str = "flux-test",
    crop: bool = False,
) -> dict[str, str]:
    """Create a project whose p1 slots hold one 'hero' render each. Returns slot_id -> render_id."""
    specs = specs or {"s1": DARK_A, "s2": DARK_B, "s3": BRIGHT_C}
    assert client.post("/api/projects", json={"slug": SLUG, "title": "Tone"}).status_code == 201
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    proj = store.get_project(SLUG)
    ids: dict[str, str] = {}
    for i, (sid, (bg, face)) in enumerate(specs.items()):
        rid = f"r_{sid}"
        rel = f"panels/p1_{sid}_{rid}.png"
        _make_panel(pdir / rel, bg, face, seed=i + 1)
        rel_crop: str | None = None
        if crop:
            rel_crop = f"crops/p1_{sid}_crop_{rid}.png"
            (pdir / "crops").mkdir(exist_ok=True)
            Image.new("RGB", (512, 512), (9, 9, 9)).save(pdir / rel_crop)
        slot = proj.pages[0].slots[sid]
        slot.character_profile_ids = ["hero"]
        slot.renders = [
            PanelRender(
                render_id=rid,
                image_path=rel,
                crop_512_path=rel_crop,
                width=W,
                height=H,
                seed=100 + i,
                engine_id="blueprint-local",
                model=model,
                compiled_prompt=f"prompt {sid}",
                resolved_cast_ids=["hero"],
                reference_images_used=["cast/hero_sheet.png"],
            )
        ]
        slot.active_render_id = rid
        ids[sid] = rid
    store.save_project(proj)
    return ids


def _critic_flagged(client: TestClient) -> bool:
    store = client.app.state.project_store
    proj = store.get_project(SLUG)
    pdir = store.project_dir(SLUG)
    page = proj.pages[0]
    out = pdir / "pages" / "scratch_critic.png"
    out.parent.mkdir(exist_ok=True)
    meta: dict[str, Any] = {}
    render_koma_page(page, out, metadata_out=meta, project_root=pdir, render_mode=proj.render_mode)
    rep = audit_composited_page(page, out, meta, project=proj, project_dir=pdir, use_vlm=False)
    return any(iss.code == "cross_panel_consistency_drift" for iss in rep.issues)


def _tree(root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}


def test_match_scene_tones_clears_critic_drift_and_is_revertible(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client, crop=True)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)

    assert _critic_flagged(client) is True

    resp = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["dry_run"] is False
    assert data["color_space"] == "cielab_d65"
    assert len(data["groups"]) == 1
    grp = data["groups"][0]
    assert grp["character_id"] == "hero" and grp["target"] == "median"
    assert grp["before"]["diverged"] is True and grp["after"]["diverged"] is False
    assert grp["after"]["luma_spread"] < grp["before"]["luma_spread"] * 0.5
    assert "switch_take" in data["reminder"]

    by_panel = {s["panel"]: s for s in data["slots"]}
    assert by_panel["p1_s3"]["status"] == "created"
    assert by_panel["p1_s3"]["old_render_id"] == ids["s3"]
    new_id = by_panel["p1_s3"]["new_render_id"]
    assert new_id and new_id != ids["s3"]

    proj = store.get_project(SLUG)
    slot = proj.pages[0].slots["s3"]
    assert slot.active_render_id == new_id
    assert [r.render_id for r in slot.renders][0] == ids["s3"]  # old take preserved
    old = next(r for r in slot.renders if r.render_id == ids["s3"])
    new = next(r for r in slot.renders if r.render_id == new_id)
    assert new.derived_from == ids["s3"] and new.postprocess == "tone_match"
    assert old.derived_from is None and old.postprocess is None
    # metadata copied; filename convention '<panel_id>_<render_id>.png' under panels/
    assert new.image_path == f"panels/p1_s3_{new_id}.png"
    assert (new.width, new.height, new.seed, new.engine_id, new.model) == (
        old.width, old.height, old.seed, old.engine_id, old.model,
    )
    assert new.compiled_prompt == old.compiled_prompt
    assert new.resolved_cast_ids == old.resolved_cast_ids
    assert new.reference_images_used == old.reference_images_used
    assert new.crop_512_path == f"crops/p1_s3_crop_{new_id}.png"
    assert (pdir / new.crop_512_path).is_file()
    with Image.open(pdir / new.image_path) as g, Image.open(pdir / old.image_path) as o:
        assert g.size == o.size and g.mode == o.mode
    # old file untouched
    assert (pdir / old.image_path).is_file()

    # the reference-ish panels were close to the median pull-point; unmoved ones may be skipped
    assert _critic_flagged(client) is False

    # switch back to the old take via the existing endpoint
    sw = client.post(f"/api/projects/{SLUG}/slots/s3/active-render", json={"render_id": ids["s3"], "page_number": 1})
    assert sw.status_code == 200, sw.text
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]
    assert _critic_flagged(client) is True


def test_match_scene_tones_reference_panel_is_untouched_and_target(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    resp = client.post(
        f"/api/projects/{SLUG}/tone-match",
        json={"panels": ["p1_s1", "p1_s2", "p1_s3"], "reference_panel": "p1_s1", "strength": 1.0},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["groups"][0]["target"] == "reference"
    assert data["groups"][0]["reference_panel"] == "p1_s1"
    by_panel = {s["panel"]: s for s in data["slots"]}
    assert by_panel["p1_s1"]["skipped_reason"] == "reference_panel"
    assert by_panel["p1_s1"]["new_render_id"] is None
    assert by_panel["p1_s3"]["status"] == "created"
    proj = client.app.state.project_store.get_project(SLUG)
    assert proj.pages[0].slots["s1"].active_render_id == ids["s1"]
    assert data["groups"][0]["after"]["diverged"] is False


def test_match_scene_tones_dry_run_writes_nothing(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _seed_project(client)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    before_tree = _tree(pdir)
    before_json = store.get_project(SLUG).model_dump_json()

    resp = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1, "dry_run": True})
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["dry_run"] is True
    assert data["created_count"] == 0 and data["would_create_count"] >= 1
    assert data["groups"][0]["before"]["diverged"] is True
    assert data["groups"][0]["after"]["diverged"] is False
    assert any(s["status"] == "would_create" and s["new_render_id"] is None for s in data["slots"])
    assert _tree(pdir) == before_tree
    assert store.get_project(SLUG).model_dump_json() == before_json


def test_match_scene_tones_skips_locked_and_includes_when_asked(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    proj = store.get_project(SLUG)
    proj.pages[0].slots["s3"].locked = True
    store.save_project(proj)

    resp = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1})
    assert resp.status_code == 200, resp.text
    s3 = next(s for s in resp.json()["slots"] if s["panel"] == "p1_s3")
    assert s3["status"] == "skipped" and s3["skipped_reason"] == "locked"
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]

    resp2 = client.post(
        f"/api/projects/{SLUG}/tone-match", json={"page_number": 1, "include_locked": True}
    )
    assert resp2.status_code == 200, resp2.text
    s3b = next(s for s in resp2.json()["slots"] if s["panel"] == "p1_s3")
    assert s3b["status"] == "created"


def test_match_scene_tones_skips_blueprint_renders(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client, model="blueprint-grid-v1")
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    before_tree = _tree(pdir)
    resp = client.post(
        f"/api/projects/{SLUG}/tone-match", json={"panels": ["p1_s1", "p1_s2", "p1_s3"]}
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["created_count"] == 0 and data["groups"] == []
    assert {s["skipped_reason"] for s in data["slots"]} == {"blueprint_render"}
    assert _tree(pdir) == before_tree
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]


def test_match_scene_tones_repeat_run_grades_from_root_and_is_stable(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    first = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    new1 = next(s["new_render_id"] for s in first["slots"] if s["panel"] == "p1_s3")
    second = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    # already within tolerance -> nothing further to do, takes do not pile up
    assert second["groups"][0]["before"]["diverged"] is False
    slot = store.get_project(SLUG).pages[0].slots["s3"]
    assert slot.active_render_id == new1 or slot.renders[-1].derived_from == ids["s3"]


def test_match_scene_tones_skips_root_missing_instead_of_compounding(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)

    first = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    new1 = next(s["new_render_id"] for s in first["slots"] if s["panel"] == "p1_s3")
    graded_rel = f"panels/p1_s3_{new1}.png"
    # The graded take drifts again (e.g. a later edit) while its un-graded root file is gone.
    _make_panel(pdir / graded_rel, *BRIGHT_C, seed=3)
    (pdir / f"panels/p1_s3_{ids['s3']}.png").unlink()
    renders_before = [r.render_id for r in store.get_project(SLUG).pages[0].slots["s3"].renders]
    graded_bytes = (pdir / graded_rel).read_bytes()

    for dry_run in (True, False):
        data = client.post(
            f"/api/projects/{SLUG}/tone-match", json={"page_number": 1, "dry_run": dry_run}
        ).json()
        s3 = next(s for s in data["slots"] if s["panel"] == "p1_s3")
        assert s3["status"] == "skipped" and s3["skipped_reason"] == "root_missing", s3
        assert s3["new_render_id"] is None

    after = store.get_project(SLUG).pages[0].slots["s3"]
    assert [r.render_id for r in after.renders] == renders_before  # no new (compounded) take
    assert after.active_render_id == new1
    assert (pdir / graded_rel).read_bytes() == graded_bytes  # graded file untouched


def test_match_scene_tones_regrades_from_root_when_root_present(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    first = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    new1 = next(s["new_render_id"] for s in first["slots"] if s["panel"] == "p1_s3")
    _make_panel(pdir / f"panels/p1_s3_{new1}.png", *BRIGHT_C, seed=3)  # drifts again
    data = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    s3 = next(s for s in data["slots"] if s["panel"] == "p1_s3")
    assert s3["status"] == "created", s3
    new2 = next(
        r for r in store.get_project(SLUG).pages[0].slots["s3"].renders if r.render_id == s3["new_render_id"]
    )
    assert new2.derived_from == ids["s3"]  # graded from the root, not from the graded take


def test_source_render_unknown_or_cyclic_root_is_root_missing(tmp_path: Path) -> None:
    from panelpress.models import Slot
    from panelpress.scene_tone_service import _source_render

    (tmp_path / "panels").mkdir()
    _make_panel(tmp_path / "panels/g.png", *DARK_A, seed=1)

    def _r(rid: str, derived: str | None, post: str | None) -> PanelRender:
        return PanelRender(
            render_id=rid, image_path="panels/g.png", width=W, height=H, seed=1,
            engine_id="blueprint-local", derived_from=derived, postprocess=post,
        )

    slot = Slot(slot_id="s1", panel_id="p1_s1")
    slot.renders = [_r("g", None, "tone_match")]  # graded take with no recorded root
    slot.active_render_id = "g"
    assert _source_render(slot, tmp_path) == "root_missing"

    slot.renders = [_r("g", "ghost", "tone_match")]  # root id not in the slot's takes
    assert _source_render(slot, tmp_path) == "root_missing"

    slot.renders = [_r("a", "b", "tone_match"), _r("b", "a", "tone_match")]  # cycle
    slot.active_render_id = "a"
    assert _source_render(slot, tmp_path) == "root_missing"

    slot.renders = [_r("a", None, None)]  # plain take still resolves
    slot.active_render_id = "a"
    picked = _source_render(slot, tmp_path)
    assert not isinstance(picked, str) and picked[0].render_id == "a"


def test_match_scene_tones_recomposites_pages_that_already_have_a_composite(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _seed_project(client)
    assert client.post(f"/api/projects/{SLUG}/pages/1/composite", json={}).status_code == 200
    dry = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1, "dry_run": True}).json()
    assert dry["recomposited_pages"] == []
    data = client.post(f"/api/projects/{SLUG}/tone-match", json={"page_number": 1}).json()
    assert data["created_count"] >= 1
    assert data["recomposited_pages"] == [1]


def test_match_scene_tones_validation_errors(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _seed_project(client)
    url = f"/api/projects/{SLUG}/tone-match"
    assert client.post(url, json={}).status_code == 400
    assert client.post(url, json={"page_number": 1, "panels": ["p1_s1"]}).status_code == 400
    assert client.post(url, json={"page_number": 1, "strength": 1.5}).status_code == 422
    assert client.post(url, json={"page_number": 99}).status_code == 400
    assert client.post("/api/projects/nope-nope/tone-match", json={"page_number": 1}).status_code == 404


def test_bw_manga_project_reports_luma_only_and_stays_gray(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    proj = store.get_project(SLUG)
    proj.render_mode = "bw_manga"
    for sid in ("s1", "s2", "s3"):
        rel = proj.pages[0].slots[sid].renders[0].image_path
        Image.open(pdir / rel).convert("L").convert("RGB").save(pdir / rel)
    store.save_project(proj)

    resp = client.post(
        f"/api/projects/{SLUG}/tone-match",
        json={"panels": ["p1_s1", "p1_s2", "p1_s3"], "strength": 1.0},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["color_space"] == "luma_only_srgb"
    new_id = next(s["new_render_id"] for s in data["slots"] if s["panel"] == "p1_s3")
    assert new_id and new_id != ids["s3"]
    arr = np.asarray(Image.open(pdir / "panels" / f"p1_s3_{new_id}.png").convert("RGB"))
    assert np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])


# ---------------------------------------------------------------------------
# MCP
# ---------------------------------------------------------------------------


def test_match_scene_tones_mcp_schema_and_annotations() -> None:
    spec = next(t for t in MCP_TOOLS if t["name"] == "match_scene_tones")
    assert spec["inputSchema"]["required"] == ["slug"]
    props = spec["inputSchema"]["properties"]
    for key in ("panels", "page_number", "include_adjacent", "reference_panel", "strength", "dry_run", "include_locked", "only_diverged"):
        assert key in props
    for word in ("only_diverged", "group_not_diverged", "resolved", "hint", "would_worsen", "unresolved_groups"):
        assert word in spec["description"]
    assert spec["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    }
    assert "switch_take" in spec["description"] and "harmoniz" in spec["description"]

    by_name = {t["name"]: t for t in MCP_TOOLS}
    for name in ("update_page_slots", "render_slot"):
        assert "reference_images" in json.dumps(by_name[name])
        assert "reference_images_used" in json.dumps(by_name[name])


def test_match_scene_tones_mcp_handler_passes_through(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store

    def _call(args: dict[str, Any]) -> dict[str, Any]:
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "match_scene_tones", "arguments": args},
            },
        )
        assert resp.status_code == 200
        return resp.json()["result"]

    dry = _call({"slug": SLUG, "page_number": 1, "dry_run": True})
    assert dry["isError"] is False
    dry_body = json.loads(dry["content"][0]["text"])
    assert dry_body["dry_run"] is True and dry_body["would_create_count"] >= 1
    assert dry_body["groups"][0]["before"]["diverged"] is True
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]

    real = _call({"slug": SLUG, "page_number": 1, "strength": 0.9})
    assert real["isError"] is False
    real_body = json.loads(real["content"][0]["text"])
    assert real_body["created_count"] >= 1 and real_body["strength"] == 0.9
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id != ids["s3"]

    bad = _call({"slug": SLUG})  # neither panels nor page_number -> REST 400 surfaces as tool error
    assert bad["isError"] is True


# ---------------------------------------------------------------------------
# only_diverged / resolved / hint / would_worsen
# ---------------------------------------------------------------------------

# Not diverged (luma spread well under 90) but not "already close" either: a real grade is possible.
MID_C = ((95, 105, 135), (205, 175, 150))
# Lighting clash: cool cyan vs warm amber with similar luma. Both saturated, hues ~135 deg apart.
CYAN_A = ((20, 105, 135), (95, 200, 220))
AMBER_C = ((150, 100, 20), (240, 185, 80))


def _post(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    resp = client.post(f"/api/projects/{SLUG}/tone-match", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_only_diverged_default_skips_non_diverged_group_and_creates_no_takes(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client, specs={"s1": DARK_A, "s2": DARK_B, "s3": MID_C})
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    before_tree = _tree(pdir)
    before_json = store.get_project(SLUG).model_dump_json()

    for body in ({"page_number": 1}, {"panels": ["p1_s1", "p1_s2", "p1_s3"]}):  # panels honor it too
        data = _post(client, body)
        grp = data["groups"][0]
        assert grp["before"]["diverged"] is False
        assert grp["graded"] is False and grp["resolved"] is None and grp["hint"] is None
        assert data["unresolved_groups"] == 0
        assert data["created_count"] == 0 and data["would_create_count"] == 0
        assert {s["skipped_reason"] for s in data["slots"]} == {"group_not_diverged"}
        assert all(s["status"] == "skipped" and s["new_render_id"] is None for s in data["slots"])
    assert _tree(pdir) == before_tree
    assert store.get_project(SLUG).model_dump_json() == before_json
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]


def test_only_diverged_false_grades_non_diverged_group(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client, specs={"s1": DARK_A, "s2": DARK_B, "s3": MID_C})
    dry = _post(client, {"page_number": 1, "only_diverged": False, "dry_run": True})
    assert dry["would_create_count"] >= 1

    data = _post(client, {"page_number": 1, "only_diverged": False})
    grp = data["groups"][0]
    assert grp["before"]["diverged"] is False
    assert grp["graded"] is True and grp["resolved"] is True and grp["hint"] is None
    assert data["unresolved_groups"] == 0
    assert data["created_count"] >= 1
    s3 = next(s for s in data["slots"] if s["panel"] == "p1_s3")
    assert s3["status"] == "created" and s3["old_render_id"] == ids["s3"]


def test_diverged_group_reports_graded_and_resolved(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    _seed_project(client)
    data = _post(client, {"page_number": 1})
    grp = data["groups"][0]
    assert grp["graded"] is True and grp["resolved"] is True and grp["hint"] is None
    assert grp["tripped_after"] == []
    assert data["unresolved_groups"] == 0


def test_hue_clash_group_is_graded_but_unresolved_with_hint(tmp_path: Path) -> None:
    # Synthetic clean cyan-vs-amber patches ARE fully fixable by full-strength Lab mean/std transfer
    # (verified: strength=1.0 resolves them), so a deterministic "graded but still diverged" case
    # is a partial grade (strength 0.5): luma/rgb drop but the hue gap stays > 95 deg. The grade
    # improves every metric, so would_worsen does not trigger; the response must say so via `hint`.
    client = _make_client(tmp_path)
    _seed_project(client, specs={"s1": CYAN_A, "s2": AMBER_C})
    data = _post(client, {"page_number": 1, "strength": 0.5})
    grp = data["groups"][0]
    assert grp["before"]["diverged"] is True
    assert grp["before"]["luma_spread"] < 90.0  # not a luma problem: colour/lighting clash
    assert grp["graded"] is True
    assert grp["resolved"] is False and grp["after"]["diverged"] is True
    assert grp["tripped_after"] == ["hue"]
    hint = grp["hint"]
    assert hint and "hue/lighting" in hint and "hue gap" in hint
    assert "reference_panel" in hint and "reference_images" in hint and "manage_waivers" in hint
    assert data["unresolved_groups"] == 1
    assert data["created_count"] >= 1  # graded, not refused: metrics improved, so no would_worsen


def test_is_worse_requires_all_three_metrics_to_worsen() -> None:
    from panelpress.scene_tone_service import _is_worse

    base = {"luma_spread": 40.0, "rgb_spread": 50.0, "max_hue_diff": 30.0}
    assert _is_worse(base, {"luma_spread": 41.0, "rgb_spread": 51.0, "max_hue_diff": 31.0}) is True
    assert _is_worse(base, {"luma_spread": 41.0, "rgb_spread": 51.0, "max_hue_diff": 30.0}) is False
    assert _is_worse(base, {"luma_spread": 41.0, "rgb_spread": 49.0, "max_hue_diff": 31.0}) is False
    assert _is_worse(base, base) is False


def test_would_worsen_group_is_not_graded_and_reverted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import panelpress.scene_tone_service as svc

    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    pdir = store.project_dir(SLUG)
    before_tree = _tree(pdir)
    vec = np.array([40.0, 10.0, -30.0], dtype=np.float32)

    def _push_away(img: Image.Image, src: Any, tgt: Any, **kw: Any) -> Image.Image:
        # Adversarial grader: moves each panel AWAY from the target (brighter+warmer if it was
        # brighter, darker+cooler if darker). Verified to raise luma, rgb and hue spread at once.
        sign = 1.0 if src.luma_mean >= tgt.luma_mean else -1.0
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) + sign * vec
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    monkeypatch.setattr(svc, "tone_match_image", _push_away)
    data = _post(client, {"page_number": 1})
    grp = data["groups"][0]
    assert grp["before"]["diverged"] is True
    assert grp["graded"] is False and grp["resolved"] is None
    assert grp["rejected_after"]["luma_spread"] >= grp["before"]["luma_spread"]
    assert grp["after"] == grp["before"]  # reverted in memory: reported state is the un-graded one
    assert grp["hint"] and "worse" in grp["hint"] and "reference_panel" in grp["hint"]
    assert data["unresolved_groups"] == 1
    assert data["created_count"] == 0 and data["recomposited_pages"] == []
    assert {s["skipped_reason"] for s in data["slots"] if s["panel"] == "p1_s3"} == {"would_worsen"}
    assert all(s["new_render_id"] is None for s in data["slots"])
    assert _tree(pdir) == before_tree
    assert store.get_project(SLUG).pages[0].slots["s3"].active_render_id == ids["s3"]


def test_later_non_diverged_group_does_not_overwrite_earlier_graded_result(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ids = _seed_project(client)
    store = client.app.state.project_store
    proj = store.get_project(SLUG)
    for sid in ("s1", "s2", "s3"):
        proj.pages[0].slots[sid].character_profile_ids = ["hero", "sidekick"]
    store.save_project(proj)

    data = _post(client, {"page_number": 1})
    assert len(data["groups"]) == 2
    assert data["groups"][0]["graded"] is True
    # sidekick's group sees the already-graded stats: not diverged any more, and it must not
    # replace the real 'created' outcome with group_not_diverged.
    assert data["groups"][1]["before"]["diverged"] is False and data["groups"][1]["graded"] is False
    s3 = next(s for s in data["slots"] if s["panel"] == "p1_s3")
    assert s3["status"] == "created" and s3["old_render_id"] == ids["s3"]

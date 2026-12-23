"""Tests for Milestone M3B: Showrunner locks/lint/presets & Project/Page API endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult, WriterEngineAdapter
from panelpress.app import create_app
from panelpress.models import (
    Balloon,
    CastMember,
    EngineConfig,
    LocationProfile,
    PanelRender,
    SfxItem,
)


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


class _ScriptedWriter(WriterEngineAdapter):
    adapter_type: ClassVar[str] = "lm_studio"

    def __init__(
        self,
        steps: list[dict[str, Any]] | None = None,
        *,
        mode: str = "lm_studio",
    ) -> None:
        self.steps = list(steps or [])
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def probe(self, engine: EngineConfig) -> EngineProbeResult:
        return EngineProbeResult(
            engine_id=engine.id,
            adapter=engine.adapter,
            status="online",
            online=True,
            models=["qwen3-coder"],
            vlm_models=["qwen3-coder"],
        )

    def chat(
        self,
        engine: EngineConfig,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "model": model, "kwargs": dict(kwargs)})
        if not self.steps:
            return {
                "model": model or "qwen3-coder",
                "content": "Done.",
                "mode": self.mode,
                "tool_calls": [],
            }
        nxt = self.steps.pop(0)
        return {
            "model": nxt.get("model", model or "qwen3-coder"),
            "content": nxt.get("content", ""),
            "raw_content": nxt.get("raw_content", nxt.get("content", "")),
            "tool_calls": nxt.get("tool_calls", []),
            "mode": nxt.get("mode", self.mode),
        }


def _setup_writer_and_project(
    client: TestClient,
    slug: str,
    steps: list[dict[str, Any]],
    *,
    autonomy_level: int = 5,
    render_mode: str = "color",
) -> _ScriptedWriter:
    writer = _ScriptedWriter(steps)
    client.app.state.engine_registry.register_writer_adapter("lm_studio", writer)
    if client.app.state.config_manager.get_engine("writer-mock") is None:
        r_eng = client.post(
            "/api/engines",
            json={
                "id": "writer-mock",
                "name": "Writer Mock",
                "role": "writer",
                "adapter": "lm_studio",
                "endpoint": "http://127.0.0.1:1234",
                "default_model": "qwen3-coder",
            },
        )
        assert r_eng.status_code == 201, r_eng.text
    r_proj = client.post(
        "/api/projects",
        json={
            "slug": slug,
            "title": "Test Project",
            "autonomy_level": autonomy_level,
            "default_writer_engine_id": "writer-mock",
            "render_mode": render_mode,
        },
    )
    assert r_proj.status_code == 201, r_proj.text
    return writer


def _make_panel_png(path: Path, bg: tuple[int, int, int], fg: tuple[int, int, int]) -> Path:
    im = Image.new("RGB", (896, 832), bg)
    draw = ImageDraw.Draw(im)
    draw.ellipse([260, 140, 636, 520], fill=fg, outline=(20, 20, 20), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "PNG")
    im.close()
    return path


# ---------------------------------------------------------------------------
# Showrunner R1: Hair & Palette Auto-Extraction + Backward Compatibility
# ---------------------------------------------------------------------------


def test_showrunner_upsert_extracts_hair_and_palette_locks(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    writer = _setup_writer_and_project(client, "cast-extract", [])

    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_auto",
                    "type": "function",
                    "function": {
                        "name": "manage_character_profile",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "profile_id": "kira",
                                "name": "Kira",
                                "sheet_notes": "sleek silver bob with crimson hair streak",
                                "default_wardrobe": "navy trenchcoat, dark boots",
                                "accessories": "gold hoop earrings",
                            }
                        ),
                    },
                },
                {
                    "id": "tc_partial",
                    "type": "function",
                    "function": {
                        "name": "manage_character_profile",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "profile_id": "extra",
                                "name": "Extra",
                                "palette_locks": ["emerald scarf"],
                            }
                        ),
                    },
                },
            ]
        },
        {"content": "Cast saved."},
    ]

    resp = client.post(
        "/api/projects/cast-extract/showrunner/turn",
        json={"prompt": "Add Kira and Extra", "autonomy_level": 5},
    )
    assert resp.status_code == 200, resp.text
    cast = resp.json()["project"]["cast"]

    kira = cast["kira"]
    assert "silver bob" in kira["canonical_hair_lock"].lower()
    pal_low = [p.lower() for p in kira["palette_locks"]]
    assert any("crimson" in p for p in pal_low)
    assert any("navy" in p for p in pal_low)
    assert any("gold" in p for p in pal_low)

    # Partial call without hair cues succeeds with explicit palette_locks
    assert cast["extra"]["palette_locks"] == ["emerald scarf"]

    # Explicit require_hair_lock=True rejects empty hair cues cleanly inside tool result
    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_strict",
                    "type": "function",
                    "function": {
                        "name": "manage_character_profile",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "profile_id": "blank_strict",
                                "name": "Blank",
                                "default_wardrobe": "navy trenchcoat",
                                "require_hair_lock": True,
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Validation failed as expected."},
    ]
    resp2 = client.post(
        "/api/projects/cast-extract/showrunner/turn",
        json={"prompt": "Strict upsert", "autonomy_level": 5},
    )
    assert resp2.status_code == 200
    assert resp2.json()["tool_trace"][0]["ok"] is False
    assert "canonical_hair_lock is required" in resp2.json()["tool_trace"][0]["summary"]
    assert "blank_strict" not in resp2.json()["project"]["cast"]


# ---------------------------------------------------------------------------
# Showrunner R5: Genre Presets, Auto-Inference & Explicit Override Guards
# ---------------------------------------------------------------------------


def test_showrunner_genre_preset_and_auto_inference_guards(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Explicit style_preset / genre applies preset fonts & page_chrome while honoring explicit font override
    writer1 = _setup_writer_and_project(client, "genre-explicit", [])
    writer1.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_meta1",
                    "type": "function",
                    "function": {
                        "name": "update_project_metadata",
                        "arguments": json.dumps(
                            {
                                "title": "BLOOD MOON",
                                "genre": "horror",
                                "sfx_font": "bangers",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Applied horror style."},
    ]
    r1 = client.post(
        "/api/projects/genre-explicit/showrunner/turn",
        json={"prompt": "Set horror genre"},
    )
    assert r1.status_code == 200, r1.text
    p1 = r1.json()["project"]
    assert p1["style_preset"] == "horror_occult"
    assert p1["dialogue_font"] == "patrick_hand"
    assert p1["sfx_font"] == "bangers"  # explicit override preserved
    assert p1["title_font"] == "creepster"
    assert p1["page_chrome"]["border_style"] == "rough_heavy"
    assert p1["page_chrome"]["header_accent_color"] == "#C0392B"

    # 2. Auto-inference from synopsis keywords when style_preset is unset & factory defaults intact
    writer2 = _setup_writer_and_project(client, "genre-infer", [])
    writer2.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_infer",
                    "type": "function",
                    "function": {
                        "name": "update_project_metadata",
                        "arguments": json.dumps(
                            {
                                "title": "ORBITAL RUN",
                                "synopsis": "A cyberpunk hacker infiltrates a futuristic orbital neon citadel.",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Inferred cyberpunk."},
    ]
    r2 = client.post(
        "/api/projects/genre-infer/showrunner/turn",
        json={"prompt": "Set cyberpunk synopsis"},
    )
    assert r2.status_code == 200, r2.text
    p2 = r2.json()["project"]
    assert p2["style_preset"] == "cyberpunk_hyperreal"
    assert p2["page_chrome"]["border_style"] == "neon_tech"
    assert p2["page_chrome"]["header_accent_color"] == "#00D2D3"

    # 3. Guard: when no genre keywords match, stay on factory defaults
    writer3 = _setup_writer_and_project(client, "genre-nomatch", [])
    writer3.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_plain",
                    "type": "function",
                    "function": {
                        "name": "update_project_metadata",
                        "arguments": json.dumps(
                            {
                                "title": "MORNING DELIVERY",
                                "synopsis": "Two neighbors share coffee on the porch.",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Updated plain title."},
    ]
    r3 = client.post(
        "/api/projects/genre-nomatch/showrunner/turn",
        json={"prompt": "Update title"},
    )
    assert r3.status_code == 200
    p3 = r3.json()["project"]
    assert p3["style_preset"] is None
    assert p3["dialogue_font"] == "comic_neue"
    assert p3["page_chrome"]["border_style"] == "clean_ink"

    # 4. Guard: do NOT override when render_mode already differs (bw_manga) or caller specifies fonts/chrome
    writer4 = _setup_writer_and_project(client, "genre-bw-guard", [], render_mode="bw_manga")
    writer4.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_bw",
                    "type": "function",
                    "function": {
                        "name": "update_project_metadata",
                        "arguments": json.dumps(
                            {
                                "synopsis": "A cyberpunk hacker races through neon rain.",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Kept bw_manga."},
    ]
    r4 = client.post(
        "/api/projects/genre-bw-guard/showrunner/turn",
        json={"prompt": "Update synopsis"},
    )
    assert r4.status_code == 200
    p4 = r4.json()["project"]
    assert p4["render_mode"] == "bw_manga"
    assert p4["style_preset"] is None


# ---------------------------------------------------------------------------
# Showrunner R4: Finalizer Script Lint (Auto-Apply + Approve Plan)
# ---------------------------------------------------------------------------


def test_showrunner_finalizer_script_lint_auto_cleans_and_attaches_report(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    writer = _setup_writer_and_project(client, "sr-lint", [], autonomy_level=5)

    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_cast",
                    "type": "function",
                    "function": {
                        "name": "manage_character_profile",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "profile_id": "hero",
                                "name": "Hero",
                                "canonical_hair_lock": "spiky black hair",
                            }
                        ),
                    },
                },
                {
                    "id": "tc_write",
                    "type": "function",
                    "function": {
                        "name": "write_page_panels",
                        "arguments": json.dumps(
                            {
                                "page_number": 1,
                                "scene_header": "ACT I \u2014 THE DOCKS",
                                "panels": {
                                    "s1": {
                                        "chunks": [
                                            "Hero looking sheepish in a speech bubble",
                                            "navy coat",
                                            "leaning against rail",
                                            "rainy dock",
                                        ],
                                        "balloons": [
                                            {
                                                "speaker": "Hero",
                                                "text": "Wait\u2014don\u2019t move\u2026",
                                            }
                                        ],
                                        "sfx": [
                                            {"text": "KRAKCK"},
                                            {"text": "WARMTH"},
                                            {"text": "BOOM"},
                                            {"text": "THUD"},
                                        ],
                                    }
                                },
                            }
                        ),
                    },
                },
            ]
        },
        {"content": "Scripted page 1."},
    ]

    resp = client.post(
        "/api/projects/sr-lint/showrunner/turn",
        json={"prompt": "Script page 1", "autonomy_level": 5},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    lint_report = data["lint_report"]
    assert lint_report["passed"] is True
    assert lint_report["auto_cleaned_count"] >= 4

    proj = data["project"]
    page1 = proj["pages"][0]
    assert page1["scene_header"].isascii()
    assert "--" in page1["scene_header"]
    s1 = page1["slots"]["s1"]
    assert "sheepish" not in s1["chunks"][0].lower()
    assert "speech bubble" not in s1["chunks"][0].lower()
    assert s1["balloons"][0]["text"] == "Wait -- don't move..."
    # Mood-blacklisted WARMTH is removed and KRAKCK is spell-fixed to CRACK;
    # per-page SFX cap (>2) is flagged as a warning in Showrunner's finalizer.
    assert [x["text"] for x in s1["sfx"]] == ["CRACK", "BOOM", "THUD"]
    assert lint_report["warning_count"] >= 1
    assert any(
        iss["code"] == "sfx_per_page_cap" and iss["severity"] == "warning"
        for iss in lint_report["issues"]
    )


# ---------------------------------------------------------------------------
# REST Endpoints: Style Presets, Script Lint, Page Composite/Critic, Clone, Health
# ---------------------------------------------------------------------------


def test_style_presets_and_project_create_patch_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    presets_resp = client.get("/api/style-presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()["presets"]
    assert len(presets) == 13
    assert any(p["id"] == "cyberpunk_hyperreal" for p in presets)

    create_resp = client.post(
        "/api/projects",
        json={
            "slug": "api-preset",
            "title": "Neon Strike",
            "style_preset": "cyberpunk_hyperreal",
            "dialogue_font": "bangers",
            "tone_harmonization": False,
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    proj = create_resp.json()["project"]
    assert proj["style_preset"] == "cyberpunk_hyperreal"
    assert proj["dialogue_font"] == "bangers"  # explicit override
    assert proj["sfx_font"] == "bangers"
    assert proj["title_font"] == "acme"
    assert proj["page_chrome"]["border_style"] == "neon_tech"
    assert proj["tone_harmonization"] is False

    patch_resp = client.patch(
        "/api/projects/api-preset",
        json={
            "style_preset": "whimsical_fantasy",
            "page_chrome": {"border_width": 8},
            "tone_harmonization": True,
        },
    )
    assert patch_resp.status_code == 200, patch_resp.text
    patched = patch_resp.json()["project"]
    assert patched["style_preset"] == "whimsical_fantasy"
    assert patched["title_font"] == "mystery_quest"
    assert patched["page_chrome"]["border_style"] == "storybook_frame"
    assert patched["page_chrome"]["border_width"] == 8
    assert patched["tone_harmonization"] is True

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    caps = health_resp.json()["capabilities"]
    assert caps["qwen_charsheet_model"] == "qwen_image_2.1_q8p.ckpt"
    assert caps["script_lint"] is True
    assert caps["page_critic"] is True
    assert caps["style_presets"] is True
    assert caps["audio_drama_dsp"] is True
    assert caps["series_clone"] is True


def test_script_lint_endpoint_autoclean_and_strict_422(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r_create = client.post("/api/projects", json={"slug": "lint-api", "title": "Lint API"})
    assert r_create.status_code == 201

    store = client.app.state.project_store
    proj = store.get_project("lint-api")
    proj.cast = {
        "rue": CastMember(
            id="rue",
            name="Rue",
            canonical_hair_lock="",
            sheet_notes="long auburn braid",
        ),
        "blank": CastMember(id="blank", name="Blank", canonical_hair_lock=""),
    }
    proj.pages[0].slots["s1"].chunks = [
        "Rue standing sheepish",
        "dark jacket",
        "smiling",
        "street",
    ]
    proj.pages[0].slots["s1"].sfx = [SfxItem(text="WHSOSH"), SfxItem(text="WARMTH")]
    store.save_project(proj)

    # strict=True fails with HTTP 422 because `blank` still has empty canonical_hair_lock
    strict_resp = client.post(
        "/api/projects/lint-api/script/lint",
        json={"auto_clean": True, "strict": True},
    )
    assert strict_resp.status_code == 422
    detail = strict_resp.json()["detail"]
    assert detail["report"]["blocking_count"] == 1

    # Remove blank cast member; now auto_clean=True succeeds with HTTP 200 and cleans remaining issues
    proj_cur = store.get_project("lint-api")
    proj_cur.cast.pop("blank", None)
    store.save_project(proj_cur)

    ok_resp = client.post(
        "/api/projects/lint-api/script/lint",
        json={"auto_clean": True, "strict": True},
    )
    assert ok_resp.status_code == 200, ok_resp.text
    body = ok_resp.json()
    assert body["ok"] is True
    assert body["report"]["passed"] is True
    s1 = body["project"]["pages"][0]["slots"]["s1"]
    assert "sheepish" not in s1["chunks"][0].lower()
    assert [x["text"] for x in s1["sfx"]] == ["WHOOSH"]


def test_composite_and_page_critic_endpoint_lock_safety(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r_create = client.post(
        "/api/projects",
        json={
            "slug": "critic-api",
            "title": "Critic API",
            "style_preset": "cyberpunk_hyperreal",
        },
    )
    assert r_create.status_code == 201

    store = client.app.state.project_store
    pdir = store.project_dir("critic-api")
    img_a = _make_panel_png(pdir / "panels" / "p1_s1.png", (30, 50, 80), (230, 195, 170))
    proj = store.get_project("critic-api")
    proj.pages[0].slots["s1"].renders = [
        PanelRender(
            render_id="r1",
            image_path="panels/p1_s1.png",
            width=896,
            height=832,
            seed=1,
            engine_id="blueprint-local",
        )
    ]
    proj.pages[0].slots["s1"].active_render_id = "r1"
    proj.pages[0].slots["s1"].balloons = [Balloon(speaker="Hero", text="Lock and load.")]
    store.save_project(proj)
    assert img_a.is_file()

    # Composite page returns critic_report and persists page.critic_report
    comp_resp = client.post("/api/projects/critic-api/pages/1/composite", json={})
    assert comp_resp.status_code == 200, comp_resp.text
    comp_data = comp_resp.json()
    assert comp_data["critic_report"]["passed"] is True
    assert comp_data["critic_report"]["mode"] == "deterministic_local"
    assert comp_data["page"]["critic_report"]["passed"] is True

    # Register VLM writer and verify POST /pages/1/critic runs OUTSIDE store.get_lock("critic-api")
    lock_held_during_vlm: list[bool] = []
    project_lock = store.get_lock("critic-api")

    class _LockCheckVlm(WriterEngineAdapter):
        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                models=["qwen3.5-vl-9b"],
                vlm_models=["qwen3.5-vl-9b"],
                loaded_models=["qwen3.5-vl-9b"],
            )

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            # Attempt non-blocking acquire from a background thread to verify the project lock is NOT held
            import threading

            acquired = [False]

            def _try_acq() -> None:
                got = project_lock.acquire(blocking=False)
                acquired[0] = got
                if got:
                    project_lock.release()

            t = threading.Thread(target=_try_acq)
            t.start()
            t.join(timeout=2.0)
            lock_held_during_vlm.append(not acquired[0])
            return {
                "content": '{"cross_panel_consistency_ok": true, "notes": "Consistent look.", "issues": []}',
                "model": "qwen3.5-vl-9b",
            }

    client.app.state.engine_registry.register_writer_adapter("openai_compat", _LockCheckVlm())
    r_vlm = client.post(
        "/api/engines",
        json={
            "id": "vlm-critic",
            "name": "VLM Critic",
            "role": "writer",
            "adapter": "openai_compat",
            "endpoint": "http://127.0.0.1:18000",
            "default_model": "qwen3.5-vl-9b",
            "extra": {"vlm_models": ["qwen3.5-vl-9b"]},
        },
    )
    assert r_vlm.status_code == 201

    critic_resp = client.post(
        "/api/projects/critic-api/pages/1/critic",
        json={"use_vlm": True},
    )
    assert critic_resp.status_code == 200, critic_resp.text
    critic_data = critic_resp.json()
    assert critic_data["critic_report"]["mode"] == "vlm_hybrid"
    assert critic_data["critic_report"]["vlm_model"] == "qwen3.5-vl-9b"
    assert critic_data["page"]["critic_report"]["mode"] == "vlm_hybrid"
    assert lock_held_during_vlm == [False]


def test_clone_chapter_endpoint_201_409_and_404(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r_create = client.post(
        "/api/projects",
        json={
            "slug": "saga-one",
            "title": "Star Saga",
            "style_preset": "vice_sunset_gta",
        },
    )
    assert r_create.status_code == 201

    store = client.app.state.project_store
    pdir = store.project_dir("saga-one")
    (pdir / "cast" / "hero.png").write_bytes(b"HERO")
    (pdir / "locations" / "club.png").write_bytes(b"CLUB")
    proj = store.get_project("saga-one")
    proj.cast["hero"] = CastMember(
        id="hero",
        name="Kai",
        canonical_hair_lock="short black hair",
        default_wardrobe="coral linen shirt",
        sheet_paths=["cast/hero.png"],
    )
    proj.locations["club"] = LocationProfile(
        id="club",
        name="Sunset Club",
        ambient_mood="synthwave rooftop",
        sheet_paths=["locations/club.png"],
    )
    proj.continuity.plot_facts = ["Kai escaped the marina."]
    proj.continuity.character_states = {"hero": "carrying stolen keycard"}
    store.save_project(proj)

    clone_resp = client.post(
        "/api/projects/saga-one/clone-chapter",
        json={
            "subtitle": "Chapter Two",
            "page_count": 2,
            "wardrobe_updates": {"hero": "midnight stealth jacket"},
        },
    )
    assert clone_resp.status_code == 201, clone_resp.text
    cloned = clone_resp.json()["project"]
    assert clone_resp.json()["source_slug"] == "saga-one"
    assert cloned["slug"] == "saga-one-ch2"
    assert cloned["parent_project_slug"] == "saga-one"
    assert cloned["series_chapter_number"] == 2
    assert cloned["issue_badge"] == "ISSUE #02"
    assert cloned["style_preset"] == "vice_sunset_gta"
    assert cloned["cast"]["hero"]["default_wardrobe"] == "midnight stealth jacket"
    assert cloned["continuity"]["plot_facts"] == ["Kai escaped the marina."]

    # Explicit duplicate slug -> 409 Conflict
    dup_resp = client.post(
        "/api/projects/saga-one/clone-chapter",
        json={"new_slug": "saga-one-ch2"},
    )
    assert dup_resp.status_code == 409

    # Missing source project -> 404 Not Found
    miss_resp = client.post(
        "/api/projects/does-not-exist/clone-chapter",
        json={},
    )
    assert miss_resp.status_code == 404


def test_cast_sheet_preview_forwards_use_qwen_charsheet_and_location_ambient_mood(
    tmp_path: Path,
) -> None:
    client = _make_client(tmp_path)
    writer = _setup_writer_and_project(client, "qwen-preview-loc", [], autonomy_level=5)

    writer.steps = [
        {
            "tool_calls": [
                {
                    "id": "tc_cast_q",
                    "type": "function",
                    "function": {
                        "name": "manage_character_profile",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "profile_id": "kira",
                                "name": "Kira",
                                "canonical_hair_lock": "silver bob with crimson streak",
                                "default_wardrobe": "navy trenchcoat",
                            }
                        ),
                    },
                },
                {
                    "id": "tc_loc_amb",
                    "type": "function",
                    "function": {
                        "name": "manage_location_bible",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "location_id": "neon_dock",
                                "name": "Neon Dock 7",
                                "visual_description": "Rain-slicked pier beneath glowing cranes",
                                "lighting_mood": "cyan neon fog",
                                "ambient_mood": "rainy neon dock",
                            }
                        ),
                    },
                },
            ]
        },
        {
            "tool_calls": [
                {
                    "id": "tc_loc_partial",
                    "type": "function",
                    "function": {
                        "name": "manage_location_bible",
                        "arguments": json.dumps(
                            {
                                "action": "upsert",
                                "location_id": "neon_dock",
                                "notes": "Updated security gate",
                            }
                        ),
                    },
                }
            ]
        },
        {"content": "Saved cast and location."},
    ]

    turn_resp = client.post(
        "/api/projects/qwen-preview-loc/showrunner/turn",
        json={"prompt": "Create Kira and Neon Dock 7", "autonomy_level": 5},
    )
    assert turn_resp.status_code == 200, turn_resp.text
    loc = turn_resp.json()["project"]["locations"]["neon_dock"]
    assert loc["ambient_mood"] == "rainy neon dock"
    assert loc["notes"] == "Updated security gate"

    # Preview cast sheet forwards use_qwen_charsheet=True -> selects qwen_image_2.1_q8p.ckpt
    preview_resp = client.post(
        "/api/projects/qwen-preview-loc/cast/kira/sheet/preview",
        json={"use_qwen_charsheet": True},
    )
    assert preview_resp.status_code == 200, preview_resp.text
    assert preview_resp.json()["model"] == "qwen_image_2.1_q8p.ckpt"

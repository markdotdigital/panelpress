"""Tests for M1 Declarative Model Capability Registry, genre recommendations, contracts, and APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from panelpress.adapters import drawthings_client
from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    EngineProbeResult,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.approval_gate import ProtectedNodeGate, expected_model_footprint_gb
from panelpress.charsheet_kit import classify_charsheet_model
from panelpress.model_manager import classify_model_family
from panelpress.model_registry import (
    clear_model_registry_cache,
    get_model_registry,
    recommend_models,
    resolve_model_capability,
)
from panelpress.models import EngineConfig, InpaintRequest, ProjectState, RenderRequest
from panelpress.style_presets import _PRESET_ALIASES, GENRE_STYLE_PRESETS


def _make_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    engines_yaml: list[dict[str, Any]] | None = None,
) -> TestClient:
    monkeypatch.setenv("PANELPRESS_DISABLE_REMOTE_CATALOG", "1")
    base_cfg = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    projects_dir = tmp_path / "projects"

    base_data = {
        "server": {"host": "127.0.0.1", "port": 8090, "projects_dir": str(projects_dir)},
        "engines": engines_yaml
        or [
            {
                "id": "blueprint-local",
                "name": "Blueprint Local",
                "role": "image",
                "adapter": "blueprint",
                "enabled": True,
            },
            {
                "id": "comfy-local",
                "name": "Local ComfyUI",
                "role": "image",
                "adapter": "comfyui",
                "endpoint": "http://127.0.0.1:8188",
                "default_model": "illustrious_xl_v1.safetensors",
                "enabled": True,
            },
        ],
    }
    base_cfg.write_text(yaml.safe_dump(base_data), encoding="utf-8")
    local_cfg.write_text("{}", encoding="utf-8")
    app = create_app(
        config_path=base_cfg,
        local_config_path=local_cfg,
        projects_dir=projects_dir,
    )
    return TestClient(app)


def test_bundled_registry_covers_all_required_families_and_schemas() -> None:
    clear_model_registry_cache()
    reg = get_model_registry()
    ids = {s.id for s in reg.specs}

    required_ids = {
        # FLUX + next-gen DiTs
        "flux_1_dev",
        "flux_1_schnell",
        "flux_1_kontext",
        "flux_2_dev",
        "flux_2_klein_9b",
        "flux_2_klein_4b",
        "flux_3_klein",
        "ideogram_4_6",
        "ideogram_4",
        "krea_2",
        "minimax_h3",
        "ernie_image",
        "hidream_i1",
        # SDXL + Anime
        "sdxl_base",
        "juggernaut_xl",
        "realistic_vision_xl",
        "illustrious_xl",
        "hassaku_xl_illustrious",
        "wai_nsfw_illustrious",
        "pony_diffusion_v6",
        "noobai_xl",
        "wai_shuffle_noob",
        "nova_anime_xl",
        # Qwen-Image
        "qwen_image_2_1",
        "qwen_image_2_1_turbo",
        "qwen_image_edit_2511",
        # Z-Image
        "z_image_turbo",
        "z_image_base",
        "character_design_sheet_izt",
        # Cloud Multi-Ref
        "cloud_flux_kontext",
        "cloud_gemini_image",
        "cloud_gpt_image",
        # LoRAs
        "fooocus_inpaint_v2_6",
        "sdxl_lightning_8_step",
        "dmd2_sdxl_4_step",
        "fix_hands_slider",
    }
    missing = required_ids - ids
    assert not missing, f"Missing required specs: {missing}"

    # Verify asset_kind separation & key family properties
    ill = reg.get("illustrious_xl")
    assert ill is not None
    assert ill.prompt_syntax == "booru_tags"
    assert ill.lora_format == "pony_sdxl"
    assert ill.sampler_defaults.clip_skip == 2

    f1 = reg.get("flux_1_dev")
    assert f1 is not None
    assert f1.prompt_syntax == "natural_prose"
    assert f1.lora_format == "flux"
    assert f1.sampler_defaults.guidance_embed == 3.5
    assert f1.sampler_defaults.negative_prompt_supported is False

    q_edit = reg.get("qwen_image_edit_2511")
    assert q_edit is not None
    assert q_edit.supports_multi_ref is True
    assert q_edit.max_refs >= 3
    assert "comfyui" in q_edit.runtime_compatibility

    fooocus = reg.get("fooocus_inpaint_v2_6")
    assert fooocus is not None
    assert fooocus.asset_kind == "lora"


def test_deterministic_resolution_precedence_and_unknown_fallback() -> None:
    # Exact id / alias beats pattern
    assert resolve_model_capability("flux_1_dev").id == "flux_1_dev"
    assert resolve_model_capability("flux_1_dev_q8p.ckpt").id == "flux_1_dev"
    assert resolve_model_capability("black-forest-labs/FLUX.1-dev").id == "flux_1_dev"

    # Longest / most-specific pattern wins over shorter family prefix
    assert resolve_model_capability("my_custom_flux_1_kontext_fp8.safetensors").id == "flux_1_kontext"
    assert resolve_model_capability("qwen_image_2.1_turbo_custom.ckpt").id == "qwen_image_2_1_turbo"
    assert resolve_model_capability("ideogram_4.6_custom_fp8.ckpt").id == "ideogram_4_6"

    # Support/VAE files must not misresolve as checkpoints
    assert resolve_model_capability("qwen_image_2.1_vae_f16.ckpt") is None

    # Unknown custom checkpoint returns None and falls back gracefully in legacy helpers
    assert resolve_model_capability("totally_unknown_custom_v3.safetensors") is None
    assert expected_model_footprint_gb("totally_unknown_custom_v3.safetensors") == 8.0
    assert classify_model_family("totally_unknown_custom_v3.safetensors") == "other"
    unk_caps = classify_charsheet_model("totally_unknown_custom_v3.safetensors", "comfyui")
    assert unk_caps["family"] == "unknown"
    knobs = drawthings_client.normalize_drawthings_knobs(model="totally_unknown_custom_v3.safetensors")
    assert knobs["sampler"] == "DPM++ 2M AYS"


def test_override_deep_merge_and_per_project_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_model_registry_cache()
    env_override = tmp_path / "env_registry.yaml"
    env_override.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "flux_1_dev",
                        "min_vram_gb": 10.5,
                        "sampler_defaults": {"steps": 20},
                    },
                    {
                        "id": "studio_custom_sdxl",
                        "display_name": "Studio Custom SDXL",
                        "family": "sdxl",
                        "arch_group": "sdxl_anime",
                        "patterns": ["studio_custom_sdxl"],
                        "min_vram_gb": 6.5,
                        "lora_format": "sdxl",
                        "prompt_syntax": "booru_tags",
                        "recommended_genres": {"anime": 99},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PANELPRESS_MODEL_REGISTRY_PATH", str(env_override))

    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()
    (proj_a / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "flux_1_dev",
                        "sampler_defaults": {"steps": 14, "cfg_scale": 1.5},
                    },
                    {
                        "id": "proj_a_only_model",
                        "display_name": "Proj A Only",
                        "family": "flux_1",
                        "arch_group": "flux1",
                        "patterns": ["proj_a_only"],
                        "min_vram_gb": 7.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (proj_b / "model_registry.yaml").write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "flux_1_dev",
                        "min_vram_gb": 16.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    reg_a = get_model_registry(project_dir=proj_a)
    reg_b = get_model_registry(project_dir=proj_b)

    f1_a = reg_a.get("flux_1_dev")
    f1_b = reg_b.get("flux_1_dev")
    assert f1_a is not None and f1_b is not None
    # Deep merge preserved env override min_vram_gb in proj_a while overriding steps/cfg
    assert f1_a.min_vram_gb == 10.5
    assert f1_a.sampler_defaults.steps == 14
    assert f1_a.sampler_defaults.cfg_scale == 1.5
    assert f1_a.sampler_defaults.sampler == "Euler A Trailing"

    # Project isolation: proj_b keeps env steps=20, overrides min_vram_gb=16.0, does NOT see proj_a_only_model
    assert f1_b.min_vram_gb == 16.0
    assert f1_b.sampler_defaults.steps == 20
    assert reg_a.get("proj_a_only_model") is not None
    assert reg_b.get("proj_a_only_model") is None

    # Studio custom model registered cleanly
    assert reg_a.get("studio_custom_sdxl") is not None
    assert reg_a.resolve("studio_custom_sdxl_v2.safetensors").id == "studio_custom_sdxl"


def test_genre_ranked_recommendations_across_all_presets_and_vram() -> None:
    clear_model_registry_cache()
    assert len(GENRE_STYLE_PRESETS) == 23

    # All 7 canonical presets + aliases produce non-empty recommendations
    for preset_id in GENRE_STYLE_PRESETS:
        recs = recommend_models(genre=preset_id, limit=5)
        assert recs, f"No recommendations for preset {preset_id}"
        assert recs[0].score > 0
    for alias in _PRESET_ALIASES:
        recs = recommend_models(genre=alias, limit=3)
        assert recs, f"No recommendations for alias {alias}"

    # Seinen / B&W Manga ranks anime/manga checkpoints above photoreal SDXL / Flux Schnell
    manga_recs = recommend_models(genre="seinen_noir_manga", limit=50)
    manga_ids = [r.spec_id for r in manga_recs]
    assert manga_ids.index("wai_shuffle_noob") < manga_ids.index("juggernaut_xl")
    assert manga_ids.index("illustrious_xl") < manga_ids.index("flux_1_schnell")
    # Strictly non-alphabetical
    assert manga_ids != sorted(manga_ids)

    # Photoreal / Cyberpunk ranks FLUX.3 / Krea / Qwen / Juggernaut above Pony Diffusion
    cyber_recs = recommend_models(genre="cyberpunk_neon", limit=50)
    cyber_ids = [r.spec_id for r in cyber_recs]
    assert cyber_ids.index("flux_3_klein") < cyber_ids.index("pony_diffusion_v6")
    assert cyber_ids.index("juggernaut_xl") < cyber_ids.index("pony_diffusion_v6")

    # 8 GB VRAM filtering/penalization: 6GB SDXL/Z-Image/FLUX.2-Klein-4B fit, >8GB models penalized
    low_vram_recs = recommend_models(genre="photoreal", vram_gb=8.0, limit=30)
    by_id = {r.spec_id: r for r in low_vram_recs}
    assert by_id["juggernaut_xl"].vram_fit == "fits"
    assert by_id["flux_2_klein_4b"].vram_fit == "fits"
    assert by_id["flux_2_dev"].vram_fit == "exceeds"
    assert by_id["minimax_h3"].vram_fit == "exceeds"
    assert by_id["cloud_flux_kontext"].vram_fit == "cloud"
    assert by_id["juggernaut_xl"].score > by_id["flux_2_dev"].score

    # Multi-ref requirement promotes max_refs >= 3 models over 0-ref models
    ref_recs = recommend_models(genre="cyberpunk_hyperreal", requires_refs=3, limit=25)
    ref_by_id = {r.spec_id: r for r in ref_recs}
    assert ref_by_id["flux_3_klein"].score > ref_by_id["krea_2"].score


def test_engine_config_contracts_and_registry_tts_support(tmp_path: Path) -> None:
    # ComfyUI requires role=image and non-empty endpoint
    comfy = EngineConfig(
        id="comfy-1",
        name="ComfyUI Local",
        role="image",
        adapter="comfyui",
        endpoint="http://127.0.0.1:8188",
    )
    assert comfy.adapter == "comfyui"
    with pytest.raises(ValidationError):
        EngineConfig(
            id="comfy-bad-role",
            name="Comfy Bad",
            role="writer",
            adapter="comfyui",
            endpoint="http://127.0.0.1:8188",
        )
    with pytest.raises(ValidationError):
        EngineConfig(
            id="comfy-no-ep",
            name="Comfy No EP",
            role="image",
            adapter="comfyui",
            endpoint="",
        )

    # OpenRouter defaults endpoint & requires role=writer
    or_eng = EngineConfig(
        id="openrouter-1",
        name="OpenRouter",
        role="writer",
        adapter="openrouter",
        api_key_env="OPENROUTER_API_KEY",
    )
    assert or_eng.endpoint == "https://openrouter.ai/api/v1"
    with pytest.raises(ValidationError):
        EngineConfig(
            id="or-bad",
            name="OR Bad",
            role="image",
            adapter="openrouter",
        )

    # Kokoro TTS defaults endpoint & requires role=tts
    kokoro_eng = EngineConfig(
        id="kokoro-1",
        name="Kokoro Local",
        role="tts",
        adapter="kokoro_tts",
    )
    assert kokoro_eng.endpoint == "local://kokoro-82m"
    with pytest.raises(ValidationError):
        EngineConfig(
            id="kokoro-bad",
            name="Kokoro Bad",
            role="writer",
            adapter="kokoro_tts",
        )

    # EngineRegistry TTS adapter registration & probe + ProtectedNodeGate comfyui cancel
    reg = EngineRegistry(approval_state_path=tmp_path / "approvals.json")

    class _MockTTS:
        adapter_type = "kokoro_tts"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(
                engine_id=engine.id,
                adapter=engine.adapter,
                status="online",
                online=True,
                active_model="kokoro-82m",
                models=["kokoro-82m"],
            )

        def synthesize_speech(self, engine: EngineConfig, text: str, **_kw: Any) -> dict[str, Any]:
            return {"audio_bytes": b"RIFF", "mime_type": "audio/wav", "duration_sec": 0.1}

    reg.register_tts_adapter("kokoro_tts", _MockTTS())
    tts_probe = reg.probe(kokoro_eng)
    assert tts_probe.online is True
    assert tts_probe.active_model == "kokoro-82m"

    cancelled_calls: list[str] = []

    class _MockComfy:
        adapter_type = "comfyui"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(engine_id=engine.id, adapter=engine.adapter, status="online", online=True)

        def render_panel(self, *_a: Any, **_kw: Any) -> Any:
            raise NotImplementedError

        def inpaint_panel(self, *_a: Any, **_kw: Any) -> Any:
            raise NotImplementedError

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            cancelled_calls.append(engine_id)
            return 1

    reg.register_image_adapter("comfyui", _MockComfy())
    gate = ProtectedNodeGate(state_path=tmp_path / "gate.json")
    rev = gate.revoke_approval("comfy-1", registry=reg)
    assert rev.cancelled_streams == 1
    assert cancelled_calls == ["comfy-1"]

    # sec_var checks api_key_env first
    ev = gate.evaluate_node_eligibility(
        EngineConfig(
            id="comfy-guard",
            name="Comfy Guard",
            role="image",
            adapter="comfyui",
            endpoint="http://127.0.0.1:8188",
            api_key_env="COMFY_API_KEY",
            guard_policy={"headroom_url": "http://127.0.0.1:9999/status"},
        ),
        probe_result=EngineProbeResult(
            engine_id="comfy-guard",
            adapter="comfyui",
            status="offline",
            online=False,
            shared_secret_missing=True,
        ),
        headroom={"reachable": False, "error": "down"},
    )
    assert any("COMFY_API_KEY" in r for r in ev.reasons)


def test_api_registry_recommend_and_engine_models_genre_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_model_registry_cache()
    client = _make_client(tmp_path, monkeypatch)
    reg = client.app.state.engine_registry
    with reg._lock:
        reg._probe_cache["comfy-local"] = EngineProbeResult(
            engine_id="comfy-local",
            adapter="comfyui",
            status="online",
            online=True,
            protocol="http",
            active_model="illustrious_xl_v1.safetensors",
            models=[
                "flux1-dev.safetensors",
                "illustrious_xl_v1.safetensors",
                "juggernautXL_v9Rundiffusionphoto2.safetensors",
            ],
            details={"vram_total_gb": 16.0},
        )

    r_reg = client.get("/api/models/registry")
    assert r_reg.status_code == 200
    reg_body = r_reg.json()
    assert reg_body["ok"] is True
    assert reg_body["count"] >= 20
    assert any(m["id"] == "flux_3_klein" for m in reg_body["models"])

    r_lora = client.get("/api/models/registry?asset_kind=lora")
    assert r_lora.status_code == 200
    assert all(m["asset_kind"] == "lora" for m in r_lora.json()["models"])

    r_rec = client.get(
        "/api/models/recommend?genre=bw_noir_manga&engine_id=comfy-local&include_uninstalled=true"
    )
    assert r_rec.status_code == 200
    rec_body = r_rec.json()
    assert rec_body["ok"] is True
    assert rec_body["runtime"] == "comfyui"
    assert rec_body["vram_gb"] == 16.0
    recs = rec_body["recommendations"]
    assert recs[0]["installed"] is True
    assert recs[0]["spec_id"] == "illustrious_xl"

    # Extended GET /api/engines/{id}/models?genre=...
    r_models_anime = client.get("/api/engines/comfy-local/models?genre=bw_noir_manga&vram_gb=16")
    assert r_models_anime.status_code == 200
    models_anime = r_models_anime.json()["models"]
    assert models_anime[0]["file"] == "illustrious_xl_v1.safetensors"
    assert models_anime[0]["prompt_syntax"] == "booru_tags"
    assert models_anime[0]["lora_format"] == "pony_sdxl"
    assert isinstance(models_anime[0]["recommendation_score"], (int, float))

    r_models_photo = client.get("/api/engines/comfy-local/models?genre=photoreal&vram_gb=16")
    assert r_models_photo.status_code == 200
    models_photo = r_models_photo.json()["models"]
    assert models_photo[0]["file"] in {
        "juggernautXL_v9Rundiffusionphoto2.safetensors",
        "flux1-dev.safetensors",
    }


def test_render_service_explicit_knobs_auto_align_and_comfyui_prompt_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path, monkeypatch)
    rs = client.app.state.render_service
    ps = client.app.state.project_store

    proj = ProjectState(
        slug="comfy-compile",
        title="Comfy Test",
        default_image_engine_id="comfy-local",
        style_preset="color_shonen",
        cast={
            "kira": {
                "id": "kira",
                "name": "Kira",
                "canonical_hair_lock": "silver bob hair, amber eyes",
                "default_wardrobe": "crimson flight jacket",
                "negative_hair_bans": ["blonde hair"],
            }
        },
        pages=[
            {
                "page_number": 1,
                "template_id": "turning_point_4panel",
                "slots": {
                    "s1": {
                        "slot_id": "s1",
                        "panel_id": "p1_s1",
                        "chunks": ["Kira stands on rooftop", "", "fierce smirk", ""],
                        "character_profile_ids": ["kira"],
                    },
                    "s2": {"slot_id": "s2", "panel_id": "p1_s2"},
                    "s3": {"slot_id": "s3", "panel_id": "p1_s3"},
                    "s4": {"slot_id": "s4", "panel_id": "p1_s4"},
                },
            }
        ],
    )
    ps.save_project(proj)

    captured_reqs: list[AdapterRenderRequest] = []

    class _StubComfy:
        adapter_type = "comfyui"

        def probe(self, engine: EngineConfig) -> EngineProbeResult:
            return EngineProbeResult(engine_id=engine.id, adapter=engine.adapter, status="online", online=True)

        def render_panel(self, engine: EngineConfig, req: AdapterRenderRequest, emit_event: Any = None) -> Any:
            from PIL import Image

            captured_reqs.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (40, 50, 60)).save(req.out_path, "PNG")
            from panelpress.adapters.base import AdapterRenderResult

            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "",
                sampler=req.sampler,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
            )

        def inpaint_panel(self, engine: EngineConfig, req: AdapterInpaintRequest, emit_event: Any = None) -> Any:
            from PIL import Image

            captured_reqs.append(req)
            req.out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (req.width, req.height), (60, 70, 80)).save(req.out_path, "PNG")
            from panelpress.adapters.base import AdapterRenderResult

            return AdapterRenderResult(
                render_id=req.render_id,
                image_path=req.out_path,
                width=req.width,
                height=req.height,
                seed=req.seed,
                engine_id=engine.id,
                model=req.model or "",
                sampler=req.sampler,
                steps=req.steps,
                cfg_scale=req.cfg_scale,
                is_inpaint=True,
            )

        def cancel(self, engine_id: str, job_id: str | None = None) -> int:
            return 0

    client.app.state.engine_registry.register_image_adapter("comfyui", _StubComfy())

    # 1. Default render with no explicit knobs -> explicit_knobs is empty, booru_tags prompt compiled
    rs.render_slot(
        "comfy-compile",
        "s1",
        RenderRequest(ensure_cast_sheets=False),
    )
    req1 = captured_reqs[-1]
    assert req1.explicit_knobs == set()
    assert "masterpiece" in req1.prompt.lower()
    assert "silver bob hair" in req1.prompt.lower()
    assert "crimson flight jacket" in req1.prompt.lower()
    assert "blonde hair" in req1.negative_prompt.lower()

    # 2. Explicit steps + cfg_scale -> recorded in explicit_knobs
    rs.render_slot(
        "comfy-compile",
        "s1",
        RenderRequest(model="flux1-dev.safetensors", steps=18, cfg_scale=2.0, ensure_cast_sheets=False),
    )
    req2 = captured_reqs[-1]
    assert req2.explicit_knobs == {"steps", "cfg_scale"}
    assert "masterpiece" not in req2.prompt.lower()
    assert "silver bob hair" in req2.prompt.lower()

    # 3. Inpaint forwards auto_align=True and explicit_knobs
    rs.inpaint_slot(
        "comfy-compile",
        "s1",
        InpaintRequest(region="full", auto_align=True, steps=15),
    )
    req3 = captured_reqs[-1]
    assert isinstance(req3, AdapterInpaintRequest)
    assert req3.auto_align is True
    assert req3.explicit_knobs == {"steps"}
    assert req3.explicit_knobs_tracked is True

    # 4. Non-human subject on ComfyUI booru_tags model uses 'solo', not '1girl, solo'
    from panelpress.models import CastMember

    wolf_proj = proj.model_copy(
        update={
            "cast": {
                "fenrir": CastMember(
                    id="fenrir",
                    name="Fenrir",
                    canonical_hair_lock="grey wolf, silver fur",
                    palette_locks=["silver fur"],
                )
            }
        }
    )
    pos_wolf, _ = rs._compile_comfyui_prompts(
        raw_pos="grey wolf howling on cliff",
        raw_neg="worst quality",
        slot=wolf_proj.pages[0].slots["s2"],
        project=wolf_proj,
        model_name="illustrious_xl_v1.safetensors",
        ref_labels=[],
        effective_art_style="",
    )
    assert "solo" in pos_wolf.lower()
    assert "1girl" not in pos_wolf.lower()


def test_drawthings_honors_registry_defaults_when_knobs_untracked_and_asset_kind_lora_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from panelpress.model_manager import annotate_model_catalog_entry
    from panelpress.render_service import _is_multi_ref_moodboard_model

    # qwen_image_2_1_turbo has max_refs=2, supports_multi_ref=False -> NOT a moodboard model
    assert _is_multi_ref_moodboard_model("qwen_image_2.1_turbo_q8p.ckpt") is False
    assert _is_multi_ref_moodboard_model("flux_3_klein_q8p.ckpt") is True

    # asset_kind="lora" prevents checkpoint pattern match
    assert resolve_model_capability("my_illustrious_lineart_lora.safetensors", asset_kind="lora") is None
    assert resolve_model_capability("my_illustrious_lineart_lora.safetensors", asset_kind="checkpoint").id == "illustrious_xl"
    lora_ann = annotate_model_catalog_entry(
        {"file": "my_illustrious_lineart_lora.safetensors", "asset_kind": "lora"}
    )
    assert "min_vram_gb" not in lora_ann or lora_ann.get("lora_format") != "pony_sdxl"

    # RenderService -> DrawThingsGrpcAdapter honors flux_1_dev / flux_1_schnell registry defaults
    # when caller didn't override knobs, while preserving explicit overrides.
    client = _make_client(
        tmp_path,
        monkeypatch,
        engines_yaml=[
            {
                "id": "blueprint-local",
                "name": "Blueprint Local",
                "role": "image",
                "adapter": "blueprint",
                "enabled": True,
            },
            {
                "id": "dt-test",
                "name": "DT Test",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "127.0.0.1:7859",
                "default_model": "flux_1_dev_q8p.ckpt",
                "enabled": True,
            },
        ],
    )
    rs = client.app.state.render_service
    ps = client.app.state.project_store

    proj = ProjectState(
        slug="dt-reg-knobs",
        title="DT Registry Knobs",
        default_image_engine_id="dt-test",
        pages=[
            {
                "page_number": 1,
                "template_id": "turning_point_4panel",
                "slots": {
                    "s1": {
                        "slot_id": "s1",
                        "panel_id": "p1_s1",
                        "chunks": ["Heroine standing on neon bridge", "", "", ""],
                    },
                    "s2": {"slot_id": "s2", "panel_id": "p1_s2"},
                    "s3": {"slot_id": "s3", "panel_id": "p1_s3"},
                    "s4": {"slot_id": "s4", "panel_id": "p1_s4"},
                },
            }
        ],
    )
    ps.save_project(proj)

    captured_gen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        drawthings_client,
        "probe_drawthings",
        lambda *_a, **_kw: EngineProbeResult(
            engine_id="dt-test",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={
                "models": [
                    {"file": "flux_1_dev_q8p.ckpt", "version": "flux1"},
                    {"file": "flux_1_schnell_q8p.ckpt", "version": "flux1"},
                ]
            },
        ),
    )

    def _fake_generate(**kwargs: Any) -> dict[str, Any]:
        out_p = Path(kwargs["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        w, h = int(kwargs["width"]), int(kwargs["height"])
        Image.new("RGB", (w, h), (40, 50, 60)).save(out_p, "PNG")
        captured_gen.append(dict(kwargs))
        return {"width": w, "height": h}

    monkeypatch.setattr(drawthings_client, "generate_on_drawthings", _fake_generate)

    # 1. Default flux_1_dev -> uses registry defaults (Euler A Trailing, steps=28, cfg=1.0, clip=1, shift=3.0)
    rs.render_slot("dt-reg-knobs", "s1", RenderRequest(ensure_cast_sheets=False))
    g1 = captured_gen[-1]
    assert g1["sampler"] == "Euler A Trailing"
    assert g1["steps"] == 28
    assert g1["cfg_scale"] == 1.0
    assert g1["clip_skip"] == 1
    assert g1["shift"] == 3.0

    # 2. Default flux_1_schnell -> uses registry defaults (steps=4, cfg=1.0, Euler A Trailing)
    rs.render_slot(
        "dt-reg-knobs",
        "s1",
        RenderRequest(model="flux_1_schnell_q8p.ckpt", ensure_cast_sheets=False),
    )
    g2 = captured_gen[-1]
    assert g2["sampler"] == "Euler A Trailing"
    assert g2["steps"] == 4
    assert g2["cfg_scale"] == 1.0
    assert g2["clip_skip"] == 1

    # 3. Explicit steps/cfg_scale override -> preserved over registry defaults
    rs.render_slot(
        "dt-reg-knobs",
        "s1",
        RenderRequest(
            model="flux_1_dev_q8p.ckpt",
            steps=20,
            cfg_scale=2.2,
            ensure_cast_sheets=False,
        ),
    )
    g3 = captured_gen[-1]
    assert g3["steps"] == 20
    assert g3["cfg_scale"] == 2.2
    assert g3["sampler"] == "Euler A Trailing"


def test_wave1_anima_loras_and_seven_new_style_recommendations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from panelpress.adapters import drawthings_grpc
    from panelpress.model_manager import recommend_models_for_style

    clear_model_registry_cache()
    reg = get_model_registry()
    for required_id in (
        "anima_turbo_1_0",
        "anima_aesthetic_1_1",
        "animagine_xl_4_0",
        "ccxl_mucha_art_style",
        "papercut_sdxl",
        "pixel_art_xl_v1_1",
        "ghibli_cartoon_art",
    ):
        assert reg.get(required_id) is not None, f"Missing spec {required_id}"

    assert classify_model_family("anima_turbo_1.0_q8p.ckpt", "cosmos2.5_2b") == "anima"
    assert "anima_turbo_1.0_q8p.ckpt" in drawthings_grpc.PACK_MODEL_SPECS["models"]
    for lora_file in (
        "pixel_art_xl_v1.1_lora_f16.ckpt",
        "papercut_sdxl_lora_f16.ckpt",
        "ccxl_mucha_art_style_lora_f16.ckpt",
        "qwen_edit_2509_relight_lora_f16.ckpt",
        "qwen_edit_2509_multiple_angles_lora_f16.ckpt",
    ):
        assert lora_file in drawthings_grpc.PACK_MODEL_SPECS["loras"]

    ovr = drawthings_grpc.build_auto_metadata_override(
        model="anima_turbo_1.0_q8p.ckpt",
        loras=[{"file": "ccxl_mucha_art_style_lora_f16.ckpt", "weight": 0.85}],
        inventory={"models": [], "loras": []},
    )
    assert ovr is not None and len(ovr) > 10

    knobs = drawthings_client.normalize_drawthings_knobs(model="anima_turbo_1.0_q8p.ckpt")
    assert knobs["sampler"] == "Euler A Trailing"
    assert knobs["steps"] == 10
    assert knobs["cfg_scale"] == 1.0
    assert knobs["clip_skip"] == 1
    assert knobs["shift"] == 3.0
    assert knobs["resolution_dependent_shift"] is False

    new_styles = (
        "ligne_claire_euro",
        "ukiyoe_woodblock",
        "retro_ova_anime",
        "risograph_zine",
        "vintage_pulp_halftone",
        "gouache_impasto_epic",
        "sumie_brush_scroll",
    )
    for sid in new_styles:
        recs = recommend_models(genre=sid, include_uninstalled=True, limit=5)
        assert recs and recs[0].genre_score >= 90, f"Weak recs for {sid}: {recs}"

    # Top recommendation for Ligne Claire should include flux_3_klein or animagine_xl_4_0
    lc_ids = {r.spec_id for r in recommend_models(genre="ligne_claire_euro", include_uninstalled=True, limit=3)}
    assert "flux_3_klein" in lc_ids or "animagine_xl_4_0" in lc_ids

    # API ?style_preset= alias on GET /api/engines/{id}/models + recommend_models_for_style
    client = _make_client(
        tmp_path,
        monkeypatch,
        engines_yaml=[
            {
                "id": "dt-styles",
                "name": "DT Styles",
                "role": "image",
                "adapter": "draw_things_grpc",
                "endpoint": "127.0.0.1:7859",
                "default_model": "flux_3_klein_q8p.ckpt",
                "enabled": True,
            }
        ],
    )
    registry = client.app.state.engine_registry
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _eng: EngineProbeResult(
            engine_id="dt-styles",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={
                "models": [
                    {"file": "flux_3_klein_q8p.ckpt", "version": "flux3_5b"},
                    {"file": "anima_turbo_1.0_q8p.ckpt", "version": "cosmos2.5_2b"},
                ]
            },
        ),
    )
    eng = client.app.state.config_manager.get_engine("dt-styles")
    ranked = recommend_models_for_style(eng, "ligne_claire", registry=registry, limit=2)
    assert ranked and ranked[0]["spec_id"] == "flux_3_klein"

    resp = client.get(
        "/api/engines/dt-styles/models?include_catalog=false&style_preset=ligne_claire_euro"
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert any(m["file"] == "flux_3_klein_q8p.ckpt" for m in body["models"])



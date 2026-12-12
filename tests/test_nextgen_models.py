"""Tests for 2026 next-gen image model support across catalog, knobs, prompts, gRPC, and auto-companions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from panelpress import charsheet_kit, model_manager
from panelpress.adapters import drawthings_client, drawthings_grpc
from panelpress.adapters.base import EngineProbeResult
from panelpress.adapters.registry import EngineRegistry
from panelpress.approval_gate import expected_model_footprint_gb
from panelpress.config import ConfigManager
from panelpress.models import EngineConfig, EngineModelDownloadRequest
from panelpress.sse import SSEBus


def test_catalog_ranking_and_reference_flags_include_2026_models(monkeypatch) -> None:
    fake_models = [
        {
            "file": "flux_3_klein_q8p.ckpt",
            "name": "FLUX.3 [klein] 5.6B",
            "version": "flux3_5b",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_4b_instruct_i8x.ckpt",
        },
        {
            "file": "ideogram_4.6_dev_q8p.ckpt",
            "name": "Ideogram 4.6 [dev]",
            "version": "ideogram_4.6",
            "modifier": "kontext",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_8b_instruct_q8p.ckpt",
        },
        {
            "file": "krea_2_turbo_q8p.ckpt",
            "name": "Krea 2 Turbo",
            "version": "krea_2",
            "modifier": "none",
            "autoencoder": "qwen_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_4b_q8p.ckpt",
            "stage_models": ["krea_2_turbo_q8p.ckpt"],
        },
        {
            "file": "flux_2_klein_9b_kv_q8p.ckpt",
            "name": "FLUX.2 [klein] 9B KV",
            "version": "flux2_9b",
            "modifier": "kontext_kv",
            "autoencoder": "flux_2_vae_f16.ckpt",
            "text_encoder": "qwen_3_8b_q8p.ckpt",
        },
        {
            "file": "minimax_h3_image_q8p.ckpt",
            "name": "MiniMax H3 Image",
            "version": "minimax_h3_image",
            "modifier": "kontext",
            "autoencoder": "minimax_h3_image_vae_f16.ckpt",
            "text_encoder": "qwen_3_vl_32b_50_i8x.ckpt",
        },
        {
            "file": "qwen_image_2.1_q8p.ckpt",
            "name": "Qwen Image 2.1",
            "version": "qwen_image_2.1",
            "modifier": "kontext",
        },
        {
            "file": "ernie_image_turbo_f16.ckpt",
            "name": "ERNIE Image Turbo 1.0",
            "version": "ernie_image",
        },
        {
            "file": "flux_1_kontext_dev_q8p.ckpt",
            "name": "FLUX.1 Kontext [dev]",
            "version": "flux1",
            "modifier": "kontext",
        },
    ]
    normed = [
        model_manager._normalize_catalog_entry(m, asset_kind="checkpoint")
        for m in fake_models
    ]
    norm_list = [m for m in normed if m is not None]
    monkeypatch.setattr(model_manager, "fetch_drawthings_catalog", lambda refresh=False: list(norm_list))
    monkeypatch.setattr(model_manager, "fetch_drawthings_lora_catalog", lambda force_refresh=False: [])

    eng = EngineConfig(
        id="mac-dt",
        name="Mac DT",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
    )
    registry = EngineRegistry()
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="mac-dt",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            models=["qwen_image_2.1_turbo_q8p.ckpt"],
            inventory={"models": [], "loras": []},
        ),
    )

    out = model_manager.list_engine_models(eng, registry=registry, include_catalog=True)
    by_file = {m["file"]: m for m in out["models"]}

    for fname in (
        "flux_3_klein_q8p.ckpt",
        "ideogram_4.6_dev_q8p.ckpt",
        "qwen_image_2.1_q8p.ckpt",
        "krea_2_turbo_q8p.ckpt",
        "flux_2_klein_9b_kv_q8p.ckpt",
        "ernie_image_turbo_f16.ckpt",
        "minimax_h3_image_q8p.ckpt",
    ):
        assert by_file[fname]["tier"] == "recommended", fname
        assert by_file[fname]["rank_score"] < by_file["flux_1_kontext_dev_q8p.ckpt"]["rank_score"]

    for ref_fname in (
        "flux_3_klein_q8p.ckpt",
        "ideogram_4.6_dev_q8p.ckpt",
        "flux_2_klein_9b_kv_q8p.ckpt",
        "minimax_h3_image_q8p.ckpt",
        "qwen_image_2.1_q8p.ckpt",
    ):
        assert by_file[ref_fname]["supports_reference"] is True, ref_fname

    assert by_file["krea_2_turbo_q8p.ckpt"]["supports_reference"] is False
    assert "krea_2_turbo_q8p.ckpt" not in by_file["krea_2_turbo_q8p.ckpt"]["companion_files"]


def test_nextgen_knob_guards_across_2026_architectures() -> None:
    f3 = drawthings_client.normalize_drawthings_knobs(
        model="flux_3_klein_q8p.ckpt",
        sampler="DPM++ 2M AYS",
        steps=28,
        cfg_scale=7.0,
        shift=1.0,
    )
    assert f3["is_flux3_klein"] is True
    assert f3["sampler"] == "DDIM Trailing"
    assert f3["steps"] == 16
    assert f3["cfg_scale"] == 1.0
    assert f3["shift"] == 16.0
    assert f3["resolution_dependent_shift"] is False

    f3_base = drawthings_client.normalize_drawthings_knobs(model="flux_3_klein_base_q8p.ckpt")
    assert f3_base["steps"] == 40
    assert f3_base["cfg_scale"] == 4.0
    assert f3_base["shift"] == 16.0

    id46 = drawthings_client.normalize_drawthings_knobs(
        model="ideogram_4.6_dev_q8p.ckpt",
        sampler="DPM++ 2M Karras",
        steps=30,
        cfg_scale=5.0,
        shift=1.0,
    )
    assert id46["is_ideogram46"] is True
    assert id46["sampler"] == "DDIM Trailing"
    assert id46["steps"] == 12
    assert id46["cfg_scale"] == 1.0
    assert id46["shift"] == 3.85
    assert id46["resolution_dependent_shift"] is False

    id4_inst = drawthings_client.normalize_drawthings_knobs(model="ideogram_4_instant_q8p.ckpt")
    assert id4_inst["steps"] == 8
    assert id4_inst["cfg_scale"] == 1.0

    kr = drawthings_client.normalize_drawthings_knobs(model="krea_2_turbo_q8p.ckpt", steps=28, cfg_scale=5.5)
    assert kr["is_krea2"] is True
    assert kr["sampler"] == "Euler A Trailing"
    assert kr["steps"] == 8
    assert kr["cfg_scale"] == 1.0
    assert kr["resolution_dependent_shift"] is True

    f2k = drawthings_client.normalize_drawthings_knobs(model="flux_2_klein_9b_kv_q8p.ckpt", steps=24)
    assert f2k["is_flux2_klein"] is True
    assert f2k["sampler"] == "Euler A Trailing"
    assert f2k["steps"] == 4
    assert f2k["cfg_scale"] == 1.0

    mm = drawthings_client.normalize_drawthings_knobs(model="minimax_h3_image_q8p.ckpt", steps=20, cfg_scale=4.0)
    assert mm["is_minimax_h3"] is True
    assert mm["sampler"] == "DDIM Trailing"
    assert mm["steps"] == 6
    assert mm["cfg_scale"] == 1.0
    assert mm["resolution_dependent_shift"] is False

    er = drawthings_client.normalize_drawthings_knobs(model="ernie_image_turbo_f16.ckpt", steps=24)
    assert er["is_ernie_image"] is True
    assert er["steps"] == 8
    assert er["cfg_scale"] == 1.0

    hd = drawthings_client.normalize_drawthings_knobs(model="hidream_i1_fast_f16.ckpt")
    assert hd["is_hidream"] is True
    assert hd["steps"] == 16
    assert hd["cfg_scale"] == 1.0

    q21_full = drawthings_client.normalize_drawthings_knobs(model="qwen_image_2.1_q8p.ckpt")
    assert q21_full["sampler"] == "DDIM Trailing"
    assert q21_full["steps"] == 40
    assert q21_full["cfg_scale"] == 1.0
    assert q21_full["shift"] == 1.0
    assert q21_full["resolution_dependent_shift"] is True

    # Explicit CFG override on non-turbo Qwen 2.1 must still pass through un-clamped
    q21_explicit = drawthings_client.normalize_drawthings_knobs(
        model="qwen_image_2.1_q8p.ckpt", steps=26, cfg_scale=4.5
    )
    assert q21_explicit["steps"] == 26
    assert q21_explicit["cfg_scale"] == 4.5


def test_compile_prompts_and_grpc_moodboard_routing(tmp_path: Path, monkeypatch) -> None:
    preset = {
        "id": "kira",
        "name": "Kira",
        "chunk1_identity": "magenta hair, jaw cybernetics",
        "chunk2_wardrobe": "long dark trenchcoat",
    }

    pos_f3, neg_f3 = drawthings_client.compile_drawthings_prompt(
        positive="Kira and Deck standing in neon rain under SIGNAL BURN neon sign",
        model_name="flux_3_klein_q8p.ckpt",
        cast=[preset],
        has_references=True,
        reference_labels=["Kira", "Deck"],
        art_style="hyperrealistic cyberpunk 35mm anamorphic film still, not anime",
    )
    assert "moodboard reference 1 (Kira)" in pos_f3
    assert "composite reference plate" not in pos_f3.lower()
    assert "hyperrealistic 35mm cinematic film frame" in pos_f3
    assert "masterpiece" not in pos_f3.lower()
    assert "anime, cel shaded" in neg_f3

    pos_id46, _ = drawthings_client.compile_drawthings_prompt(
        positive="Marco and Ines leaning on convertible under VICE CITY neon sign",
        model_name="ideogram_4.6_dev_q8p.ckpt",
        has_references=True,
        reference_labels=["Marco", "Ines"],
        art_style="GTA 6 Vice City Rockstar key art aesthetic, glossy semi-photorealistic painted realism",
    )
    assert "image 1 shows Marco, image 2 shows Ines" in pos_id46
    assert "glossy cinematic key-art comic panel" in pos_id46

    pos_mm, _ = drawthings_client.compile_drawthings_prompt(
        positive="Two-shot confrontation",
        model_name="minimax_h3_image_q8p.ckpt",
        has_references=True,
        reference_labels=["Marco", "Ines"],
        art_style="hyperrealistic 35mm film still",
    )
    assert "<Picture 1> shows Marco, <Picture 2> shows Ines" in pos_mm

    pos_krea, _ = drawthings_client.compile_drawthings_prompt(
        positive="Golden-hour Vice City palm boulevard",
        model_name="krea_2_turbo_q8p.ckpt",
        art_style="GTA 6 Vice City Rockstar key art aesthetic",
    )
    assert "masterpiece" not in pos_krea.lower()
    assert "1girl" not in pos_krea.lower()

    # gRPC auto metadata override + moodboard tensor list vs composite plate
    ovr = drawthings_grpc.build_auto_metadata_override(model="flux_3_klein_q8p.ckpt")
    assert ovr is not None
    assert b"flux3_5b" in ovr

    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    Image.new("RGB", (512, 768), (240, 200, 180)).save(ref1)
    Image.new("RGB", (512, 768), (180, 220, 240)).save(ref2)

    captured_hints: list[Any] = []

    class _StopAfterCapture(RuntimeError):
        pass

    monkeypatch.setattr(
        drawthings_grpc,
        "discover_drawthings_grpc_endpoint",
        lambda *_a, **_kw: {
            "host": "127.0.0.1",
            "port": 7859,
            "transport": "plain",
            "url": "grpc://127.0.0.1:7859",
            "model": "flux_3_klein_q8p.ckpt",
            "inventory": {
                "models": [
                    {"file": "flux_3_klein_q8p.ckpt", "version": "flux3_5b", "modifier": "kontext"},
                    {"file": "qwen_image_2.1_turbo_q8p.ckpt", "version": "qwen_image_2.1", "modifier": "kontext"},
                ],
                "loras": [],
                "control_nets": [],
                "files": ["flux_3_klein_q8p.ckpt", "qwen_image_2.1_turbo_q8p.ckpt"],
            },
        },
    )

    def _fake_encode_req(**kwargs):
        captured_hints.append(kwargs.get("hints"))
        raise _StopAfterCapture("captured")

    monkeypatch.setattr(drawthings_grpc, "encode_image_generation_request", _fake_encode_req)

    try:
        drawthings_grpc.generate_on_drawthings_grpc(
            prompt="Two characters in alley",
            model="flux_3_klein_q8p.ckpt",
            width=512,
            height=512,
            steps=16,
            cfg_scale=1.0,
            sampler="DDIM Trailing",
            shift=16.0,
            reference_images=[ref1, ref2],
            out_path=tmp_path / "f3_out.png",
        )
    except _StopAfterCapture:
        pass
    f3_hints = captured_hints[-1]
    assert f3_hints[0][0] == "shuffle"
    assert len(f3_hints[0][1]) == 2  # separate native moodboard tensors

    try:
        drawthings_grpc.generate_on_drawthings_grpc(
            prompt="Two characters in alley",
            model="qwen_image_2.1_turbo_q8p.ckpt",
            width=512,
            height=512,
            steps=8,
            cfg_scale=1.0,
            sampler="DDIM Trailing",
            shift=6.5,
            reference_images=[ref1, ref2],
            out_path=tmp_path / "qw_out.png",
        )
    except _StopAfterCapture:
        pass
    qw_hints = captured_hints[-1]
    assert qw_hints[0][0] == "shuffle"
    assert len(qw_hints[0][1]) == 1  # single composite reference plate


def test_footprint_charsheet_and_auto_companion_download(tmp_path: Path, monkeypatch) -> None:
    assert expected_model_footprint_gb("flux_3_klein_q8p.ckpt") >= 10.0
    assert expected_model_footprint_gb("krea_2_turbo_q8p.ckpt") >= 14.0
    assert expected_model_footprint_gb("minimax_h3_image_q8p.ckpt") >= 24.0

    id46_caps = charsheet_kit.classify_charsheet_model("ideogram_4.6_dev_q8p.ckpt", "draw_things_grpc")
    assert id46_caps["supports_reference"] is True
    assert id46_caps["sufficiency"] == "recommended"

    cfg_path = tmp_path / "studio.yaml"
    cm = ConfigManager(cfg_path)
    eng = EngineConfig(
        id="dt-comp",
        name="DT Comp",
        role="image",
        adapter="draw_things_grpc",
        enabled=True,
        endpoint="127.0.0.1:7859",
    )
    cm.upsert_engine(eng)
    registry = EngineRegistry(approval_state_path=tmp_path / "gate.json")
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="dt-comp",
            adapter="draw_things_grpc",
            status="online",
            online=True,
            inventory={"files": ["flux_2_vae_f16.ckpt"], "models": []},
        ),
    )

    fake_cat = [
        {
            "file": "flux_3_klein_q8p.ckpt",
            "name": "FLUX.3 [klein] 5.6B",
            "asset_kind": "checkpoint",
            "download_url": "https://static.libnnc.org/flux_3_klein_q8p.ckpt",
            "companion_files": ["flux_2_vae_f16.ckpt", "qwen_3_vl_4b_instruct_i8x.ckpt"],
        }
    ]
    monkeypatch.setattr(model_manager, "fetch_drawthings_catalog", lambda refresh=False: fake_cat)
    monkeypatch.setattr(model_manager, "fetch_drawthings_lora_catalog", lambda force_refresh=False: [])

    downloaded: list[str] = []
    uploaded: list[str] = []

    def _fake_stream(url: str, dest: Path, **_kw):
        downloaded.append(dest.name)
        dest.write_bytes(b"ckpt-data")
        return ("a" * 64, 9)

    def _fake_upload(local_path: Path | str, **kw):
        fname = str(kw.get("remote_filename") or Path(local_path).name)
        uploaded.append(fname)
        return {"ok": True, "verified": True, "filename": fname, "bytes": 9}

    monkeypatch.setattr(model_manager, "_stream_download_to_path", _fake_stream)
    monkeypatch.setattr(model_manager, "upload_file_to_drawthings_grpc", _fake_upload)
    monkeypatch.setattr(
        model_manager,
        "discover_drawthings_grpc_endpoint",
        lambda *_a, **_kw: {"host": "127.0.0.1", "port": 7859, "transport": "plain"},
    )
    monkeypatch.setattr(
        model_manager,
        "files_exist_on_drawthings_grpc",
        lambda _h, _p, files, **_kw: {f: f == "flux_2_vae_f16.ckpt" for f in files},
    )

    res = model_manager.download_engine_model(
        eng,
        EngineModelDownloadRequest(model="flux_3_klein_q8p.ckpt", include_companions=True),
        config_manager=cm,
        registry=registry,
        sse_bus=SSEBus(),
    )
    assert res["ok"] is True
    # flux_2_vae_f16.ckpt was already present in inventory; only missing companion + main checkpoint uploaded
    assert downloaded == ["qwen_3_vl_4b_instruct_i8x.ckpt", "flux_3_klein_q8p.ckpt"]
    assert uploaded == ["qwen_3_vl_4b_instruct_i8x.ckpt", "flux_3_klein_q8p.ckpt"]
    assert res["companions_installed"] == ["qwen_3_vl_4b_instruct_i8x.ckpt"]


def test_resolve_download_staging_dir_prefers_env_and_projects_dir(
    tmp_path: Path, monkeypatch
) -> None:
    cfg_path = tmp_path / "studio.yaml"
    cfg_path.write_text(
        f"server:\n  projects_dir: {tmp_path / 'proj_root'}\nengines: []\n",
        encoding="utf-8",
    )
    cm = ConfigManager(
        config_path=cfg_path,
        local_config_path=tmp_path / "studio.local.yaml",
    )

    monkeypatch.delenv("PANELPRESS_TMP_DIR", raising=False)
    resolved_default = model_manager._resolve_download_staging_dir(cm)
    assert resolved_default == (tmp_path / "proj_root" / ".tmp").resolve()
    assert resolved_default.is_dir()

    custom_tmp = tmp_path / "custom_staging"
    monkeypatch.setenv("PANELPRESS_TMP_DIR", str(custom_tmp))
    resolved_env = model_manager._resolve_download_staging_dir(cm)
    assert resolved_env == custom_tmp.resolve()
    assert resolved_env.is_dir()

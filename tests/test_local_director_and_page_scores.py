"""Tests for Round 3: Fast Local/NPU Writers' Room mode & Per-Page Dynamic Musical Scores."""

from __future__ import annotations

import io
import json
import math
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from panelpress.adapters.mlx_local import _format_messages_as_prompt
from panelpress.adapters.writer import LMStudioAdapter, OllamaAdapter
from panelpress.app import create_app
from panelpress.audio_service import (
    _render_music_track_equal_power,
    build_playback_script,
    export_audio_drama_mix,
)
from panelpress.mcp_server import MCP_TOOLS
from panelpress.models import Balloon, Caption, EngineConfig, Page, ProjectState, Slot
from panelpress.score_synth import resolve_page_music_theme
from panelpress.writers_room import (
    LOCAL_WRITER_ADAPTERS,
    build_writers_room_chat_kwargs,
    is_local_writer_engine,
    rewrite_project_dialogue_with_llm,
)


def _tone_wav_bytes(freq_hz: float, duration_sec: float, sr: int = 24000, amp: float = 0.25) -> bytes:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Speech-like syllable modulation so crest factor matches human voice (~10 dB)
    syllable_env = 0.5 * (1.0 + np.sin(2.0 * math.pi * 3.5 * t)) ** 1.6
    sig = amp * syllable_env * (
        0.70 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.30 * np.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
    )
    pcm = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Fast Local/NPU Writers' Room Mode & Thinking-Token Capping
# ---------------------------------------------------------------------------


def test_build_writers_room_chat_kwargs_caps_all_local_adapters_and_not_cloud() -> None:
    for adapter_name in sorted(LOCAL_WRITER_ADAPTERS):
        eng = EngineConfig(
            id=f"local-{adapter_name}",
            name=f"Local {adapter_name}",
            role="both" if adapter_name == "tiiny_ai" else "writer",
            adapter=adapter_name,  # type: ignore[arg-type]
            endpoint="http://127.0.0.1:1234" if adapter_name != "mlx_local" else "local://mlx",
        )
        assert is_local_writer_engine(eng) is True
        std_kw = build_writers_room_chat_kwargs(eng, fast_local=False, pass_kind="dialogue")
        fast_kw = build_writers_room_chat_kwargs(eng, fast_local=True, pass_kind="dialogue")
        spine_kw = build_writers_room_chat_kwargs(eng, fast_local=True, pass_kind="spine")
        assert std_kw["enable_thinking"] is False
        assert fast_kw["enable_thinking"] is False
        assert fast_kw["max_tokens"] <= 2048
        assert spine_kw["max_tokens"] <= 2560
        assert fast_kw["timeout"] <= 180.0

    cloud_eng = EngineConfig(
        id="openrouter-cloud",
        name="OpenRouter",
        role="writer",
        adapter="openrouter",
        endpoint="https://openrouter.ai/api/v1",
    )
    assert is_local_writer_engine(cloud_eng) is False
    cloud_kw = build_writers_room_chat_kwargs(cloud_eng, fast_local=True, pass_kind="dialogue")
    assert "enable_thinking" not in cloud_kw
    assert cloud_kw["max_tokens"] == 6144


def test_lmstudio_and_ollama_and_mlx_thinking_cap_and_400_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # LM Studio: sends chat_template_kwargs={"enable_thinking": False} and falls back on HTTP 400
    lm_payloads: list[dict[str, Any]] = []

    class _FakeHttpResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeHttpResp:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    def _lm_urlopen(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        lm_payloads.append(parsed)
        if len(lm_payloads) == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"unknown field chat_template_kwargs"}'),
            )
        return _FakeHttpResp({"model": "test-lm", "choices": [{"message": {"content": '{"ok": true}'}}]})

    lm_adapter = LMStudioAdapter()
    monkeypatch.setattr(
        lm_adapter,
        "_discover_for_engine",
        lambda _eng, timeout=1.5: {
            "up": True,
            "url": "http://127.0.0.1:1234",
            "models": ["test-lm"],
            "loaded_models": ["test-lm"],
            "vlm_models": [],
            "loaded_instance_ids": {},
        },
    )
    monkeypatch.setattr("panelpress.adapters.writer.ensure_lmstudio_model_loaded", lambda *_a, **_kw: True)
    monkeypatch.setattr(urllib.request, "urlopen", _lm_urlopen)

    lm_eng = EngineConfig(
        id="test-lm",
        name="Test LM Studio",
        role="writer",
        adapter="lm_studio",
        endpoint="http://127.0.0.1:1234",
        default_model="test-lm",
    )
    res_lm = lm_adapter.chat(lm_eng, [{"role": "user", "content": "hi"}], enable_thinking=False)
    assert res_lm["content"] == '{"ok": true}'
    assert lm_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in lm_payloads[1]

    # Ollama: sends think=False and falls back cleanly on HTTP 400
    ol_payloads: list[dict[str, Any]] = []

    def _ol_urlopen(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        ol_payloads.append(parsed)
        if len(ol_payloads) == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"invalid field think"}'),
            )
        return _FakeHttpResp({"model": "qwen3:8b", "message": {"content": '{"ok": true}'}})

    ol_adapter = OllamaAdapter()
    monkeypatch.setattr(
        ol_adapter,
        "probe",
        lambda _eng: type(
            "P",
            (),
            {"online": True, "models": ["qwen3:8b"], "error": None},
        )(),
    )
    monkeypatch.setattr(urllib.request, "urlopen", _ol_urlopen)
    ol_eng = EngineConfig(
        id="test-ol",
        name="Test Ollama",
        role="writer",
        adapter="ollama",
        endpoint="http://127.0.0.1:11434",
        default_model="qwen3:8b",
    )
    res_ol = ol_adapter.chat(ol_eng, [{"role": "user", "content": "hi"}], enable_thinking=False)
    assert res_ol["content"] == '{"ok": true}'
    assert ol_payloads[0]["think"] is False
    assert "think" not in ol_payloads[1]

    # MLX prompt formatter: forwards enable_thinking=False when supported, falls back on TypeError
    seen_mlx_kw: list[dict[str, Any]] = []

    class _TokSupports:
        def apply_chat_template(self, msgs: Any, **kw: Any) -> str:  # noqa: ARG002
            seen_mlx_kw.append(kw)
            return "PROMPT_WITH_NO_THINK"

    class _TokLegacy:
        def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True) -> str:  # noqa: ARG002
            return "LEGACY_PROMPT"

    assert _format_messages_as_prompt([{"role": "user", "content": "hi"}], _TokSupports(), enable_thinking=False) == "PROMPT_WITH_NO_THINK"
    assert seen_mlx_kw[0]["enable_thinking"] is False
    assert _format_messages_as_prompt([{"role": "user", "content": "hi"}], _TokLegacy(), enable_thinking=False) == "LEGACY_PROMPT"


def test_fast_local_writers_room_caps_editor_passes_and_sends_enable_thinking_false(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    app.state.config_manager.upsert_engine(
        EngineConfig(
            id="npu-writer",
            name="Mock NPU Writer",
            role="both",
            adapter="tiiny_ai",
            enabled=True,
            endpoint="http://127.0.0.1:19999",
            default_model="Qwen4-35B",
        )
    )
    chat_calls: list[dict[str, Any]] = []

    class _FakeTiinyWriter:
        adapter_type = "tiiny_ai"

        def probe(self, engine: EngineConfig) -> Any:
            return type("P", (), {"engine_id": engine.id, "online": True, "status": "online"})()

        def chat(self, engine: EngineConfig, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            chat_calls.append({"engine_id": engine.id, **kwargs})
            sys_txt = str(messages[0]["content"]).upper()
            if "PASS 1" in sys_txt:
                body = {
                    "premise": "A courier recovers a stolen cipher before midnight.",
                    "concrete_stakes": "The dockside locks will flood three neighborhoods.",
                    "human_conflict": "Old partners now on opposite sides of the levee.",
                    "protagonist_goal": "Unlock the storm gate.",
                    "protagonist_flaw": "Refuses to ask for backup.",
                    "antagonist_logic": "Wants the port toll contract.",
                    "antagonist_plan": "Hold the brass valve key until dawn.",
                    "irreversible_turn": "The surge alarm trips early.",
                    "climax_mechanism": "Uses the spare pin from page 1.",
                    "ending_resonance": "Gate holds as dawn breaks.",
                    "setup_payoff_chain": [],
                }
            elif "PASS 2" in sys_txt:
                body = {
                    "pages": [
                        {
                            "page_number": 1,
                            "scene_location": "Pier 4",
                            "entering_from": "Opening storm",
                            "page_goal": "Show the missing valve key.",
                            "conflict_turn": "Antagonist blocks the ramp.",
                            "exiting_to": "Into the pump room.",
                            "slot_beats": {"s1": {"silent": False, "must_convey": "Key missing"}},
                        },
                        {
                            "page_number": 2,
                            "scene_location": "Pump Room",
                            "entering_from": "From Pier 4",
                            "page_goal": "Force the gate open.",
                            "conflict_turn": "Key snaps.",
                            "exiting_to": "Dawn over the harbor.",
                            "slot_beats": {"s1": {"silent": False, "must_convey": "Gate opens"}},
                        },
                    ]
                }
            elif "COLD-READER" in sys_txt:
                body = {
                    "cold_reader_summary": "A courier fights to open a flood gate before dawn.",
                    "clarity_score": 65,
                    "naturalness_score": 65,
                    "scores": {
                        "clarity_and_stakes": 13,
                        "causal_continuity": 13,
                        "character_motivation": 13,
                        "dialogue_naturalness": 13,
                        "setup_and_payoff": 13,
                    },
                    "confusions": ["Clarify the spare pin."],
                    "naturalness_issues": ["Trim stiff phrasing."],
                    "panel_defects": [{"page_number": 1, "slot_id": "s1", "category": "dialogue", "issue": "stiff", "concrete_fix": "tighten"}],
                    "verdict": "Needs one quick polish pass.",
                }
            else:
                body = {
                    "page_number": 1,
                    "dynamic_gutter_crossing": True,
                    "slots": {
                        "s1": {
                            "balloons": [
                                {"speaker": "Mina", "text": "Three barges already turned back -- hand over the valve key.", "style": "speech"}
                            ],
                            "captions": [],
                        }
                    },
                }
            return {"model": "Qwen4-35B", "content": json.dumps(body)}

    app.state.engine_registry.register_writer_adapter("tiiny_ai", _FakeTiinyWriter())
    proj = ProjectState(
        slug="fast-npu-test",
        title="Floodgate",
        default_writer_engine_id="npu-writer",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                scene_header="PIER 4",
                slots={"s1": Slot(slot_id="s1", panel_id="p1_s1", balloons=[Balloon(speaker="Mina", text="Too late, Mina! Enjoy the dark!")])},
            ),
            Page(
                page_number=2,
                template_id="full_bleed_splash_1panel",
                scene_header="PUMP ROOM",
                slots={"s1": Slot(slot_id="s1", panel_id="p2_s1", balloons=[Balloon(speaker="Mina", text="Gate holds now.")])},
            ),
        ],
    )
    app.state.project_store.save_project(proj)

    client = TestClient(app)
    resp = client.post(
        "/api/projects/fast-npu-test/writers-room/rewrite",
        json={
            "engine_id": "npu-writer",
            "pipeline_mode": "full_4pass",
            "run_cold_reader": True,
            "max_editor_passes": 3,
            "fast_local": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["fast_local"] is True
    # fast_local caps Pass 4 editor passes to 1 even when max_editor_passes=3 was requested
    assert data["editor_passes_run"] <= 1
    assert len(chat_calls) >= 4
    assert all(c.get("enable_thinking") is False for c in chat_calls)
    assert all(c.get("max_tokens", 9999) <= 2560 for c in chat_calls)

    # Also verify direct function behavior when fast_local=True
    p_direct = proj.model_copy(deep=True)
    calls_direct = 0

    def _mock_llm(sys_p: str, usr_p: str) -> str:  # noqa: ARG001
        nonlocal calls_direct
        calls_direct += 1
        return json.dumps(
            {
                "pages": [
                    {
                        "page_number": 1,
                        "slots": {"s1": {"balloons": [{"speaker": "Mina", "text": "Not the gate, Mina -- the whole pier!"}]}},
                    },
                    {
                        "page_number": 2,
                        "slots": {"s1": {"balloons": [{"speaker": "Mina", "text": "Hold the line."}]}},
                    },
                ]
            }
        )

    rw_direct = rewrite_project_dialogue_with_llm(
        p_direct,
        llm_call=_mock_llm,
        max_editor_passes=3,
        pipeline_mode="standard",
        fast_local=True,
    )
    assert rw_direct["fast_local"] is True
    assert rw_direct["editor_passes_run"] == 1


def test_mcp_tool_schemas_expose_fast_local_and_page_music_theme() -> None:
    tools_by_name = {t["name"]: t for t in MCP_TOOLS}
    wr_props = tools_by_name["rewrite_dialogue_writers_room"]["inputSchema"]["properties"]
    assert "fast_local" in wr_props
    assert "max_editor_passes" in wr_props
    page_props = tools_by_name["update_page_slots"]["inputSchema"]["properties"]
    assert "music_theme" in page_props


# ---------------------------------------------------------------------------
# 2. Per-Page Dynamic Musical Score Transitions & Equal-Power Crossfade
# ---------------------------------------------------------------------------


def test_resolve_page_music_theme_precedence_and_dramatic_arc() -> None:
    # 1. Explicit page override always wins
    assert (
        resolve_page_music_theme(
            base_theme="noir_detective",
            page_music_theme="edo_shamisen",
            explicit_theme="cyber_synthwave",
            dynamic_page_scores=True,
            interior_index=2,
            total_interior_pages=4,
        )
        == "edo_shamisen"
    )
    # 2. Explicit request override locks non-overridden pages
    assert (
        resolve_page_music_theme(
            base_theme="noir_detective",
            explicit_theme="art_deco_jazz",
            dynamic_page_scores=True,
            interior_index=2,
            total_interior_pages=4,
        )
        == "art_deco_jazz"
    )
    # 3. Automatic 4-act dramatic arc across 4 interior pages
    arc = [
        resolve_page_music_theme(
            base_theme="noir_detective",
            dynamic_page_scores=True,
            interior_index=i,
            total_interior_pages=4,
        )
        for i in range(4)
    ]
    assert arc == ["noir_detective", "tense_thriller", "shonen_heroic", "quiet_melancholy"]
    # 4. dynamic_page_scores=False keeps base theme uniformly
    flat = [
        resolve_page_music_theme(
            base_theme="noir_detective",
            dynamic_page_scores=False,
            interior_index=i,
            total_interior_pages=4,
        )
        for i in range(4)
    ]
    assert flat == ["noir_detective"] * 4


def test_page_music_theme_rest_persistence_and_clear(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    r_create = client.post(
        "/api/projects",
        json={"slug": "score-pages", "title": "Score Pages", "page_count": 3},
    )
    assert r_create.status_code == 201

    r_patch = client.patch(
        "/api/projects/score-pages/pages/2",
        json={"music_theme": "tense_thriller"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["page"]["music_theme"] == "tense_thriller"

    # Passing "auto" clears per-page override cleanly back to None
    r_clear = client.patch(
        "/api/projects/score-pages/pages/2",
        json={"music_theme": "auto"},
    )
    assert r_clear.status_code == 200
    assert r_clear.json()["page"]["music_theme"] is None


def test_equal_power_crossfade_preserves_energy_without_clicks() -> None:
    sr = 24000
    # Two orthogonal constant-RMS waveforms (220 Hz and 330 Hz) so uncorrelated crossfade energy stays smooth
    n_wave = sr * 4
    t = np.arange(n_wave, dtype=np.float64) / float(sr)
    w_a = 0.2 * np.sin(2.0 * math.pi * 220.0 * t)
    w_b = 0.2 * np.sin(2.0 * math.pi * 330.0 * t)
    cache = {"a": (w_a, w_a), "b": (w_b, w_b)}

    boundary = sr * 3
    total = sr * 6
    mus_l, mus_r, transitions = _render_music_track_equal_power(
        [(0, boundary, "a"), (boundary, total, "b")],
        total,
        sr,
        music_gain=1.0,
        crossfade_sec=1.2,
        load_stereo=lambda u: cache[u],
        music_wave_cache=cache,
    )
    assert transitions == 1
    assert mus_l.size == total
    assert mus_r.size == total

    # At boundary midpoint: cos(pi/4)^2 + sin(pi/4)^2 == 1.0 -> RMS matches steady-state (~0.1414)
    steady_rms = float(np.sqrt(np.mean(mus_l[sr : 2 * sr] ** 2)))
    xf_mid_rms = float(np.sqrt(np.mean(mus_l[boundary - 1200 : boundary + 1200] ** 2)))
    assert abs(xf_mid_rms - steady_rms) / steady_rms < 0.08

    # No step click anywhere across the 1.2s crossfade window
    max_step = float(np.max(np.abs(np.diff(mus_l[boundary - sr : boundary + sr]))))
    assert max_step < 0.04


def test_dynamic_page_scores_crossfade_and_loudness_bounds(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    proj = ProjectState(
        slug="dynamic-arc-issue",
        title="Midnight Ledger",
        style_preset="graphic_noir_chiaroscuro",
        pages=[
            Page(
                page_number=1,
                template_id="front_cover_hero",
                scene_header="COVER",
            ),
            Page(
                page_number=2,
                template_id="full_bleed_splash_1panel",
                scene_header="ACT 1 — THE DOCK",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p2_s1",
                        balloons=[Balloon(speaker="Voss", text="Three barges already turned back at dawn.")],
                    )
                },
            ),
            Page(
                page_number=3,
                template_id="full_bleed_splash_1panel",
                scene_header="ACT 2 — THE VALVE",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p3_s1",
                        balloons=[Balloon(speaker="Hale", text="Step away from that lock or the levee goes.")],
                    )
                },
            ),
            Page(
                page_number=4,
                template_id="full_bleed_splash_1panel",
                scene_header="ACT 3 — SHOWDOWN",
                music_theme="gothic_cathedral",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p4_s1",
                        balloons=[Balloon(speaker="Voss", text="You forgot I forged the spare brass pin.", style="shout")],
                    )
                },
            ),
            Page(
                page_number=5,
                template_id="full_bleed_splash_1panel",
                scene_header="ACT 4 — QUIET HARBOR",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p5_s1",
                        captions=[Caption(text="By first light, the canal holds.")],
                    )
                },
            ),
        ],
    )
    app.state.project_store.save_project(proj)
    pdir = app.state.project_store.project_dir("dynamic-arc-issue")

    # Pre-populate realistic cached WAV voice clips for every spoken beat so no external TTS is needed
    script = build_playback_script(
        proj,
        pdir,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        dynamic_page_scores=True,
    )
    assert script["dynamic_page_scores"] is True
    pm = script["page_music_themes"]
    assert pm["2"] == "noir_detective"
    assert pm["3"] == "tense_thriller"
    # Explicit per-page override on page 4 wins over automatic arc
    assert pm["4"] == "gothic_cathedral"
    assert pm["5"] == "quiet_melancholy"

    audio_dir = pdir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for idx, beat in enumerate(script["beats"]):
        ck = beat.get("cache_key")
        if ck:
            (audio_dir / f"{ck}.wav").write_bytes(_tone_wav_bytes(240.0 + idx * 35.0, 2.2, amp=0.28))

    # Mix in stereo with dynamic page scores & 1.2s equal-power crossfades
    mix_res = export_audio_drama_mix(
        slug="dynamic-arc-issue",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_music=True,
        include_ambient=True,
        include_sfx=False,
        dynamic_page_scores=True,
        score_crossfade_sec=1.2,
        synthesize_missing=False,
        stereo=True,
    )
    assert mix_res["ok"] is True
    assert mix_res["dynamic_page_scores"] is True
    assert mix_res["score_transitions"] >= 3

    ma = mix_res["mix_analysis"]
    assert ma["clipping_samples"] == 0
    assert ma["true_peak_dbfs"] <= -0.3
    assert -18.5 <= ma["integrated_lufs"] <= -12.0
    assert ma["music_to_dialogue_db"] is not None
    assert -13.8 <= ma["music_to_dialogue_db"] <= -9.2
    if ma.get("ebur128_true_peak_dbtp") is not None:
        assert ma["ebur128_true_peak_dbtp"] <= -0.3
    if ma.get("ebur128_integrated_lufs") is not None:
        assert -18.0 <= ma["ebur128_integrated_lufs"] <= -13.0

    # Verify dynamic_page_scores=False holds non-overridden pages on base theme (only page 4 overrides)
    script_flat = build_playback_script(
        proj,
        pdir,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        dynamic_page_scores=False,
    )
    pm_flat = script_flat["page_music_themes"]
    assert pm_flat["2"] == "noir_detective"
    assert pm_flat["3"] == "noir_detective"
    assert pm_flat["4"] == "gothic_cathedral"
    assert pm_flat["5"] == "noir_detective"

    # Also verify mono equal-power crossfade path completes cleanly
    mix_mono = export_audio_drama_mix(
        slug="dynamic-arc-issue",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_music=True,
        include_ambient=False,
        include_sfx=False,
        dynamic_page_scores=True,
        score_crossfade_sec=1.2,
        synthesize_missing=False,
        stereo=False,
    )
    assert mix_mono["channels"] == 1
    assert mix_mono["score_transitions"] >= 3


def test_tiiny_zimage_enters_art_mode_when_npu_headroom_tight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib

    from panelpress.adapters.base import AdapterRenderRequest
    from panelpress.adapters.tiiny import TIINY_ZIMAGE_MODEL, TiinyAdapter

    adapter = TiinyAdapter()
    eng = EngineConfig(
        id="npu-test",
        name="NPU Test",
        role="both",
        adapter="tiiny_ai",
        endpoint="http://127.0.0.1:19998",
        npu_cap_pct=88,
    )
    monkeypatch.setattr(
        "panelpress.adapters.tiiny.discover_tiiny",
        lambda **_kw: {
            "up": True,
            "url": "http://127.0.0.1:19998",
            "npu_used": 66,
            "npu_cap": 88,
            "running_models": ["Qwen/Qwen4-35B-A3B"],
            "image_models": [TIINY_ZIMAGE_MODEL],
            "zimage_available": True,
            "charsheet_available": False,
            "qwen_image_available": False,
            "model_npu_map": {TIINY_ZIMAGE_MODEL: 23},
        },
    )
    entered_art_mode: list[str] = []

    @contextlib.contextmanager
    def _fake_art_mode(base_url: str, target_model: str, **_kw: Any):  # noqa: ARG001
        entered_art_mode.append(target_model)
        yield {"status": "entered"}

    ensure_loaded_flags: list[bool] = []

    def _fake_gen(**kw: Any) -> dict[str, Any]:
        ensure_loaded_flags.append(bool(kw.get("ensure_loaded")))
        out_p = Path(kw["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x89PNG\r\n\x1a\n")
        return {"ok": True, "render_size": [512, 512], "reference_count": 0}

    monkeypatch.setattr("panelpress.adapters.tiiny.tiiny_art_mode", _fake_art_mode)
    monkeypatch.setattr("panelpress.adapters.tiiny.generate_tiiny_image", _fake_gen)

    req = AdapterRenderRequest(
        job_id="j1",
        project_slug="demo",
        page_number=1,
        slot_id="s1",
        panel_id="p1_s1",
        render_id="r1",
        out_path=tmp_path / "out.png",
        width=512,
        height=512,
        chunks=["hero", "coat", "rain", "wide"],
        prompt="noir pier",
        model=TIINY_ZIMAGE_MODEL,
    )
    res = adapter.render_panel(eng, req)
    assert res.model == TIINY_ZIMAGE_MODEL
    assert entered_art_mode == [TIINY_ZIMAGE_MODEL]
    assert ensure_loaded_flags == [False]


def test_unstyled_location_mood_dynamic_scores_and_page_numbers_subset(
    tmp_path: Path,
) -> None:
    from PIL import Image

    from panelpress.audio_service import build_playback_script, export_audio_drama_mix
    from panelpress.models import LocationProfile

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    store = app.state.project_store

    # 1) Unstyled 4-page project sharing one location ambient_mood -> dynamic arc MUST still progress
    #    and page_music_themes MUST match every beat's actual music_theme.
    p_uniform = store.create_project(slug="unstyled-uniform", title="Uniform Docks", page_count=4)
    p_uniform.locations["docks"] = LocationProfile(
        id="docks", name="Docks", ambient_mood="stormy_rain"
    )
    pdir_u = store.project_dir("unstyled-uniform")
    for pg in p_uniform.pages:
        img_p = pdir_u / f"pages/page_{pg.page_number:03d}.png"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (16, 20, 28)).save(img_p)
        pg.composite_path = f"pages/page_{pg.page_number:03d}.png"
        for sl in pg.slots.values():
            sl.location_id = "docks"
            sl.balloons = []
            sl.captions = []
    store.save_project(p_uniform)

    script_u = build_playback_script(p_uniform, pdir_u, dynamic_page_scores=True)
    pm_u = script_u["page_music_themes"]
    assert len(set(pm_u.values())) >= 2, f"Expected dynamic arc progression, got {pm_u}"
    for beat in script_u["beats"]:
        assert beat["music_theme"] == pm_u[str(beat["page_number"])]

    # Silent-only stereo & mono export with dynamic_page_scores + auto_balance_music must stay clean
    for stereo_mode in (True, False):
        mix_sil = export_audio_drama_mix(
            slug="unstyled-uniform",
            project_store=store,
            config_manager=app.state.config_manager,
            engine_registry=app.state.engine_registry,
            include_music=True,
            include_ambient=True,
            dynamic_page_scores=True,
            auto_balance_music=True,
            synthesize_missing=False,
            stereo=stereo_mode,
        )
        assert mix_sil["score_transitions"] >= 2
        assert mix_sil["mix_analysis"]["clipping_samples"] == 0
        if mix_sil["mix_analysis"].get("ebur128_true_peak_dbtp") is not None:
            assert mix_sil["mix_analysis"]["ebur128_true_peak_dbtp"] <= -0.3

    # page_numbers subset MUST filter page_music_themes to only exported pages
    mix_sub = export_audio_drama_mix(
        slug="unstyled-uniform",
        project_store=store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_music=True,
        dynamic_page_scores=True,
        synthesize_missing=False,
        page_numbers=[2],
    )
    assert list(mix_sub["page_music_themes"].keys()) == ["2"]

    # 2) Unstyled project with MULTIPLE distinct location moods preserves per-location themes
    #    AND reports accurate page_music_themes matching each page's beats.
    p_multi = store.create_project(slug="unstyled-multi", title="Multi Mood", page_count=2)
    p_multi.locations["lounge"] = LocationProfile(
        id="lounge", name="Lounge", ambient_mood="noir_jazz_lounge"
    )
    p_multi.locations["crypt"] = LocationProfile(
        id="crypt", name="Crypt", ambient_mood="cathedral_organ"
    )
    pdir_m = store.project_dir("unstyled-multi")
    for idx, loc_id in enumerate(("lounge", "crypt")):
        pg = p_multi.pages[idx]
        for sl in pg.slots.values():
            sl.location_id = loc_id
        pg.slots["s1"].captions = [Caption(text=f"Scene in {loc_id}.")]
    store.save_project(p_multi)

    script_m = build_playback_script(p_multi, pdir_m, dynamic_page_scores=True)
    assert script_m["page_music_themes"]["1"] == "art_deco_jazz"
    assert script_m["page_music_themes"]["2"] == "gothic_cathedral"
    for beat in script_m["beats"]:
        assert beat["music_theme"] == script_m["page_music_themes"][str(beat["page_number"])]


def test_invalid_page_music_theme_rejected_with_422_and_legacy_model_safe(
    tmp_path: Path,
) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)
    r_create = client.post(
        "/api/projects",
        json={"slug": "bad-theme-proj", "title": "Bad Theme", "page_count": 1},
    )
    assert r_create.status_code in (200, 201)

    r_patch = client.patch(
        "/api/projects/bad-theme-proj/pages/1",
        json={"music_theme": "totally_fake_theme"},
    )
    assert r_patch.status_code == 422

    r_add = client.post(
        "/api/projects/bad-theme-proj/pages/2",
        json={"template_id": "turning_point_4panel", "music_theme": "not_a_real_score"},
    )
    assert r_add.status_code == 422

    r_comp = client.post(
        "/api/projects/bad-theme-proj/pages/1/composite",
        json={"music_theme": "bogus_score"},
    )
    assert r_comp.status_code == 422

    # Legacy corrupted JSON deserialization on Page safely coerces unknown theme to None
    legacy_pg = Page(page_number=1, music_theme="legacy_unknown_theme")
    assert legacy_pg.music_theme is None


def test_lmstudio_double_fallback_422_thinking_then_400_context_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error

    from panelpress.adapters.writer import LMStudioAdapter

    adp = LMStudioAdapter()
    eng = EngineConfig(
        id="lm-double",
        name="LM Double",
        role="writer",
        adapter="lm_studio",
        endpoint="http://127.0.0.1:1234",
        default_model="qwen35",
    )
    monkeypatch.setattr(
        adp,
        "_discover_for_engine",
        lambda *_a, **_kw: {
            "up": True,
            "url": "http://127.0.0.1:1234",
            "models": ["qwen35"],
            "loaded_models": ["qwen35"],
        },
    )
    reloaded_ctxs: list[int] = []

    def _fake_ensure(url: str, model: str, **kw: Any) -> bool:  # noqa: ARG001
        if kw.get("force_reload"):
            reloaded_ctxs.append(int(kw.get("context_length") or 0))
        return True

    monkeypatch.setattr("panelpress.adapters.writer.ensure_lmstudio_model_loaded", _fake_ensure)

    seen_payloads: list[dict[str, Any]] = []

    class _Resp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._b = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._b

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> _Resp:  # noqa: ARG001
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                422,
                "Unprocessable",
                {},
                io.BytesIO(b"unknown field chat_template_kwargs"),
            )
        if len(seen_payloads) == 2:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(
                    b'{"error":"exceed_context_size_error","n_prompt_tokens":17000,"n_ctx":16384}'
                ),
            )
        return _Resp({"model": "qwen35", "choices": [{"message": {"content": "Recovered!"}}]})

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = adp.chat(eng, [{"role": "user", "content": "hi"}], enable_thinking=False)
    assert out["content"] == "Recovered!"
    assert len(seen_payloads) == 3
    assert "chat_template_kwargs" in seen_payloads[0]
    assert "chat_template_kwargs" not in seen_payloads[1]
    # Third call after context reload must NOT re-inject the rejected chat_template_kwargs
    assert "chat_template_kwargs" not in seen_payloads[2]
    assert reloaded_ctxs and reloaded_ctxs[0] >= 21096


def test_script_lint_catches_near_duplicate_looped_dialogue_across_pages() -> None:
    from panelpress.script_lint import audit_story_coherence

    proj = ProjectState(
        slug="loop-check",
        title="Loop Check",
        pages=[
            Page(
                page_number=1,
                template_id="splash_hero_2beat",
                scene_header="DOCKS",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        chunks=["Rook climbs tower", "coat", "lantern", "rain"],
                        balloons=[
                            Balloon(
                                speaker="Rook",
                                text="She's been quiet too long. Something's coming.",
                            )
                        ],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        chunks=["Mara checks radio", "raincoat", "headphones", "tower"],
                        balloons=[
                            Balloon(
                                speaker="Mara",
                                text="One more night and the ferry hits Deadman's Shoal.",
                            )
                        ],
                    ),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        chunks=["foggy harbor", "sea", "wide", "night"],
                    ),
                },
            ),
            Page(
                page_number=2,
                template_id="splash_hero_2beat",
                scene_header="RELAY ROOM",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p2_s1",
                        chunks=["Mara confronts Rook", "raincoat", "console", "relay room"],
                        captions=[Caption(text="Relay Room.")],
                        balloons=[
                            Balloon(
                                speaker="Mara",
                                text="Twelve minutes before the ferry hits Deadman's Shoal.",
                            )
                        ],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p2_s2",
                        chunks=["Rook glares", "coat", "flashlight", "relay room"],
                        balloons=[
                            Balloon(
                                speaker="Rook",
                                text="The horn's been quiet too long. Something's coming -- I can feel it.",
                            )
                        ],
                    ),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p2_s3",
                        chunks=["sparking brass relay", "wires", "close-up", "relay room"],
                    ),
                },
            ),
        ],
    )
    rep = audit_story_coherence(proj)
    rep_issues = [i for i in rep["issues"] if i["code"] == "repeated_line_across_issue"]
    assert len(rep_issues) == 1
    assert rep_issues[0]["location"] == "p2_s2.balloons[0]"


def test_mcp_audio_export_schemas_expose_dynamic_page_scores_and_page_music_theme() -> None:
    from panelpress.mcp_server import MCP_TOOLS

    by_name = {t["name"]: t["inputSchema"]["properties"] for t in MCP_TOOLS}
    for tool_name in (
        "get_playback_script",
        "export_audio_drama",
        "export_motion_comic_video",
        "export_episode_reel",
        "export_all_issue_formats",
    ):
        assert "dynamic_page_scores" in by_name[tool_name], f"{tool_name} missing dynamic_page_scores"


def test_lmstudio_reasoning_content_empty_content_auto_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a reasoning GGUF ignores enable_thinking=False and exhausts max_tokens in
    reasoning_content (returning empty content), LMStudioAdapter must auto-retry once
    with reasoning_effort='low' and boosted max_tokens."""

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

    adapter = LMStudioAdapter()
    monkeypatch.setattr(
        adapter,
        "_discover_for_engine",
        lambda _eng, timeout=1.5: {
            "up": True,
            "url": "http://127.0.0.1:1234",
            "models": ["qwen-reasoner"],
            "loaded_models": ["qwen-reasoner"],
            "vlm_models": [],
            "loaded_instance_ids": {},
        },
    )
    monkeypatch.setattr("panelpress.adapters.writer.ensure_lmstudio_model_loaded", lambda *_a, **_kw: True)

    eng = EngineConfig(
        id="test-lm-reasoner",
        name="LM Studio Reasoner",
        role="writer",
        adapter="lm_studio",
        endpoint="http://127.0.0.1:1234",
        default_model="qwen-reasoner",
    )

    # Case 1: Initial call with enable_thinking=False, max_tokens=2048 exhausts reasoning_content ->
    # auto-retries once with reasoning_effort="low", chat_template_kwargs removed, max_tokens=4096.
    seen_payloads: list[dict[str, Any]] = []

    def _urlopen_boost(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(parsed)
        if len(seen_payloads) == 1:
            return _FakeResp(
                {
                    "model": "qwen-reasoner",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "content": "",
                                "reasoning_content": "Let me analyze the story beats carefully...",
                            },
                        }
                    ],
                }
            )
        return _FakeResp(
            {
                "model": "qwen-reasoner",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"premise": "Foghorn sabotage at 3:14 AM."}',
                            "reasoning_content": "Short low-effort plan.",
                        },
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_boost)
    res = adapter.chat(
        eng,
        [{"role": "user", "content": "Write the story spine JSON."}],
        max_tokens=2048,
        enable_thinking=False,
    )
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_payloads[0]["max_tokens"] == 2048
    assert "chat_template_kwargs" not in seen_payloads[1]
    assert seen_payloads[1]["reasoning_effort"] == "low"
    assert seen_payloads[1]["max_tokens"] == 4096
    assert res["content"] == '{"premise": "Foghorn sabotage at 3:14 AM."}'

    # Case 2: Smaller max_tokens=1536 boosts to floor 3584, and if server rejects reasoning_effort
    # with HTTP 400, falls back cleanly without reasoning_effort while keeping boosted max_tokens.
    seen_payloads.clear()

    def _urlopen_400_effort(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(parsed)
        if len(seen_payloads) == 1:
            return _FakeResp(
                {
                    "model": "qwen-reasoner",
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "Thinking until cutoff...",
                            }
                        }
                    ],
                }
            )
        if len(seen_payloads) == 2:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"unknown field reasoning_effort"}'),
            )
        return _FakeResp(
            {
                "model": "qwen-reasoner",
                "choices": [{"message": {"content": '{"recovered": true}'}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_400_effort)
    res2 = adapter.chat(
        eng,
        [{"role": "user", "content": "Return JSON"}],
        max_tokens=1536,
        enable_thinking=False,
    )
    assert len(seen_payloads) == 3
    assert seen_payloads[1]["reasoning_effort"] == "low"
    assert seen_payloads[1]["max_tokens"] == 3584
    assert "reasoning_effort" not in seen_payloads[2]
    assert seen_payloads[2]["max_tokens"] == 3584
    assert res2["content"] == '{"recovered": true}'

    # Case 3: Tool calls with empty content + reasoning_content MUST NOT trigger a redundant retry.
    seen_payloads.clear()

    def _urlopen_tool_call(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(parsed)
        return _FakeResp(
            {
                "model": "qwen-reasoner",
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "Calling write_page_panels now.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "write_page_panels", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_tool_call)
    res3 = adapter.chat(
        eng,
        [{"role": "user", "content": "Call tool"}],
        max_tokens=2048,
        enable_thinking=False,
    )
    assert len(seen_payloads) == 1
    assert len(res3["tool_calls"]) == 1

    # Case 4: Small context_length caps boosted max_tokens safely without exceeding ctx_cap.
    seen_payloads.clear()
    small_ctx_eng = eng.model_copy(update={"extra": {"context_length": 4096}})

    def _urlopen_small_ctx(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(parsed)
        if len(seen_payloads) == 1:
            return _FakeResp(
                {
                    "model": "qwen-reasoner",
                    "choices": [{"message": {"content": "", "reasoning_content": "cut off"}}],
                }
            )
        return _FakeResp(
            {
                "model": "qwen-reasoner",
                "choices": [{"message": {"content": '{"capped": true}'}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_small_ctx)
    res4 = adapter.chat(
        small_ctx_eng,
        [{"role": "user", "content": "Return JSON"}],
        max_tokens=1536,
        enable_thinking=False,
    )
    assert len(seen_payloads) == 2
    assert seen_payloads[1]["max_tokens"] == 2048  # 4096 - 2048 ctx_cap
    assert res4["content"] == '{"capped": true}'

    # Case 5: reasoning_effort="none" and "minimal" are forwarded cleanly (LM Studio native options).
    seen_payloads.clear()

    def _urlopen_ok(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp({"model": "qwen-reasoner", "choices": [{"message": {"content": '{"ok": 1}'}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_ok)
    adapter.chat(eng, [{"role": "user", "content": "hi"}], reasoning_effort="none")
    adapter.chat(eng, [{"role": "user", "content": "hi"}], reasoning_effort="minimal")
    assert seen_payloads[0]["reasoning_effort"] == "none"
    assert seen_payloads[1]["reasoning_effort"] == "minimal"

    # Case 6: Boosted retry hitting HTTP 400 exceed_context_size_error clamps max_tokens
    # while KEEPING reasoning_effort="low" instead of resending the oversized max_tokens.
    seen_payloads.clear()

    def _urlopen_retry_ctx_exceeded(req: Any, timeout: float = 10.0) -> Any:  # noqa: ARG001
        parsed = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(parsed)
        if len(seen_payloads) == 1:
            return _FakeResp(
                {
                    "model": "qwen-reasoner",
                    "choices": [{"message": {"content": "", "reasoning_content": "Long thoughts..."}}],
                }
            )
        if len(seen_payloads) == 2:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(
                    b'{"error":"exceed_context_size_error","n_prompt_tokens":13500,"n_ctx":16384}'
                ),
            )
        return _FakeResp(
            {
                "model": "qwen-reasoner",
                "choices": [{"message": {"content": '{"clamped_recovery": true}'}}],
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_retry_ctx_exceeded)
    res6 = adapter.chat(
        eng,
        [{"role": "user", "content": "Big prompt"}],
        max_tokens=2048,
        enable_thinking=False,
    )
    assert len(seen_payloads) == 3
    assert seen_payloads[1]["max_tokens"] == 4096
    assert seen_payloads[1]["reasoning_effort"] == "low"
    assert seen_payloads[2]["reasoning_effort"] == "low"
    assert seen_payloads[2]["max_tokens"] == 16384 - 13500 - 128
    assert res6["content"] == '{"clamped_recovery": true}'




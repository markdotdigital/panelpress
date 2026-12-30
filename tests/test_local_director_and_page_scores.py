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


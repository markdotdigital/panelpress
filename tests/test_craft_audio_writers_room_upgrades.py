"""Tests for API key sanitization/.env persistence, final-mix loudness analysis,
acting-directed TTS, cross-gutter lettering & foreground panel breakouts,
and the 4-Pass Writers' Room + Anti-Slop Gate."""

from __future__ import annotations

import io
import json
import math
import os
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from panelpress.adapters.base import EngineProbeResult
from panelpress.app import create_app
from panelpress.audio_service import (
    _resolve_tts_routing,
    analyze_audio_mix,
    derive_default_voice_instruct,
    export_audio_drama_mix,
)
from panelpress.compositor.koma import render_koma_page
from panelpress.config import (
    ConfigManager,
    canonical_secret_env_name,
    looks_like_raw_api_key,
)
from panelpress.models import (
    Balloon,
    Caption,
    CastMember,
    EngineConfig,
    Page,
    PanelRender,
    ProjectState,
    SfxItem,
    Slot,
)
from panelpress.page_critic import audit_composited_page
from panelpress.script_lint import audit_dialogue_slop, lint_project_script
from panelpress.templates_meta import KOMA_TEMPLATES, PAGE_H, PAGE_W
from panelpress.writers_room import (
    WritersRoomSpine,
    apply_dialogue_rewrite_payload,
    build_writers_room_prompts,
    deterministic_line_editor,
    rewrite_project_dialogue_with_llm,
)


def _tone_wav(freq_hz: float = 360.0, dur_sec: float = 0.6, amp: float = 0.28, sr: int = 24000) -> bytes:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(np.rint(sig * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_breakout_panel(path: Path, size: tuple[int, int] = (768, 768)) -> Path:
    """Create a panel with a calm dark backdrop and a vivid central figure reaching the top edge."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (18, 22, 34))
    draw = ImageDraw.Draw(im)
    w, h = size
    # Vivid crimson/gold cloak + silhouette touching top & interior edges (narrower than 72% width)
    draw.polygon(
        [
            (int(w * 0.38), int(h * 0.02)),
            (int(w * 0.62), int(h * 0.02)),
            (int(w * 0.68), int(h * 0.60)),
            (int(w * 0.32), int(h * 0.60)),
        ],
        fill=(220, 95, 58),
    )
    draw.ellipse([int(w * 0.43), int(h * 0.01), int(w * 0.57), int(h * 0.20)], fill=(240, 210, 175))
    im.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# Pillar 1: API Key Handling, .env Persistence & Zero-Leak Redaction
# ---------------------------------------------------------------------------


def test_raw_api_key_pasted_in_config_is_extracted_and_never_leaked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    fake_openai_key = "sk-proj-TestFakeKeyValueNotReal0123456789abcdef"
    fake_gemini_key = "AIzaSyTestFakeKeyValueNotReal0123456789"
    fake_or_key = "sk-or-v1-testfakekeyvaluenotreal0123456789abcdef"

    assert looks_like_raw_api_key(fake_openai_key) is True
    assert looks_like_raw_api_key(fake_gemini_key) is True
    assert looks_like_raw_api_key(fake_or_key) is True
    assert looks_like_raw_api_key("OPENAI_API_KEY") is False
    assert canonical_secret_env_name("openai_tts") == "OPENAI_API_KEY"
    assert canonical_secret_env_name("gemini_image") == "GEMINI_API_KEY"
    assert canonical_secret_env_name("openrouter") == "OPENROUTER_API_KEY"

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    base_yaml = cfg_dir / "studio.yaml"
    local_yaml = cfg_dir / "studio.local.yaml"
    base_yaml.write_text("engines: []\n", encoding="utf-8")
    # Simulate legacy studio.local.yaml where a user pasted raw keys into api_key_env
    local_yaml.write_text(
        yaml.safe_dump(
            {
                "engines": [
                    {
                        "id": "openai-cloud",
                        "name": "OpenAI Cloud",
                        "role": "image",
                        "adapter": "openai_image",
                        "enabled": True,
                        "endpoint": "https://api.openai.com/v1",
                        "api_key_env": fake_openai_key,
                    },
                    {
                        "id": "gemini-cloud",
                        "name": "Gemini Cloud",
                        "role": "image",
                        "adapter": "gemini_image",
                        "enabled": True,
                        "endpoint": "https://generativelanguage.googleapis.com/v1beta",
                        "api_key_env": fake_gemini_key,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=base_yaml,
        local_config_path=local_yaml,
    )
    client = TestClient(app)

    # 1. GET /api/engines must NEVER leak any raw key and must mark them configured
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    body_text = resp.text
    assert fake_openai_key not in body_text
    assert fake_gemini_key not in body_text
    by_id = {e["id"]: e for e in resp.json()["engines"]}
    assert by_id["openai-cloud"]["api_key_env"] == "OPENAI_API_KEY"
    assert by_id["openai-cloud"]["secret_configured"] is True
    assert by_id["gemini-cloud"]["api_key_env"] == "GEMINI_API_KEY"
    assert by_id["gemini-cloud"]["secret_configured"] is True

    # 2. POST /api/engines with raw key pasted in api_key_env persists to .env and keeps YAML clean
    create_resp = client.post(
        "/api/engines",
        json={
            "id": "openrouter-cloud",
            "name": "OpenRouter Cloud",
            "role": "writer",
            "adapter": "openrouter",
            "enabled": True,
            "endpoint": "https://openrouter.ai/api/v1",
            "api_key_env": fake_or_key,
            "human_confirmed": True,
        },
    )
    assert create_resp.status_code == 201
    assert fake_or_key not in create_resp.text
    assert create_resp.json()["engine"]["api_key_env"] == "OPENROUTER_API_KEY"
    assert os.environ.get("OPENROUTER_API_KEY") == fake_or_key

    # Verify YAML has ONLY env var name, while .env holds the secret
    yaml_text = local_yaml.read_text(encoding="utf-8")
    assert fake_or_key not in yaml_text
    assert "OPENROUTER_API_KEY" in yaml_text
    dotenv_file = cfg_dir / ".env"
    assert dotenv_file.is_file()
    assert f"OPENROUTER_API_KEY={fake_or_key}" in dotenv_file.read_text(encoding="utf-8")

    # 3. PATCH /api/engines/{id} with direct write-only `api_key` updates .env safely
    new_or_key = "sk-or-v1-rotatedtestkeynotreal9876543210"
    patch_resp = client.patch(
        "/api/engines/openrouter-cloud",
        json={"api_key": new_or_key, "human_confirmed": True},
    )
    assert patch_resp.status_code == 200
    assert new_or_key not in patch_resp.text
    assert os.environ.get("OPENROUTER_API_KEY") == new_or_key
    assert f"OPENROUTER_API_KEY={new_or_key}" in dotenv_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Pillar 2: Final Mix Loudness Analysis, Auto-Balanced Score & Expressive TTS
# ---------------------------------------------------------------------------


def test_audio_mix_analysis_and_closed_loop_score_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    eng = EngineConfig(
        id="fake-tts",
        name="Fake TTS",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
    )
    app.state.config_manager.upsert_engine(eng)
    registry = app.state.engine_registry
    monkeypatch.setattr(
        registry,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="fake-tts",
            adapter="openai_tts",
            status="online",
            online=True,
            active_model="kokoro",
            details={"voices": ["af_heart"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, _text, **_kwargs):
            return {"audio_bytes": _tone_wav(340.0, 0.75, amp=0.30), "model": "kokoro", "voice": "af_heart"}

    monkeypatch.setattr(registry, "get_tts_adapter", lambda _a: _FakeTts())

    proj = ProjectState(
        slug="mix-audit-test",
        title="Noir Balance",
        style_preset="graphic_noir_chiaroscuro",
        default_tts_engine_id="fake-tts",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Mara", text="Keep walking. Don't look up.")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),  # silent breather beat
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        balloons=[Balloon(speaker="Cole", text="Too quiet on the roof.")],
                    ),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    # Even if a caller passes an old quiet music_gain=0.18, auto_balance_music keeps score audible
    res = export_audio_drama_mix(
        slug="mix-audit-test",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=registry,
        include_ambient=False,
        include_music=True,
        music_gain=0.18,
        auto_balance_music=True,
        stereo=True,
    )
    ma = res["mix_analysis"]
    assert isinstance(ma, dict)
    assert ma["clipping_samples"] == 0
    assert ma["true_peak_dbfs"] <= -0.4
    assert -20.0 <= ma["integrated_lufs"] <= -10.0
    assert ma["dialogue_rms_dbfs"] is not None
    assert ma["music_under_speech_dbfs"] is not None
    assert ma["music_in_gaps_dbfs"] is not None
    assert ma["music_to_dialogue_db"] is not None
    # Score under speech is audible (not buried at -29dB) and swells higher in silent gaps
    assert -18.0 <= ma["music_to_dialogue_db"] <= -8.0
    assert ma["music_in_gaps_dbfs"] > ma["music_under_speech_dbfs"]
    assert ma["music_auto_trim_db"] > 0.0
    assert ma["quality_grade"] == "pass"

    # Empty mix edge case handled cleanly without NaN
    empty_ma = analyze_audio_mix(np.zeros((0, 2), dtype=np.float64), 24000)
    assert empty_ma["integrated_lufs"] == -70.0
    assert empty_ma["clipping_samples"] == 0


def test_tts_routing_prefers_configured_native_openai_and_acting_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-native-openai-key")
    base = tmp_path / "studio.yaml"
    local = tmp_path / "studio.local.yaml"
    base.write_text("engines: []\n", encoding="utf-8")
    local.write_text(
        yaml.safe_dump(
            {
                "engines": [
                    {
                        "id": "tower-kokoro",
                        "name": "Local Kokoro",
                        "role": "tts",
                        "adapter": "openai_tts",
                        "enabled": True,
                        "endpoint": "http://127.0.0.1:5050/v1",
                        "default_model": "kokoro",
                    },
                    {
                        "id": "openai-tts",
                        "name": "OpenAI TTS",
                        "role": "tts",
                        "adapter": "openai_tts",
                        "enabled": True,
                        "endpoint": "https://api.openai.com/v1",
                        "api_key_env": "OPENAI_API_KEY",
                        "default_model": "gpt-4o-mini-tts",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    cm = ConfigManager(base, local)
    tier, eng, _, _, _ = _resolve_tts_routing(cm, None)
    assert tier == "openai_tts"
    assert eng is not None and eng.id == "openai-tts"

    # Acting direction incorporates voice fingerprints & line cues without robotic tone
    member = CastMember(
        id="lyra",
        name="Lyra Vance",
        voice_description="Grounded contralto with dry precision",
        cadence="clipped 4-word bursts when cornered",
        subtext_avoidance="blames herself for the missing key",
    )
    inst = derive_default_voice_instruct(
        "Lyra Vance", member, style="whisper", line_text="Wait -- did you hear that?"
    )
    assert "clipped 4-word bursts" in inst
    assert "blames herself" in inst
    assert "beat-pause on the dash" in inst
    assert "never robotic" in inst.lower()


# ---------------------------------------------------------------------------
# Pillar 3: Cross-Gutter Balloons/SFX & Pass 1C Foreground Panel Breakouts
# ---------------------------------------------------------------------------


def test_cross_gutter_lettering_and_panel_breakout_compositor(tmp_path: Path) -> None:
    panel_img = _make_breakout_panel(tmp_path / "panels" / "p1_s3.png")
    bg_img = _make_breakout_panel(tmp_path / "panels" / "p1_s1.png")

    tpl_id = "establishing_5panel"
    tpl_slots = {sl["slot_id"]: sl for sl in KOMA_TEMPLATES[tpl_id]["slots"]}
    s3_bbox = tpl_slots["s3"]["bbox"]

    slots: dict[str, Slot] = {}
    for sid in KOMA_TEMPLATES[tpl_id]["slot_ids"]:
        sl = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path=f"panels/{'p1_s3.png' if sid == 's3' else 'p1_s1.png'}",
                    width=768,
                    height=768,
                    seed=42,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid == "s3":
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.8
            sl.balloons = [
                Balloon(
                    speaker="Lyra",
                    text="Hold the line.",
                    position="top_left",
                    cross_gutter=True,
                )
            ]
            sl.sfx = [SfxItem(text="CRACK!", position="bottom_right", cross_gutter=True)]
        slots[sid] = sl

    page = Page(
        page_number=1,
        template_id=tpl_id,
        scene_header="OBSERVATORY ROOF",
        dynamic_gutter_crossing=True,
        slots=slots,
    )

    out_png = tmp_path / "page1_dynamic.png"
    meta: dict = {}
    render_koma_page(
        page,
        str(out_png),
        comic_title="DYNAMIC TEST",
        project_root=tmp_path,
        metadata_out=meta,
    )
    assert out_png.is_file()
    with Image.open(out_png) as comp:
        assert comp.size == (PAGE_W, PAGE_H)
        assert comp.mode == "RGB"

    assert meta["dynamic_gutter_crossing"] is True
    # Pass 1C breakout actually painted pixels above s3's top ink border
    breakouts = meta["breakouts_applied"]
    assert len(breakouts) >= 1
    assert breakouts[0]["slot_id"] == "s3"
    assert breakouts[0]["edge"] == "top"
    assert breakouts[0]["extension_px"] >= 16

    # Balloon in s3 intentionally crossed the panel border into the gutter
    s3_meta = next(p for p in meta["panel_lettering"] if p["slot_id"] == "s3")
    bal_meta = s3_meta["resolved_balloons"][0]
    assert bal_meta["crossed_gutter"] is True
    bx0, by0, bx1, by1 = bal_meta["canvas_bbox"]
    assert (
        bx0 < s3_bbox[0] - 4
        or by0 < s3_bbox[1] - 4
        or bx1 > s3_bbox[2] + 4
        or by1 > s3_bbox[3] + 4
    )

    # Page Critic accepts intentional cross-gutter balloons (still enforcing page trim!)
    report = audit_composited_page(page, out_png, meta, use_vlm=False)
    clipped_errs = [iss for iss in report.issues if iss.code == "clipped_balloon_or_starburst"]
    assert clipped_errs == []
    assert bg_img.is_file() and panel_img.is_file()


# ---------------------------------------------------------------------------
# Pillar 4: Writers' Room 4-Pass Engine + Anti-Slop Gate + Voice Fingerprints
# ---------------------------------------------------------------------------


def test_anti_slop_gate_catches_real_slop_and_writers_room_rewrites_cleanly() -> None:
    cast = {
        "lyra": CastMember(
            id="lyra",
            name="Lyra Vance",
            cadence="terse 4-8 word technical bursts",
            subtext_avoidance="won't admit she built the original lock",
            verbal_habits=["check the gear ratio", "dry watchmaker terms"],
            never_says=["time's up", "syndicate"],
            sample_lines=["Pin's sheared. Nobody broke in.", "Stop talking. Listen to the bell."],
        ),
        "hale": CastMember(
            id="hale",
            name="Archon Hale",
            cadence="unhurried, polite, clinical",
            subtext_avoidance="terrified of growing old",
            never_says=["you dare", "enjoy the dark"],
            sample_lines=["You always leave the latch open.", "Take the coat. It's freezing."],
        ),
    }

    # Build a 2-page (9-slot) slop-heavy issue mimicking Issue 1's actual defects
    p1_slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p1_s1",
            balloons=[Balloon(speaker="Corvus-9", text="Not locked, Lyra. Someone pulled the escapement key.")],
        ),
        "s2": Slot(
            slot_id="s2",
            panel_id="p1_s2",
            balloons=[
                Balloon(speaker="Archon Hale", text="Four minutes of borrowed night..."),
                Balloon(speaker="Archon Hale", text="...and not a single archivist noticed."),
            ],
        ),
        "s3": Slot(
            slot_id="s3",
            panel_id="p1_s3",
            balloons=[Balloon(speaker="Archon Hale", text="Too late, Miss Vance. Enjoy the dark.")],
        ),
        "s4": Slot(
            slot_id="s4",
            panel_id="p1_s4",
            balloons=[Balloon(speaker="Archon Hale", text="You dare tamper with my eclipse?!")],
        ),
        "s5": Slot(
            slot_id="s5",
            panel_id="p1_s5",
            balloons=[Balloon(speaker="Lyra Vance", text="Time's up, Hale!")],
        ),
    }
    p2_slots = {
        "s1": Slot(
            slot_id="s1",
            panel_id="p2_s1",
            balloons=[
                Balloon(
                    speaker="Lyra Vance",
                    text="The Syndicate wants the entire observatory shut down before sunrise so nobody discovers the hidden mechanism underneath the harbor.",
                )
            ],
        ),
        "s2": Slot(
            slot_id="s2",
            panel_id="p2_s2",
            captions=[Caption(text="CORVUS-9: A TWIN MERIDIAN ORBITING ABOVE THE CLOUDS.")],
        ),
        "s3": Slot(
            slot_id="s3",
            panel_id="p2_s3",
            balloons=[Balloon(speaker="Archon Hale", text="Impossible... you fractured the meridian itself!")],
        ),
        "s4": Slot(
            slot_id="s4",
            panel_id="p2_s4",
            balloons=[Balloon(speaker="Lyra Vance", text="We've got company on the stairs.")],
        ),
    }

    proj = ProjectState(
        slug="slop-audit-test",
        title="The Glass Observatory",
        cast=cast,
        pages=[
            Page(page_number=1, template_id="establishing_5panel", slots=p1_slots),
            Page(page_number=2, template_id="turning_point_4panel", slots=p2_slots),
        ],
    )

    audit = audit_dialogue_slop(proj)
    assert audit["passed"] is False
    codes = {iss["code"] for iss in audit["issues"]}
    assert "ai_slop_antithesis" in codes
    assert "ai_slop_cliche" in codes
    assert "ellipsis_split_balloon" in codes
    assert "narrator_dialogue_leak" in codes
    assert "never_says_violation" in codes
    assert "low_silent_panel_ratio" in codes
    assert "overlong_balloon" in codes

    # Strict slop gate turns slop warnings into blocking lint errors
    strict_rep = lint_project_script(proj, auto_clean=False, strict_slop_gate=True)
    assert strict_rep.passed is False
    assert strict_rep.blocking_count >= 6

    # Deterministic line editor merges ellipsis splits and fixes narrator leaks
    det = deterministic_line_editor(proj)
    assert det["merged_ellipsis_splits"] == 1
    assert det["converted_narrator_leaks"] == 1

    # Prompts inject all voice fingerprints cleanly
    spine = WritersRoomSpine(
        premise="A stalled eclipse exposes a watchmaker's cover-up.",
        human_conflict="Lyra built the lock Hale is exploiting.",
        protagonist_flaw="Treats people like broken gears.",
        antagonist_logic="Buys four extra minutes of dark to clear his ledger.",
        irreversible_turn="She shears her own master pin.",
    )
    prompts = build_writers_room_prompts(proj, spine=spine, slop_audit=audit)
    assert "won't admit she built the original lock" in prompts["pass3_dialogue"]
    assert "NEVER_SAYS=time's up, syndicate" in prompts["pass3_dialogue"]

    # Decoupled LLM Writers' Room loop rewrites dialogue & hits 0 slop issues without touching art
    clean_payload = {
        "pages": [
            {
                "page_number": 1,
                "dynamic_gutter_crossing": True,
                "slots": {
                    "s1": {
                        "balloons": [{"speaker": "Lyra Vance", "text": "Four minutes late. Gears are dead.", "cross_gutter": True}],
                        "captions": [],
                    },
                    "s2": {"balloons": [], "captions": []},  # silent
                    "s3": {
                        "balloons": [{"speaker": "Archon Hale", "text": "You left your pin in the housing.", "cross_gutter": True}],
                        "captions": [],
                        "breakout_edges": ["top"],
                    },
                    "s4": {"balloons": [], "captions": []},  # silent
                    "s5": {
                        "balloons": [{"speaker": "Lyra Vance", "text": "Give it back."}],
                        "captions": [],
                    },
                },
            },
            {
                "page_number": 2,
                "dynamic_gutter_crossing": True,
                "slots": {
                    "s1": {
                        "balloons": [{"speaker": "Archon Hale", "text": "Cold up here, isn't it?"}],
                        "captions": [],
                    },
                    "s2": {"balloons": [], "captions": []},  # silent
                    "s3": {
                        "balloons": [{"speaker": "Lyra Vance", "text": "Let it drop."}],
                        "captions": [],
                    },
                    "s4": {"balloons": [], "captions": []},  # silent (4/9 = 44.4% silent!)
                },
            },
        ]
    }
    res = rewrite_project_dialogue_with_llm(
        proj,
        llm_call=lambda _sys, _usr: json.dumps(clean_payload),
        spine=spine,
        max_editor_passes=2,
    )
    assert res["after"]["passed"] is True
    assert res["after"]["slop_issue_count"] == 0
    assert res["after"]["silent_panel_pct"] >= 40.0
    assert res["after"]["median_words_per_balloon"] <= 7.0
    assert proj.pages[0].dynamic_gutter_crossing is True
    assert proj.pages[0].slots["s3"].breakout_edges == ["top"]

    # Also test apply_dialogue_rewrite_payload error path
    with pytest.raises(ValueError, match="pages"):
        apply_dialogue_rewrite_payload(proj, {"bad": True})


# ---------------------------------------------------------------------------
# Reviewer Regression Suite: Edge Cases & Wired API / Compositor / Audio Fixes
# ---------------------------------------------------------------------------


def test_cast_voice_fingerprints_and_dynamic_layout_persist_via_rest_and_showrunner(
    tmp_path: Path,
) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)

    assert client.post("/api/projects", json={"slug": "fp-api", "title": "Fingerprint Test"}).status_code == 201

    # 1. PUT /api/projects/{slug}/cast/{id} persists all 5 Voice Fingerprint fields
    cast_resp = client.put(
        "/api/projects/fp-api/cast/lyra",
        json={
            "name": "Lyra Vance",
            "cadence": "clipped 4-word bursts",
            "subtext_avoidance": "blames herself for the missing pin",
            "verbal_habits": ["check the escapement", "dry watchmaker terms"],
            "never_says": ["syndicate", "time's up"],
            "sample_lines": ["Pin's sheared.", "Listen to the bell."],
        },
    )
    assert cast_resp.status_code == 200
    saved_member = cast_resp.json()["cast_member"]
    assert saved_member["cadence"] == "clipped 4-word bursts"
    assert saved_member["subtext_avoidance"] == "blames herself for the missing pin"
    assert saved_member["verbal_habits"] == ["check the escapement", "dry watchmaker terms"]
    assert saved_member["never_says"] == ["syndicate", "time's up"]
    assert saved_member["sample_lines"] == ["Pin's sheared.", "Listen to the bell."]

    # 2. PATCH /api/projects/{slug}/pages/1 persists dynamic_gutter_crossing + slot breakout_edges
    pg_resp = client.patch(
        "/api/projects/fp-api/pages/1",
        json={
            "dynamic_gutter_crossing": True,
            "slots": {
                "s1": {
                    "breakout_edges": ["bottom"],
                    "breakout_strength": 0.75,
                    "balloons": [{"speaker": "Lyra Vance", "text": "Hold still.", "cross_gutter": True}],
                }
            },
        },
    )
    assert pg_resp.status_code == 200
    pg_data = pg_resp.json()["page"]
    assert pg_data["dynamic_gutter_crossing"] is True
    assert pg_data["slots"]["s1"]["breakout_edges"] == ["bottom"]
    assert pg_data["slots"]["s1"]["breakout_strength"] == 0.75
    assert pg_data["slots"]["s1"]["balloons"][0]["cross_gutter"] is True

    # 3. Showrunner write_page_panels wires dynamic_gutter_crossing, breakout_edges, and cross_gutter
    from panelpress.showrunner import _apply_state_mutation_in_place

    proj = app.state.project_store.get_project("fp-api")
    _apply_state_mutation_in_place(
        proj,
        "write_page_panels",
        {
            "page_number": 1,
            "dynamic_gutter_crossing": True,
            "panels": {
                "s1": {
                    "chunks": ["Lyra Vance", "brass coat", "glancing left", "observatory dome"],
                    "breakout_edges": ["top"],
                    "balloons": [{"speaker": "Lyra Vance", "text": "Pin's gone.", "cross_gutter": True}],
                }
            },
        },
        project_dir=app.state.project_store.project_dir("fp-api"),
    )
    assert proj.pages[0].dynamic_gutter_crossing is True
    assert proj.pages[0].slots["s1"].breakout_edges == ["top"]
    assert proj.pages[0].slots["s1"].breakout_strength == 0.75
    assert proj.pages[0].slots["s1"].balloons[0].cross_gutter is True


def test_slop_gate_catches_30word_dump_and_redundant_narrator_captions(tmp_path: Path) -> None:
    thirty_words = " ".join(f"word{i}" for i in range(30))
    proj = ProjectState(
        slug="slop-deep",
        title="Slop Deep",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Mara", text=thirty_words)],
                    ),
                    "s2": Slot(
                        slot_id="s2",
                        panel_id="p1_s2",
                        balloons=[Balloon(speaker="Mara", text="The harbor alarm just tripped downstairs.")],
                        captions=[Caption(text="Downstairs, the harbor alarm just tripped loudly.")],
                    ),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        captions=[
                            Caption(
                                text="Mara remembers every single technical detail of how the harbor floodgates were constructed thirty years ago during the great storm."
                            )
                        ],
                    ),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    aud = audit_dialogue_slop(proj)
    assert aud["passed"] is False
    codes = {iss["code"] for iss in aud["issues"]}
    assert "overlong_balloon" in codes
    assert "redundant_narrator_caption" in codes

    # Also verify REST /script/lint forwards strict_slop_gate=True
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    app.state.project_store.save_project(proj)
    client = TestClient(app)
    r = client.post(
        "/api/projects/slop-deep/script/lint",
        json={"auto_clean": False, "strict": True, "strict_slop_gate": True},
    )
    assert r.status_code == 422


def test_breakout_preserves_interior_handles_bottom_edge_and_skips_diagonal_slants(
    tmp_path: Path,
) -> None:
    tpl = "establishing_5panel"
    s3_bbox = KOMA_TEMPLATES[tpl]["slots"][2]["bbox"]
    pw, ph = s3_bbox[2] - s3_bbox[0], s3_bbox[3] - s3_bbox[1]

    # 1. Distinct native bands to prove ZERO mirroring:
    #    y=0..25 green crown, y=25..120 blue torso on dark backdrop
    im = Image.new("RGB", (pw, ph), (18, 22, 34))
    draw = ImageDraw.Draw(im)
    draw.rectangle([pw // 2 - 80, 0, pw // 2 + 80, 25], fill=(40, 220, 60))
    draw.rectangle([pw // 2 - 80, 25, pw // 2 + 80, 120], fill=(40, 80, 230))
    p_top = tmp_path / "panels" / "p_top.png"
    p_top.parent.mkdir(parents=True, exist_ok=True)
    im.save(p_top)

    # Full-width scenery slab on s2 (must be excluded even if breakout_edges=["top"])
    s2_bbox = KOMA_TEMPLATES[tpl]["slots"][1]["bbox"]
    pw2, ph2 = s2_bbox[2] - s2_bbox[0], s2_bbox[3] - s2_bbox[1]
    im_scenery = Image.new("RGB", (pw2, ph2), (18, 22, 34))
    ImageDraw.Draw(im_scenery).rectangle([8, 0, pw2 - 8, 110], fill=(210, 95, 65))
    p_scenery = tmp_path / "panels" / "p_scenery.png"
    im_scenery.save(p_scenery)

    # 2. Bottom-edge outer corner sampling: bright yellow inner band (at inner edge of strip) +
    # dark outer corners along the slanted bottom border + red center figure reaching the bottom edge.
    s1_bbox = KOMA_TEMPLATES[tpl]["slots"][0]["bbox"]
    pw1, ph1 = s1_bbox[2] - s1_bbox[0], s1_bbox[3] - s1_bbox[1]
    im_bot = Image.new("RGB", (pw1, ph1), (18, 22, 34))
    db = ImageDraw.Draw(im_bot)
    db.rectangle([0, ph1 - 95, pw1 // 4, ph1 - 50], fill=(235, 220, 80))
    db.rectangle([pw1 - pw1 // 4, ph1 - 95, pw1, ph1 - 50], fill=(235, 220, 80))
    db.rectangle([pw1 // 2 - 80, ph1 - 120, pw1 // 2 + 80, ph1], fill=(220, 50, 50))
    p_bot = tmp_path / "panels" / "p_bot.png"
    im_bot.save(p_bot)

    slots = {}
    for sid in KOMA_TEMPLATES[tpl]["slot_ids"]:
        rel_img = (
            "panels/p_top.png"
            if sid == "s3"
            else ("panels/p_scenery.png" if sid == "s2" else "panels/p_bot.png")
        )
        sl = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path=rel_img,
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid in ("s2", "s3"):
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.85
        elif sid == "s1":
            sl.breakout_edges = ["bottom"]
            sl.breakout_strength = 0.85
        slots[sid] = sl

    out = tmp_path / "breakout_clean.png"
    meta: dict = {}
    render_koma_page(
        Page(page_number=1, template_id=tpl, slots=slots),
        str(out),
        comic_title="CLEAN BREAKOUT",
        project_root=tmp_path,
        metadata_out=meta,
    )
    comp = np.asarray(Image.open(out))

    # s1 bottom and s3 top recessed breakouts succeeded; s2 full-width scenery was excluded
    applied_by_key = {(b["slot_id"], b["edge"]): b for b in meta["breakouts_applied"]}
    assert ("s3", "top") in applied_by_key
    assert ("s1", "bottom") in applied_by_key
    assert ("s2", "top") not in applied_by_key
    assert applied_by_key[("s3", "top")]["recessed"] is True
    assert applied_by_key[("s1", "bottom")]["recessed"] is True

    ext3 = int(applied_by_key[("s3", "top")]["extension_px"])
    ext1 = int(applied_by_key[("s1", "bottom")]["extension_px"])

    # s3 top polygon edge tilts linearly from y=474 (left) to y=462 (right), so at cx3 it is y=468
    cx3 = (s3_bbox[0] + s3_bbox[2]) // 2
    y_edge_3 = 468
    # Zero mirrored pixels outside original slot boundary (y_edge_3 - 10 is pure #F4F5F8 gutter)
    px_above_orig = comp[y_edge_3 - 10, cx3]
    assert np.all(px_above_orig >= 240), f"Mirrored pixels leaked outside s3 top boundary: {px_above_orig}"
    # Exposed #F4F5F8 gutter band on the wing where background receded inward by ext3
    wing_x3 = s3_bbox[0] + 45
    y_edge_wing3 = int(round(474 - 12 * (45.0 / float(pw))))
    wing_px3 = comp[y_edge_wing3 + 12, wing_x3]
    assert np.all(wing_px3 >= 240), f"Expected #F4F5F8 exposed gutter on recessed s3 wing, got {wing_px3}"
    # Recessed ink border line along recessed_poly on the wing
    wing_border_slice3 = comp[y_edge_wing3 + ext3 - 4 : y_edge_wing3 + ext3 + 6, wing_x3]
    assert np.any(np.mean(wing_border_slice3, axis=1) < 60), "Recessed ink border missing on s3 wing"
    # Genuine un-mirrored foreground pixels at exact native coordinates popping across the recessed frame
    px_crown = comp[y_edge_3 + 12, cx3]
    assert px_crown[1] > 180 and px_crown[2] < 100, f"Native green crown missing in pop-out: {px_crown}"
    px_torso = comp[y_edge_3 + 32, cx3]
    assert px_torso[2] > 180 and px_torso[1] < 120, f"Native blue torso corrupted/shifted: {px_torso}"

    # Bottom breakout of s1 (tilted bottom polygon edge: y=896 left to y=870 right -> y=883 at cx1)
    cx1 = (s1_bbox[0] + s1_bbox[2]) // 2
    y_edge_1 = 883
    # Zero mirrored pixels below original s1 bottom boundary
    px_below_orig = comp[y_edge_1 + 10, cx1]
    assert np.all(px_below_orig >= 240), f"Mirrored pixels leaked below s1 boundary: {px_below_orig}"
    # Genuine un-mirrored red silhouette popping out into the recessed zone (y_edge_1 - 12)
    px_bot_pop = comp[y_edge_1 - 12, cx1]
    assert px_bot_pop[0] > 160 and px_bot_pop[1] < 100, f"Bottom genuine silhouette pop-out missing: {px_bot_pop}"
    # Exposed #F4F5F8 gutter on bottom wing + recessed ink border at y_edge_wing1 - ext1
    wing_x1 = s1_bbox[0] + 40
    y_edge_wing1 = int(round(896 - 26 * (40.0 / float(pw1))))
    px_bot_wing = comp[y_edge_wing1 - 12, wing_x1]
    assert np.all(px_bot_wing >= 240), f"Expected #F4F5F8 exposed gutter on recessed s1 wing, got {px_bot_wing}"
    wing_border_slice1 = comp[y_edge_wing1 - ext1 - 6 : y_edge_wing1 - ext1 + 4, wing_x1]
    assert np.any(np.mean(wing_border_slice1, axis=1) < 60), "Recessed ink border missing on s1 wing"

    # 3. Diagonal polygonal edge: s3 of diagonal_shonen_clash_5panel (slanted top edge: y=584 left -> y=502 right; y=543 at center)
    tpl_d = "diagonal_shonen_clash_5panel"
    s3_d = KOMA_TEMPLATES[tpl_d]["slots"][2]
    dpw, dph = s3_d["bbox"][2] - s3_d["bbox"][0], s3_d["bbox"][3] - s3_d["bbox"][1]
    im_diag = Image.new("RGB", (dpw, dph), (18, 22, 34))
    dd = ImageDraw.Draw(im_diag)
    dd.rectangle([dpw // 2 - 80, 0, dpw // 2 + 80, 180], fill=(40, 220, 60))
    p_diag = tmp_path / "panels" / "p_diag.png"
    im_diag.save(p_diag)
    slots_d = {}
    for sid in KOMA_TEMPLATES[tpl_d]["slot_ids"]:
        sl = Slot(
            slot_id=sid,
            panel_id=f"p1_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path="panels/p_diag.png",
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid == "s3":
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.85
        slots_d[sid] = sl
    meta_d: dict = {}
    diag_out = tmp_path / "diag_safe.png"
    render_koma_page(
        Page(page_number=1, template_id=tpl_d, slots=slots_d),
        str(diag_out),
        comic_title="DIAG SAFE",
        project_root=tmp_path,
        metadata_out=meta_d,
    )
    assert len(meta_d["breakouts_applied"]) == 1
    ext_d = int(meta_d["breakouts_applied"][0]["extension_px"])
    comp_d = np.asarray(Image.open(diag_out))
    dcx = (s3_d["bbox"][0] + s3_d["bbox"][2]) // 2
    # Zero mirrored pixels above the diagonal edge (y=529) or floating green patch at bbox.y0 - 10
    assert np.all(comp_d[529, dcx] >= 240), f"Diagonal mirror smear leaked above slant: {comp_d[529, dcx]}"
    px_diag_float = comp_d[s3_d["bbox"][1] - 10, dcx]
    assert not (px_diag_float[1] > 150 and px_diag_float[0] < 100), f"Floating detached patch at y0-10: {px_diag_float}"
    # Genuine green silhouette sits inside the slanted recessed zone (y=543 + 12 = 555)
    px_diag_pop = comp_d[543 + 12, dcx]
    assert px_diag_pop[1] > 150 and px_diag_pop[0] < 100, f"Diagonal pop-out missing: {px_diag_pop}"
    # Slanted wing exposes #F4F5F8 gutter and recessed slanted ink border
    d_wing_x = s3_d["bbox"][0] + 45
    d_edge_wing = int(round(584 - 82 * (45.0 / float(dpw))))
    assert np.all(comp_d[d_edge_wing + 12, d_wing_x] >= 240), "Expected exposed gutter on slanted wing"
    d_border_slice = comp_d[d_edge_wing + ext_d - 4 : d_edge_wing + ext_d + 6, d_wing_x]
    assert np.any(np.mean(d_border_slice, axis=1) < 60), "Recessed slanted ink border missing"

    # 4. is_inset floating panel exclusion (turning_point_4panel s4 is floating inset)
    tpl_i = "turning_point_4panel"
    slots_i = {}
    for sid in KOMA_TEMPLATES[tpl_i]["slot_ids"]:
        sl = Slot(
            slot_id=sid,
            panel_id=f"p2_{sid}",
            active_render_id="r1",
            renders=[
                PanelRender(
                    render_id="r1",
                    image_path="panels/p_top.png",
                    width=512,
                    height=512,
                    seed=1,
                    engine_id="blueprint-local",
                )
            ],
        )
        if sid == "s4":
            sl.breakout_edges = ["top"]
            sl.breakout_strength = 0.9
        slots_i[sid] = sl
    meta_i: dict = {}
    render_koma_page(
        Page(page_number=1, template_id=tpl_i, slots=slots_i),
        str(tmp_path / "inset_skip.png"),
        comic_title="INSET SKIP",
        project_root=tmp_path,
        metadata_out=meta_i,
    )
    assert meta_i["breakouts_applied"] == []


def test_dotenv_comments_probe_redaction_and_voice_acting_without_extras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from panelpress.config import load_dotenv_file

    # 1. .env inline comment stripping
    env_file = tmp_path / ".env"
    env_file.write_text("UNIT_INLINE_KEY=sk-test-cleanvalue12345 # trailing comment\n", encoding="utf-8")
    monkeypatch.delenv("UNIT_INLINE_KEY", raising=False)
    loaded = load_dotenv_file(env_file)
    assert loaded["UNIT_INLINE_KEY"] == "sk-test-cleanvalue12345"

    # 2. EngineConfig does NOT expose api_key field & GET /api/engines redacts cached probe secrets
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "studio.yaml").write_text("engines: []\n", encoding="utf-8")
    (cfg_dir / "studio.local.yaml").write_text("engines: []\n", encoding="utf-8")
    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=cfg_dir / "studio.yaml",
        local_config_path=cfg_dir / "studio.local.yaml",
    )
    client = TestClient(app)
    fake_gem = "AIzaSyLeakedProbeSecretToken0123456789"
    assert (
        client.post(
            "/api/engines",
            json={
                "id": "gem-test",
                "name": "Gem",
                "role": "image",
                "adapter": "gemini_image",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta",
                "api_key": fake_gem,
                "human_confirmed": True,
            },
        ).status_code
        == 201
    )
    # Inject a toxic cached probe error containing a raw ?key=... URL
    app.state.engine_registry._probe_cache["gem-test"] = EngineProbeResult(
        engine_id="gem-test",
        adapter="gemini_image",
        status="offline",
        online=False,
        error=f"HTTP 403 calling https://generativelanguage.googleapis.com/v1beta/models?key={fake_gem}",
    )
    list_resp = client.get("/api/engines")
    assert list_resp.status_code == 200
    assert fake_gem not in list_resp.text
    eng_entry = list_resp.json()["engines"][0]
    assert "api_key" not in eng_entry
    assert "[REDACTED]" in eng_entry["last_probe"]["error"]

    # PATCH invalidates stale cached probe
    monkeypatch.setattr(
        app.state.engine_registry,
        "probe",
        lambda e: EngineProbeResult(engine_id=e.id, adapter=e.adapter, status="online", online=True),
    )
    assert client.patch("/api/engines/gem-test", json={"enabled": True, "human_confirmed": True}).status_code == 200
    assert "gem-test" not in app.state.engine_registry._probe_cache

    # 3. Expressive TTS instructions enrich voice_description-only cast & narrators for native OpenAI TTS
    #    without polluting derive_default_voice_instruct() voice-picker strings.
    from panelpress.audio_service import build_expressive_tts_instructions

    member = CastMember(id="ada", name="Ada", voice_description="Warm alto voice")
    base_inst = derive_default_voice_instruct("Ada", member, style="speech", line_text="Wait -- did you hear that?")
    assert base_inst == "Warm alto voice"
    inst = build_expressive_tts_instructions(base_inst, text="Wait -- did you hear that?", style="speech")
    assert "beat-pause on the dash" in inst
    assert "never robotic" in inst.lower()

    nar_base = derive_default_voice_instruct("Narrator", None, style="narration", line_text="Four minutes late -- nobody moved.")
    nar_inst = build_expressive_tts_instructions(nar_base, text="Four minutes late -- nobody moved.", style="narration")
    assert "beat-pause on the dash" in nar_inst
    assert "never robotic" in nar_inst.lower()


# ---------------------------------------------------------------------------
# M1-M3 Black-Box Acceptance Suite
# ---------------------------------------------------------------------------


def test_page_critic_cross_gutter_safe_bounds_and_neighbor_face_guard(
    tmp_path: Path,
) -> None:
    out_png = tmp_path / "critic_cross_gutter.png"
    Image.new("RGB", (PAGE_W, PAGE_H), "#f4f5f8").save(out_png)
    page = Page(
        page_number=1,
        template_id="turning_point_4panel",
        slots={
            sid: Slot(slot_id=sid, panel_id=f"p1_{sid}")
            for sid in KOMA_TEMPLATES["turning_point_4panel"]["slot_ids"]
        },
    )

    # 1. Cross-gutter balloon/tail/SFX inside _INTERIOR_SAFE_BOUNDS (y >= 58) & clear of neighbor faces -> PASS
    meta_ok = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "detected_face_bboxes": [[0.15, 0.25, 0.40, 0.55]],
                "detected_eye_band_bboxes": [[0.18, 0.31, 0.37, 0.41]],
                "resolved_balloons": [
                    {
                        "speaker": "Lyra",
                        "style": "speech",
                        "draw_tail": True,
                        "crossed_gutter": True,
                        "tail_target_canvas": [636.0, 210.0],
                        "canvas_bbox": [520.0, 62.0, 675.0, 150.0],
                    }
                ],
                "resolved_sfx": [
                    {
                        "text": "CRACK!",
                        "crossed_gutter": True,
                        "canvas_bbox": [550.0, 580.0, 670.0, 690.0],
                    }
                ],
            },
            {
                "slot_id": "s2",
                "detected_face_bboxes": [[0.65, 0.25, 0.90, 0.55]],
                "detected_eye_band_bboxes": [[0.68, 0.31, 0.87, 0.41]],
                "resolved_balloons": [],
                "resolved_sfx": [],
            },
        ],
    }
    rep_ok = audit_composited_page(page, out_png, meta_ok, use_vlm=False)
    assert rep_ok.passed is True
    assert rep_ok.tail_starburst_bounds_ok is True
    assert rep_ok.balloon_face_ok is True

    # 2. Cross-gutter balloon crossing y < 58 header bar -> FAIL clipped_balloon_or_starburst
    meta_hdr = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {
                        "speaker": "Lyra",
                        "style": "speech",
                        "draw_tail": False,
                        "crossed_gutter": True,
                        "canvas_bbox": [180.0, 44.0, 360.0, 120.0],
                    }
                ],
                "resolved_sfx": [],
            }
        ],
    }
    rep_hdr = audit_composited_page(page, out_png, meta_hdr, use_vlm=False)
    assert rep_hdr.passed is False
    assert rep_hdr.tail_starburst_bounds_ok is False
    assert any(iss.code == "clipped_balloon_or_starburst" for iss in rep_hdr.issues)

    # 3. Cross-gutter balloon colliding with neighbor panel face/eye band -> FAIL balloon_face_collision
    meta_nb = {
        "template_id": "turning_point_4panel",
        "is_cover": False,
        "panel_lettering": [
            {
                "slot_id": "s1",
                "resolved_balloons": [
                    {
                        "speaker": "Lyra",
                        "style": "speech",
                        "draw_tail": False,
                        "crossed_gutter": True,
                        "canvas_bbox": [590.0, 170.0, 750.0, 265.0],
                    }
                ],
                "resolved_sfx": [],
            },
            {
                "slot_id": "s2",
                "detected_face_bboxes": [[0.06, 0.20, 0.30, 0.55]],
                "detected_eye_band_bboxes": [[0.09, 0.26, 0.27, 0.36]],
                "resolved_balloons": [],
                "resolved_sfx": [],
            },
        ],
    }
    rep_nb = audit_composited_page(page, out_png, meta_nb, use_vlm=False)
    assert rep_nb.passed is False
    assert rep_nb.balloon_face_ok is False
    assert any(
        iss.code == "balloon_face_collision" and iss.details.get("crossed_gutter") is True
        for iss in rep_nb.issues
    )


def test_gemini_tts_e2e_routing_http_pcm16_redaction_and_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import urllib.error

    from panelpress.adapters.cloud_tts import GeminiTTSAdapter
    from panelpress.audio_service import build_playback_script

    canary_secret = "AIzaSyCanaryGeminiIntegration991122"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", canary_secret)

    # 0.6s synthetic PCM16 tone
    sr = 24000
    t = np.arange(int(0.6 * sr), dtype=np.float64) / float(sr)
    pcm_samples = np.clip(np.rint(0.32 * np.sin(2.0 * math.pi * 360.0 * t) * 32767.0), -32768, 32767).astype("<i2")
    b64_pcm = base64.b64encode(pcm_samples.tobytes()).decode("ascii")
    captured_reqs: list[dict[str, Any]] = []

    class _FakeResp:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, _n: int = -1) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> bool:
            return False

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:  # noqa: ARG001
        captured_reqs.append(
            {
                "url": req.full_url,
                "header_key": req.get_header("X-goog-api-key"),
                "payload": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeResp(
            json.dumps(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/L16;rate=24000",
                                            "data": b64_pcm,
                                        }
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    gem_eng = EngineConfig(
        id="gemini-tts",
        name="Gemini TTS",
        role="tts",
        adapter="gemini_tts",
        enabled=True,
    )
    app.state.config_manager.upsert_engine(gem_eng)

    tier, picked, _, _, _ = _resolve_tts_routing(app.state.config_manager, app.state.engine_registry)
    assert tier == "gemini_tts"
    assert picked is not None and picked.id == "gemini-tts"

    proj = ProjectState(
        slug="gemini-e2e",
        title="Gemini E2E",
        style_preset="noir_detective",
        default_tts_engine_id="gemini-tts",
        cast={
            "lyra": CastMember(
                id="lyra",
                name="Lyra",
                voice_description="Clear young female scout",
                voice_id="Zephyr",
                voice_speed=1.22,
            ),
            "hale": CastMember(
                id="hale",
                name="Hale",
                voice_description="Deep baritone male commander",
                voice_id="Charon",
                voice_speed=0.78,
            ),
        },
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Lyra", text="Move now, before the roof drops!", style="shout")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(
                        slot_id="s3",
                        panel_id="p1_s3",
                        balloons=[Balloon(speaker="Hale", text="Too late for running.", style="whisper")],
                    ),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    pdir = app.state.project_store.project_dir("gemini-e2e")
    script = build_playback_script(
        proj,
        pdir,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
    )
    assert script["tts_engine_id"] == "gemini-tts"
    assert script["spoken_count"] == 2

    res = export_audio_drama_mix(
        slug="gemini-e2e",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=app.state.engine_registry,
        include_ambient=False,
        include_music=True,
        music_gain=0.42,
        stereo=True,
    )
    assert res["ok"] is True
    assert res["spoken_count"] == 2
    assert (pdir / res["audio_path"]).is_file()
    assert len(captured_reqs) == 2

    req_fast, req_slow = captured_reqs[0], captured_reqs[1]
    assert "?key=" not in req_fast["url"]
    assert req_fast["header_key"] == canary_secret
    assert req_fast["payload"]["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert req_fast["payload"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Zephyr"
    assert req_slow["payload"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Charon"
    assert "brisker" in req_fast["payload"]["contents"][0]["parts"][0]["text"]
    assert "slowly" in req_slow["payload"]["contents"][0]["parts"][0]["text"]

    # Direct speed != 1.0 check on PCM16 WAV duration
    adp = GeminiTTSAdapter()
    fast_wav = adp.synthesize_speech(gem_eng, "Hold!", voice="Zephyr", speed=1.30)
    slow_wav = adp.synthesize_speech(gem_eng, "Hold!", voice="Zephyr", speed=0.75)
    assert fast_wav["audio_bytes"][:4] == b"RIFF"
    assert fast_wav["duration_sec"] < slow_wav["duration_sec"]

    # Secret redaction on HTTP error
    def _fake_http_err(req: Any, timeout: float = 0.0) -> Any:  # noqa: ARG001
        raise urllib.error.HTTPError(
            req.full_url,
            403,
            "Forbidden",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(f"API key rejected: {canary_secret}".encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_http_err)
    with pytest.raises(RuntimeError) as exc_info:
        adp.synthesize_speech(gem_eng, "Should fail safely.")
    assert canary_secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_score_synth_v3_loop_seams_peak_and_ebur128_mix_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from panelpress.audio_service import measure_ffmpeg_ebur128
    from panelpress.compositor.video_export import export_motion_comic_video, resolve_ffmpeg_binary
    from panelpress.score_synth import SCORE_SYNTH_VERSION, SCORE_THEMES, synthesize_music_score_wav

    assert SCORE_SYNTH_VERSION == "v4"
    for theme in (SCORE_THEMES[0], SCORE_THEMES[3], SCORE_THEMES[8]):
        wav_bytes = synthesize_music_score_wav(theme, duration_sec=4.0, sample_rate=24000, stereo=True)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 2
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        stereo = samples.reshape(-1, 2)
        assert float(np.max(np.abs(stereo))) <= 0.48
        for ch in range(2):
            sig = stereo[:, ch]
            interior_diff = float(np.percentile(np.abs(np.diff(sig)), 99))
            assert abs(float(sig[0]) - float(sig[-1])) <= max(0.12, interior_diff * 3.5)

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    eng = EngineConfig(
        id="fake-tts",
        name="Fake TTS",
        role="tts",
        adapter="openai_tts",
        enabled=True,
        endpoint="http://127.0.0.1:5050/v1",
        default_model="kokoro",
    )
    app.state.config_manager.upsert_engine(eng)
    reg = app.state.engine_registry
    monkeypatch.setattr(
        reg,
        "cached_probe",
        lambda _e: EngineProbeResult(
            engine_id="fake-tts",
            adapter="openai_tts",
            status="online",
            online=True,
            active_model="kokoro",
            details={"voices": ["af_heart"]},
        ),
    )

    class _FakeTts:
        def synthesize_speech(self, _eng, _text, **_kwargs):
            return {"audio_bytes": _tone_wav(320.0, 0.5), "model": "kokoro", "voice": "af_heart"}

    monkeypatch.setattr(reg, "get_tts_adapter", lambda _a: _FakeTts())

    pdir = app.state.project_store.project_dir("telemetry-mix")
    panel_p = pdir / "panels" / "p1_s1.png"
    panel_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (24, 30, 48)).save(panel_p, format="PNG")

    proj = ProjectState(
        slug="telemetry-mix",
        title="Telemetry Mix",
        default_tts_engine_id="fake-tts",
        pages=[
            Page(
                page_number=1,
                template_id="full_bleed_splash_1panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        active_render_id="r1",
                        renders=[
                            PanelRender(
                                render_id="r1",
                                image_path="panels/p1_s1.png",
                                width=512,
                                height=512,
                                seed=1,
                                engine_id="blueprint-local",
                            )
                        ],
                        balloons=[Balloon(speaker="Hero", text="Stay on channel three.")],
                    )
                },
            )
        ],
    )
    app.state.project_store.save_project(proj)

    drama = export_audio_drama_mix(
        slug="telemetry-mix",
        project_store=app.state.project_store,
        config_manager=app.state.config_manager,
        engine_registry=reg,
        include_music=True,
        music_gain=0.45,
        include_ambient=False,
    )
    dma = drama["mix_analysis"]
    assert -20.0 <= dma["integrated_lufs"] <= -10.0
    assert -18.0 <= dma["music_to_dialogue_db"] <= -8.0

    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin:
        wav_eb = measure_ffmpeg_ebur128(pdir / drama["audio_path"], ffmpeg_bin=ffmpeg_bin)
        assert wav_eb is not None
        assert dma.get("ebur128_integrated_lufs") is not None
        assert dma.get("ebur128_true_peak_dbtp") is not None

        mc = export_motion_comic_video(
            slug="telemetry-mix",
            project_store=app.state.project_store,
            config_manager=app.state.config_manager,
            engine_registry=reg,
            fps=12,
            include_music=True,
            music_gain=0.45,
            include_ambient=False,
        )
        vma = mc["mix_analysis"]
        assert isinstance(vma, dict)
        assert vma.get("ebur128_integrated_lufs") is not None
        assert vma.get("ebur128_true_peak_dbtp") is not None
        assert vma["ebur128_true_peak_dbtp"] <= -0.3


def test_writers_room_rest_and_mcp_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from panelpress.models import VlmQaReport

    app = create_app(
        projects_dir=tmp_path / "projects",
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
    )
    client = TestClient(app)

    assert (
        client.post(
            "/api/projects",
            json={
                "slug": "wr-rest-mcp",
                "title": "Writers Room Integration",
                "initial_template": "turning_point_4panel",
            },
        ).status_code
        == 201
    )

    pdir = app.state.project_store.project_dir("wr-rest-mcp")
    art_rel = "panels/p1_s1_keep.png"
    (pdir / "panels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (45, 65, 95)).save(pdir / art_rel, format="PNG")

    with app.state.project_store.get_lock("wr-rest-mcp"):
        proj = app.state.project_store.get_project("wr-rest-mcp")
        proj.cast["lyra"] = CastMember(
            id="lyra",
            name="Lyra Vance",
            cadence="terse 4-word bursts",
            never_says=["time's up"],
        )
        s1 = proj.pages[0].slots["s1"]
        s1.active_render_id = "r_keep"
        s1.renders = [
            PanelRender(
                render_id="r_keep",
                image_path=art_rel,
                width=512,
                height=512,
                seed=7,
                engine_id="blueprint-local",
                qa_report=VlmQaReport(passed=True, score=95, vlm_mode="test"),
            )
        ]
        s1.balloons = [
            Balloon(speaker="Lyra Vance", text="Not locked, Hale..."),
            Balloon(speaker="Lyra Vance", text="...time's up."),
        ]
        proj.pages[0].slots["s2"].captions = [Caption(text="LYRA: CHECKING THE PIN.")]
        proj.pages[0].slots["s3"].balloons = [Balloon(speaker="Hale", text="Too late, Vance. Enjoy the dark.")]
        proj.pages[0].slots["s4"].balloons = [Balloon(speaker="Lyra Vance", text="We have company on the roof.")]
        app.state.project_store.save_project(proj)

    # 1. GET /api/projects/{slug}/writers-room/slop-audit
    aud_resp = client.get("/api/projects/wr-rest-mcp/writers-room/slop-audit")
    assert aud_resp.status_code == 200
    aud_data = aud_resp.json()
    assert aud_data["ok"] is True
    assert aud_data["audit"]["passed"] is False
    assert aud_data["audit"]["slop_issue_count"] >= 3

    # 2. POST rewrite with deterministic_only=True, dry_run=True -> non-mutating preview
    dry_resp = client.post(
        "/api/projects/wr-rest-mcp/writers-room/rewrite",
        json={"deterministic_only": True, "dry_run": True},
    )
    assert dry_resp.status_code == 200
    dry_data = dry_resp.json()
    assert dry_data["dry_run"] is True
    assert dry_data["merged_ellipsis_splits"] == 1
    assert dry_data["converted_narrator_leaks"] == 1
    assert dry_data["project"] is None
    assert isinstance(dry_data["proposed_pages"], list) and len(dry_data["proposed_pages"]) == 1
    # Project on disk remained untouched by dry_run
    still_slop = client.get("/api/projects/wr-rest-mcp/writers-room/slop-audit").json()
    assert len(still_slop["audit"]["issues"]) == len(aud_data["audit"]["issues"])

    # 3. POST rewrite with deterministic_only=False and no writer engine -> 422
    no_llm = client.post(
        "/api/projects/wr-rest-mcp/writers-room/rewrite",
        json={"deterministic_only": False},
    )
    assert no_llm.status_code == 422

    # 4. Wire mocked writer engine -> LLM rewrite passes slop gate, preserves renders,
    #    and response_model_by_alias=False preserves `passed` (never `pass`) on VlmQaReport
    wr_eng = EngineConfig(
        id="mock-writer",
        name="Mock Writer",
        role="writer",
        adapter="openrouter",
        enabled=True,
        endpoint="https://openrouter.ai/api/v1",
        default_model="google/gemini-2.5-flash",
    )
    app.state.config_manager.upsert_engine(wr_eng)

    class _FakeWriter:
        def chat(self, _eng, _msgs, **_kw):
            return {
                "model": "google/gemini-2.5-flash",
                "content": json.dumps(
                    {
                        "pages": [
                            {
                                "page_number": 1,
                                "dynamic_gutter_crossing": True,
                                "slots": {
                                    "s1": {
                                        "balloons": [{"speaker": "Lyra Vance", "text": "Pin's sheared. Look.", "cross_gutter": True}],
                                        "captions": [],
                                        "breakout_edges": ["top"],
                                    },
                                    "s2": {"balloons": [], "captions": []},
                                    "s3": {
                                        "balloons": [{"speaker": "Hale", "text": "Leave the latch."}],
                                        "captions": [],
                                    },
                                    "s4": {"balloons": [], "captions": []},
                                },
                            }
                        ]
                    }
                ),
            }

    monkeypatch.setattr(app.state.engine_registry, "get_writer_adapter", lambda _a: _FakeWriter())

    rw_resp = client.post(
        "/api/projects/wr-rest-mcp/writers-room/rewrite",
        json={"engine_id": "mock-writer", "dry_run": False},
    )
    assert rw_resp.status_code == 200
    rw_data = rw_resp.json()
    assert rw_data["ok"] is True
    assert rw_data["after"]["passed"] is True
    assert rw_data["after"]["slop_issue_count"] == 0
    s1_after = rw_data["project"]["pages"][0]["slots"]["s1"]
    assert s1_after["active_render_id"] == "r_keep"
    assert s1_after["renders"][0]["image_path"] == art_rel
    assert s1_after["renders"][0]["qa_report"]["passed"] is True
    assert "pass" not in s1_after["renders"][0]["qa_report"]

    # 5. MCP discovery & tools/call for audit_dialogue_slop and rewrite_dialogue_writers_room
    disc = client.get("/mcp")
    assert disc.status_code == 200
    assert disc.json()["tools_count"] == 81
    assert {"audit_dialogue_slop", "rewrite_dialogue_writers_room"}.issubset(set(disc.json()["tools"]))

    mcp_audit = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {"name": "audit_dialogue_slop", "arguments": {"slug": "wr-rest-mcp"}},
        },
    )
    assert mcp_audit.status_code == 200
    mcp_audit_body = json.loads(mcp_audit.json()["result"]["content"][0]["text"])
    assert mcp_audit_body["audit"]["passed"] is True

    mcp_rw = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "rewrite_dialogue_writers_room",
                "arguments": {"slug": "wr-rest-mcp", "deterministic_only": True, "dry_run": True},
            },
        },
    )
    assert mcp_rw.status_code == 200
    mcp_rw_body = json.loads(mcp_rw.json()["result"]["content"][0]["text"])
    assert mcp_rw_body["ok"] is True
    assert "project" not in mcp_rw_body



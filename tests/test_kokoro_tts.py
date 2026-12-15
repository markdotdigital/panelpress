"""Zero-network offline tests for Apache-2.0 Kokoro-82M TTS adapter and audio_service integration."""

from __future__ import annotations

import io
import json
import sys
import threading
import types
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from panelpress.adapters import kokoro_tts, tiiny
from panelpress.adapters.kokoro_tts import (
    KOKORO_DEFAULT_MODEL,
    KOKORO_VOICES,
    KokoroTTSAdapter,
    encode_pcm16_wav,
    is_local_runtime_available,
    select_kokoro_voice,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.app import create_app
from panelpress.audio_service import (
    auto_cast_project_voices,
    build_playback_script,
    synthesize_text_cached,
)
from panelpress.config import ConfigManager
from panelpress.models import Balloon, CastMember, EngineConfig, Page, ProjectState, Slot
from panelpress.project_store import ProjectStore


def _decode_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int, int, int]:
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return arr, sr, nch, sampwidth


def _make_sine_float32(duration_sec: float = 0.4, sr: int = 24000, freq: float = 340.0) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    return (0.45 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_clean_room_no_f5_tts_references_and_optional_imports() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "panelpress"
    for py_path in src_root.rglob("*.py"):
        text = py_path.read_text(encoding="utf-8").lower()
        assert "f5-tts" not in text, f"Forbidden CC-BY-NC reference in {py_path}"
        assert "f5_tts" not in text, f"Forbidden CC-BY-NC reference in {py_path}"

    # Importing adapter & EngineRegistry works cleanly with no kokoro packages installed
    reg = EngineRegistry()
    adapter = reg.get_tts_adapter("kokoro_tts")
    assert isinstance(adapter, KokoroTTSAdapter)


def test_local_runtime_availability_and_probe_without_downloads(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PANELPRESS_KOKORO_MODEL_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("PANELPRESS_KOKORO_VOICES_PATH", str(tmp_path / "missing.bin"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_empty"))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    monkeypatch.setitem(sys.modules, "kokoro", None)

    eng = EngineConfig(
        id="kokoro-local-cfg",
        name="Kokoro Local",
        role="tts",
        adapter="kokoro_tts",
    )
    assert eng.endpoint == "local://kokoro-82m"
    assert is_local_runtime_available(eng) is False

    adapter = KokoroTTSAdapter()
    offline_probe = adapter.probe(eng)
    assert offline_probe.online is False
    assert offline_probe.status == "offline"
    assert offline_probe.protocol == "local"
    assert "kokoro" in (offline_probe.error or "").lower()

    # Now provide fake kokoro_onnx module + local weight files
    onnx_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    onnx_file.write_bytes(b"fake-onnx")
    voices_file.write_bytes(b"fake-voices")
    monkeypatch.setenv("PANELPRESS_KOKORO_MODEL_PATH", str(onnx_file))
    monkeypatch.setenv("PANELPRESS_KOKORO_VOICES_PATH", str(voices_file))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=object))

    assert is_local_runtime_available(eng) is True
    online_probe = adapter.probe(eng)
    assert online_probe.online is True
    assert online_probe.status == "online"
    assert online_probe.active_model == KOKORO_DEFAULT_MODEL
    assert online_probe.details["license"] == "Apache-2.0"
    assert online_probe.inventory["voices"] == list(KOKORO_VOICES)

    # Also test kokoro (PyTorch KPipeline) weight detection
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    hf_repo = tmp_path / "hf_empty" / "hub" / "models--hexgrad--Kokoro-82M"
    hf_repo.mkdir(parents=True)
    (hf_repo / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("PANELPRESS_KOKORO_MODEL_PATH", raising=False)
    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=object))
    assert is_local_runtime_available(eng) is True


def test_select_voice_deterministic_mapping() -> None:
    assert select_kokoro_voice("Warm gentle female narrator") == "af_heart"
    assert select_kokoro_voice("Expressive sharp dramatic female lead") == "af_bella"
    assert select_kokoro_voice("Quiet breathy noir female whisper") == "af_nicole"
    assert select_kokoro_voice("Young bright cheerful girl") == "af_sky"
    assert select_kokoro_voice("Crisp British female narrator") == "bf_emma"
    assert select_kokoro_voice("Warm melodic British lady") == "bf_isabella"
    assert select_kokoro_voice("Gravelly street-smart noir detective") == "am_adam"
    assert select_kokoro_voice("Warm friendly young male friend") == "am_michael"
    assert select_kokoro_voice("Cold commanding mob boss baritone") == "am_onyx"
    assert select_kokoro_voice("Aristocratic British gentleman") == "bm_george"
    assert select_kokoro_voice("Dry sardonic British butler") == "bm_lewis"

    # Explicit voice overrides & tokens
    assert select_kokoro_voice("voice:am_adam Soft narrator") == "am_adam"
    assert select_kokoro_voice("Use bf_isabella for this scene") == "bf_isabella"
    assert select_kokoro_voice("Calm tone", voice_override="bm_lewis") == "bm_lewis"
    assert select_kokoro_voice("", speaker="British Butler") == "bm_george"


def test_synthesize_speech_local_kokoro_onnx_and_torch_kpipeline(
    monkeypatch, tmp_path: Path
) -> None:
    onnx_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    onnx_file.write_bytes(b"onnx")
    voices_file.write_bytes(b"bin")
    eng = EngineConfig(
        id="kokoro-local",
        name="Kokoro Local",
        role="tts",
        adapter="kokoro_tts",
        extra={"model_path": str(onnx_file), "voices_path": str(voices_file)},
    )
    samples = _make_sine_float32(0.35, 24000, freq=420.0)
    onnx_calls: list[dict[str, Any]] = []

    class FakeKokoroOnnx:
        def __init__(self, mpath: str, vpath: str) -> None:
            self.mpath = mpath
            self.vpath = vpath

        def create(self, text: str, *, voice: str, speed: float, lang: str):
            onnx_calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            return samples, 24000

    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=FakeKokoroOnnx))
    monkeypatch.setitem(sys.modules, "kokoro", None)

    adapter = KokoroTTSAdapter()
    res = adapter.synthesize_speech(
        eng,
        "No sudden moves.",
        instruct="Aristocratic British gentleman, dry wit",
        speed=1.1,
    )
    assert res["mime_type"] == "audio/wav"
    assert res["model"] == KOKORO_DEFAULT_MODEL
    assert res["voice"] == "bm_lewis"
    assert onnx_calls[0]["lang"] == "en-gb"
    pcm, sr, nch, sw = _decode_pcm16(res["audio_bytes"])
    assert sr == 24000
    assert nch == 1
    assert sw == 2
    assert abs(res["duration_sec"] - 0.35) < 0.02
    assert float(np.sqrt(np.mean(pcm**2))) > 0.1

    # Now test PyTorch kokoro.KPipeline path with tensor-like chunk wrapper
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    torch_calls: list[dict[str, Any]] = []

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class FakeKPipeline:
        def __init__(self, lang_code: str, device: str | None = None) -> None:
            torch_calls.append({"lang_code": lang_code, "device": device})

        def __call__(self, text: str, *, voice: str, speed: float):
            torch_calls.append({"text": text, "voice": voice, "speed": speed})
            yield ("gs", "ps", FakeTensor(samples[:4200]))
            yield ("gs2", "ps2", FakeTensor(samples[4200:]))

    monkeypatch.setitem(sys.modules, "kokoro", types.SimpleNamespace(KPipeline=FakeKPipeline))
    res_pt = adapter.synthesize_speech(
        eng,
        "Hold the door!",
        instruct="Gravelly noir detective",
    )
    assert res_pt["voice"] == "am_adam"
    assert torch_calls[0]["lang_code"] == "a"
    pcm_pt, sr_pt, nch_pt, _ = _decode_pcm16(res_pt["audio_bytes"])
    assert sr_pt == 24000
    assert nch_pt == 1
    assert pcm_pt.size == samples.size


def test_kokoro_http_sidecar_probe_and_playback_cache_parity(
    monkeypatch, tmp_path: Path
) -> None:
    captured_requests: list[dict[str, Any]] = []
    tone_samples = _make_sine_float32(0.4, 24000, freq=260.0) + _make_sine_float32(
        0.4, 24000, freq=1700.0
    )
    tone_wav, _ = encode_pcm16_wav(tone_samples, 24000)

    class SidecarHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/audio/voices":
                body = json.dumps({"voices": ["af_heart", "am_adam", "bf_emma"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "kokoro-82m"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/audio/speech":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            captured_requests.append(
                {"payload": payload, "auth": self.headers.get("Authorization")}
            )
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.end_headers()
            self.wfile.write(tone_wav)

    server = ThreadingHTTPServer(("127.0.0.1", 0), SidecarHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("KOKORO_TEST_KEY", "sidecar-secret")
        cfg_path = tmp_path / "studio.yaml"
        local_cfg = tmp_path / "studio.local.yaml"
        projects_dir = tmp_path / "projects"
        cfg_path.write_text(
            "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
            "engines:\n"
            "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n"
            "  - id: kokoro-sidecar\n    name: Kokoro Sidecar\n    role: tts\n    adapter: kokoro_tts\n"
            f"    enabled: true\n    endpoint: http://127.0.0.1:{port}\n"
            "    api_key_env: KOKORO_TEST_KEY\n",
            encoding="utf-8",
        )
        app = create_app(config_path=cfg_path, local_config_path=local_cfg, projects_dir=projects_dir)
        client = TestClient(app)

        probe_res = client.post("/api/engines/kokoro-sidecar/probe")
        assert probe_res.status_code == 200
        assert probe_res.json()["probe"]["online"] is True
        assert probe_res.json()["probe"]["protocol"] == "http"
        assert "am_adam" in probe_res.json()["probe"]["inventory"]["voices"]

        create_res = client.post(
            "/api/projects",
            json={
                "slug": "kokoro-drama",
                "title": "Kokoro Drama",
                "page_count": 1,
                "initial_template": "turning_point_4panel",
            },
        )
        assert create_res.status_code == 201

        pjson_path = projects_dir / "kokoro-drama" / "project.json"
        pjson = json.loads(pjson_path.read_text(encoding="utf-8"))
        pjson["cast"] = {
            "rue": {
                "id": "rue",
                "name": "Rue",
                "voice_description": "Gravelly noir detective",
            }
        }
        pjson["pages"][0]["slots"]["s1"]["balloons"] = [
            {"speaker": "Rue", "text": "Drop the briefcase!", "style": "shout"},
            {"speaker": "Rue", "text": "Footsteps upstairs...", "style": "whisper"},
        ]
        pjson_path.write_text(json.dumps(pjson), encoding="utf-8")

        script_before = client.get("/api/projects/kokoro-drama/playback/script")
        assert script_before.status_code == 200
        sdata = script_before.json()
        assert sdata["tts_model"] == KOKORO_DEFAULT_MODEL
        beats = sdata["beats"]
        assert len(beats) == 2
        assert all(b["cached"] is False for b in beats)
        assert all(b["voice"] == "am_adam" for b in beats)

        synth_res = client.post(
            "/api/projects/kokoro-drama/playback/synthesize",
            json={"beat_ids": [beats[0]["beat_id"], beats[1]["beat_id"]]},
        )
        assert synth_res.status_code == 200
        synth_body = synth_res.json()
        assert synth_body["engine_id"] == "kokoro-sidecar"
        assert synth_body["model"] == KOKORO_DEFAULT_MODEL
        assert synth_body["voice"] == "am_adam"
        assert synth_body["fallback_mode"] is None
        assert len(captured_requests) == 2
        assert captured_requests[0]["auth"] == "Bearer sidecar-secret"
        assert captured_requests[0]["payload"]["model"] == "kokoro"
        assert captured_requests[0]["payload"]["voice"] == "am_adam"

        # DSP applied cleanly: shout & whisper WAVs differ and match cache keys in script
        shout_wav = client.get(synth_body["results"][0]["audio_url"]).content
        whisper_wav = client.get(synth_body["results"][1]["audio_url"]).content
        pcm_sh, _, _, _ = _decode_pcm16(shout_wav)
        pcm_wh, _, _, _ = _decode_pcm16(whisper_wav)
        assert float(np.max(np.abs(pcm_sh))) > float(np.max(np.abs(pcm_wh)))

        # Cache-key parity: GET /playback/script must immediately report cached=True + valid audio_url
        script_after = client.get("/api/projects/kokoro-drama/playback/script").json()
        assert all(b["cached"] is True for b in script_after["beats"])
        assert script_after["beats"][0]["cache_key"] == synth_body["results"][0]["cache_key"]
        assert script_after["beats"][0]["audio_url"] == synth_body["results"][0]["audio_url"]

        # Second synthesize hits disk cache without calling HTTP sidecar again
        synth_again = client.post(
            "/api/projects/kokoro-drama/playback/synthesize",
            json={"beat_id": beats[0]["beat_id"]},
        )
        assert synth_again.status_code == 200
        assert synth_again.json()["cached"] is True
        assert len(captured_requests) == 2

        # Voice preview endpoint exposes voice/engine_id/model cleanly
        prev_res = client.post(
            "/api/projects/kokoro-drama/playback/voice-preview",
            json={"text": "Checking preview voice", "cast_id": "rue", "style": "speech"},
        )
        assert prev_res.status_code == 200
        prev_json = prev_res.json()
        assert prev_json["voice"] == "am_adam"
        assert prev_json["engine_id"] == "kokoro-sidecar"
        assert prev_json["model"] == KOKORO_DEFAULT_MODEL
    finally:
        server.shutdown()
        server.server_close()


def test_tts_precedence_and_fallback_chain_determinism(monkeypatch, tmp_path: Path) -> None:
    sample_wav, _ = encode_pcm16_wav(_make_sine_float32(0.25), 24000)

    def _make_cfg(yaml_text: str, name: str) -> ConfigManager:
        cpath = tmp_path / f"{name}.yaml"
        lpath = tmp_path / f"{name}.local.yaml"
        cpath.write_text(yaml_text, encoding="utf-8")
        return ConfigManager(cpath, lpath)

    reg = EngineRegistry()
    proj_dir = tmp_path / "proj1"
    proj_dir.mkdir(parents=True)

    # 1. Tiiny configured and errors, NO explicit kokoro_tts engine, even with local runtime available -> browser_speech
    monkeypatch.setattr(kokoro_tts, "is_local_runtime_available", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        tiiny.TiinyAdapter,
        "synthesize_speech",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Tiiny offline")),
    )
    cfg_tiiny_only = _make_cfg(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: tiiny-1\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n"
        "    enabled: true\n    endpoint: http://127.0.0.1:8080\n",
        "tiiny_only",
    )
    res_preserved = synthesize_text_cached(
        project_slug="demo",
        project_dir=proj_dir,
        text="Preserved fallback check.",
        instruct="Calm narrator",
        config_manager=cfg_tiiny_only,
        engine_registry=reg,
    )
    assert res_preserved["fallback_mode"] == "browser_speech"
    assert res_preserved["audio_url"] is None

    # 2. Tiiny configured and errors WITH an explicit enabled kokoro_tts engine -> falls back to Kokoro WAV
    monkeypatch.setattr(
        KokoroTTSAdapter,
        "synthesize_speech",
        lambda self, engine, text, **kw: {
            "audio_bytes": sample_wav,
            "mime_type": "audio/wav",
            "duration_sec": 0.25,
            "model": KOKORO_DEFAULT_MODEL,
            "voice": kw.get("voice") or "af_heart",
        },
    )
    cfg_both = _make_cfg(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: tiiny-1\n    name: Tiiny\n    role: both\n    adapter: tiiny_ai\n"
        "    enabled: true\n    endpoint: http://127.0.0.1:8080\n"
        "  - id: kokoro-1\n    name: Kokoro\n    role: tts\n    adapter: kokoro_tts\n"
        "    enabled: true\n",
        "both_engines",
    )
    res_fb = synthesize_text_cached(
        project_slug="demo",
        project_dir=proj_dir,
        text="Fallback to Kokoro.",
        instruct="Crisp British female narrator",
        config_manager=cfg_both,
        engine_registry=reg,
    )
    assert res_fb["fallback_mode"] is None
    assert res_fb["engine_id"] == "kokoro-1"
    assert res_fb["model"] == KOKORO_DEFAULT_MODEL
    assert res_fb["voice"] == "bf_emma"
    assert res_fb["audio_url"] is not None

    # 3. Explicit requested_engine_id routes strictly to kokoro-1 even if Tiiny succeeds
    monkeypatch.setattr(
        tiiny.TiinyAdapter,
        "synthesize_speech",
        lambda *_a, **_kw: {
            "audio_bytes": sample_wav,
            "mime_type": "audio/wav",
            "duration_sec": 0.25,
            "model": tiiny.TIINY_TTS_VOICEDESIGN_MODEL,
        },
    )
    res_req_kokoro = synthesize_text_cached(
        project_slug="demo",
        project_dir=proj_dir,
        text="Explicit Kokoro route.",
        instruct="Gravelly detective",
        config_manager=cfg_both,
        engine_registry=reg,
        requested_engine_id="kokoro-1",
    )
    assert res_req_kokoro["engine_id"] == "kokoro-1"
    assert res_req_kokoro["model"] == KOKORO_DEFAULT_MODEL
    assert res_req_kokoro["voice"] == "am_adam"

    # 4. No tiiny_ai configured + no kokoro_tts configured + local runtime ready -> activates kokoro-local
    cfg_none = _make_cfg(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: blueprint-local\n    name: Blueprint\n    role: image\n    adapter: blueprint\n    enabled: true\n",
        "no_tts",
    )
    proj_dir_2 = tmp_path / "proj2"
    proj_dir_2.mkdir(parents=True)
    res_local = synthesize_text_cached(
        project_slug="demo2",
        project_dir=proj_dir_2,
        text="Zero-config local Kokoro.",
        instruct="Warm female voice",
        config_manager=cfg_none,
        engine_registry=reg,
    )
    assert res_local["fallback_mode"] is None
    assert res_local["engine_id"] == "kokoro-local"
    assert res_local["model"] == KOKORO_DEFAULT_MODEL
    assert res_local["voice"] == "af_heart"

    # Script builder without config_manager matches local runtime key when local runtime is available
    proj_state = ProjectState(
        slug="demo2",
        title="Demo 2",
        pages=[
            Page(
                page_number=1,
                template_id="turning_point_4panel",
                slots={
                    "s1": Slot(
                        slot_id="s1",
                        panel_id="p1_s1",
                        balloons=[Balloon(speaker="Hero", text="Zero-config local Kokoro.")],
                    ),
                    "s2": Slot(slot_id="s2", panel_id="p1_s2"),
                    "s3": Slot(slot_id="s3", panel_id="p1_s3"),
                    "s4": Slot(slot_id="s4", panel_id="p1_s4"),
                },
            )
        ],
    )
    script_no_cfg = build_playback_script(proj_state, proj_dir_2)
    assert script_no_cfg["tts_model"] == KOKORO_DEFAULT_MODEL
    assert script_no_cfg["beats"][0]["voice"] == "af_heart"


def test_auto_cast_project_voices_accepts_openrouter_writer(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    store = ProjectStore(projects_dir)
    proj = store.create_project(slug="or-cast", title="OpenRouter Cast")
    proj.cast["kai"] = CastMember(id="kai", name="Kai", canonical_hair_lock="silver hair")
    store.save_project(proj)

    cfg_path = tmp_path / "studio.yaml"
    local_cfg = tmp_path / "studio.local.yaml"
    cfg_path.write_text(
        "server:\n  host: 127.0.0.1\n  port: 8090\n  projects_dir: ./projects\n"
        "engines:\n"
        "  - id: or-writer\n    name: OpenRouter\n    role: writer\n    adapter: openrouter\n"
        "    enabled: true\n    default_model: openai/gpt-4o-mini\n",
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(cfg_path, local_cfg)
    reg = EngineRegistry()
    seen_adapters: list[str] = []

    class FakeOpenRouterWriter:
        adapter_type = "openrouter"

        def probe(self, engine: EngineConfig):
            raise NotImplementedError

        def chat(self, engine: EngineConfig, messages, **kwargs):
            del messages, kwargs
            seen_adapters.append(engine.id)
            return {
                "model": engine.default_model,
                "content": json.dumps(
                    {
                        "narrator_voice_description": "Velvet midnight detective narrator.",
                        "cast": {"kai": "Crisp cool tenor with steady poise."},
                    }
                ),
            }

    reg.register_writer_adapter("openrouter", FakeOpenRouterWriter())
    res = auto_cast_project_voices(
        slug="or-cast",
        project_store=store,
        config_manager=cfg_mgr,
        engine_registry=reg,
        overwrite=True,
    )
    assert res["ok"] is True
    assert seen_adapters == ["or-writer"]
    assert res["model"] == "openai/gpt-4o-mini"
    assert res["narrator_voice_description"] == "Velvet midnight detective narrator."
    assert res["cast_voices"]["kai"] == "Crisp cool tenor with steady poise."

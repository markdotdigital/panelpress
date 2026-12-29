"""Wave 14 tests: Unified Issue Diagnostics & Continuity REST endpoint + MCP parity,
JobManager per-slug listing, SANA 1.5 open-model registry & Diffusers worker
quantization / CPU offload / in-memory from_pipe conversion."""

from __future__ import annotations

import asyncio
import sys
import threading
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from panelpress.adapters.cloud_image import resolve_provider_model_id
from panelpress.app import create_app
from panelpress.diffusers_worker import (
    DEFAULT_OPEN_DIFFUSERS_MODELS,
    TorchDiffusersBackend,
    build_worker_parser,
    resolve_worker_model_defaults,
)
from panelpress.jobs import JobManager
from panelpress.mcp_server import PanelPressMCPServer
from panelpress.model_registry import get_model_registry
from panelpress.models import (
    Balloon,
    CastMember,
    ContinuityState,
    LocationProfile,
    PageCriticIssue,
    PageCriticReport,
    PanelRender,
    SfxItem,
    VlmQaReport,
)


def _seed_test_image(path: Path, color: tuple[int, int, int] = (40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), color).save(path, format="PNG")


def test_wave14_diagnostics_endpoint_draft_attention_ready_and_edge_cases(
    tmp_path: Path,
) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        # Health exposes Wave 14 capability flags
        health = client.get("/api/health").json()
        assert health["capabilities"]["issue_diagnostics_cockpit"] is True
        assert health["capabilities"]["open_diffusers_quantization"] is True

        # Non-existent & invalid slug edge cases
        assert client.get("/api/projects/does-not-exist/diagnostics").status_code == 404
        assert client.get("/api/projects/bad..slug/diagnostics").status_code == 400

        # Create draft project with 0 renders, 1 cast member (no sheet), 1 location (no sheet)
        cr = client.post(
            "/api/projects",
            json={
                "slug": "wave14-diag-demo",
                "title": "Zero Meridian",
                "subtitle": "Issue #15",
                "initial_template": "vertical_drop_3panel",
                "page_count": 1,
                "include_covers": False,
                "style_preset": "vaporwave_dreamscape",
            },
        )
        assert cr.status_code == 201

        store = app.state.project_store
        proj = store.get_project("wave14-diag-demo")
        proj.cast["nova"] = CastMember(
            id="nova",
            name="Nova",
            voice_engine_id="local-chatterbox",
            voice_id="af_heart",
        )
        proj.locations["spire"] = LocationProfile(
            id="spire",
            name="Meridian Spire",
            ambient_mood="cyber_hum",
        )
        proj.continuity = ContinuityState(
            current_time_of_day="midnight",
            weather="neon rain",
            active_location_id="spire",
            character_states={"nova": "holding brass key"},
            plot_facts=["Relay tower locked down", "Vex arrived on platform 9"],
            last_updated_page=1,
        )
        store.save_project(proj)

        # 1. Draft state diagnostics
        r_draft = client.get("/api/projects/wave14-diag-demo/diagnostics")
        assert r_draft.status_code == 200
        d1 = r_draft.json()
        assert d1["ok"] is True
        assert d1["status"] == "draft"
        assert d1["cast_sheets"] == "0/1"
        assert d1["location_sheets"] == "0/1"
        assert d1["slots_rendered"] == "0/3"
        assert d1["readiness_score"] < 60
        codes1 = {it["code"] for it in d1["issues"]}
        assert "missing_cast_sheets" in codes1
        assert "missing_location_sheets" in codes1
        assert "slot_unrendered" in codes1
        assert d1["continuity"]["current_time_of_day"] == "midnight"
        assert d1["continuity"]["plot_facts_count"] == 2

        # 2. Partially rendered with OCR baked-text warning + failing critic + active job
        pdir = store.project_dir("wave14-diag-demo")
        _seed_test_image(pdir / "renders" / "r1.png")
        proj = store.get_project("wave14-diag-demo")
        s1 = proj.pages[0].slots["s1"]
        s1.renders.append(
            PanelRender(
                render_id="r1",
                image_path="renders/r1.png",
                width=512,
                height=512,
                seed=42,
                engine_id="blueprint-local",
                qa_report=VlmQaReport(
                    passed=True,
                    score=88,
                    ocr_baked_text_detected=True,
                    ocr_detected_texts=["RE", "SIGN"],
                ),
            )
        )
        s1.active_render_id = "r1"
        s1.balloons.append(Balloon(id="b1", speaker="Nova", text="Hold steady!"))
        proj.pages[0].critic_report = PageCriticReport(
            passed=False,
            score=72,
            issues=[
                PageCriticIssue(
                    code="ocr_warning",
                    severity="warning",
                    slot_id="s1",
                    message="Baked text detected",
                )
            ],
        )
        store.save_project(proj)

        # Submit an active background job & verify JobManager.list_for_slug surfaces it first
        gate = threading.Event()
        mgr = app.state.job_manager if hasattr(app.state, "job_manager") else None
        if mgr is None:
            from panelpress.jobs import get_job_manager

            mgr = get_job_manager(app)
        mgr.submit(
            "job_wave14_done",
            meta={"kind": "render_slot", "slug": "wave14-diag-demo", "slot_id": "s1"},
            fn=lambda _ev: {"done": True},
        )
        mgr.submit(
            "job_wave14_live",
            meta={
                "kind": "auto_polish",
                "slug": "wave14-diag-demo",
                "page_number": 1,
                "stage": "healing_ocr",
                "detail": "Healing s1 OCR text",
            },
            fn=lambda ev: {"ok": True} if gate.wait(timeout=2.0) or ev.is_set() else {},
        )

        try:
            r_mid = client.get("/api/projects/wave14-diag-demo/diagnostics")
            assert r_mid.status_code == 200
            d2 = r_mid.json()
            assert d2["status"] == "needs_attention"
            assert d2["ocr_warning_count"] == 1
            assert d2["pages"][0]["ocr_warnings"] == 1
            assert d2["pages"][0]["critic_score"] == 72
            assert d2["pages"][0]["critic_passed"] is False
            codes2 = {it["code"] for it in d2["issues"]}
            assert "ocr_baked_text" in codes2
            assert "page_critic_attention" in codes2
            assert d2["active_jobs"][0]["job_id"] == "job_wave14_live"
            assert d2["active_jobs"][0]["status"] == "running"
            assert "_cancel_event" not in d2["active_jobs"][0]
            assert "result" not in d2["active_jobs"][0]
        finally:
            gate.set()

        # 3. Ready state: all cast/loc sheets present, all slots rendered & clean QA, composited, clean critic
        _seed_test_image(pdir / "renders" / "r2.png")
        _seed_test_image(pdir / "renders" / "r3.png")
        _seed_test_image(pdir / "pages" / "page_001.png")
        (pdir / "exports").mkdir(parents=True, exist_ok=True)
        (pdir / "exports" / "motion_comic.mp4").write_bytes(b"ftypmp42")
        proj = store.get_project("wave14-diag-demo")
        proj.cast["nova"].sheet_paths = ["cast/nova_sheet.png"]
        proj.locations["spire"].sheet_paths = ["locations/spire_sheet.png"]
        proj.pages[0].slots["s1"].renders[0].qa_report = VlmQaReport(
            passed=True, score=98, ocr_baked_text_detected=False
        )
        for sid, rid, seed_val in (("s2", "r2", 99), ("s3", "r3", 101)):
            proj.pages[0].slots[sid].renders.append(
                PanelRender(
                    render_id=rid,
                    image_path=f"renders/{rid}.png",
                    width=512,
                    height=512,
                    seed=seed_val,
                    engine_id="blueprint-local",
                    qa_report=VlmQaReport(passed=True, score=96, ocr_baked_text_detected=False),
                )
            )
            proj.pages[0].slots[sid].active_render_id = rid
        proj.pages[0].composite_path = "pages/page_001.png"
        proj.pages[0].critic_report = PageCriticReport(passed=True, score=98, issues=[])
        store.save_project(proj)

        r_ready = client.get("/api/projects/wave14-diag-demo/diagnostics")
        assert r_ready.status_code == 200
        d3 = r_ready.json()
        assert d3["status"] == "ready"
        assert d3["readiness_score"] >= 90
        assert d3["ocr_warning_count"] == 0
        assert d3["exports"]["video_exports_count"] == 1
        assert "motion_comic.mp4" in d3["exports"]["video_exports"]

        # 4. Zero-cast / zero-location edge case: no ZeroDivisionError
        cr_empty = client.post(
            "/api/projects",
            json={
                "slug": "wave14-empty-cast",
                "title": "Abstract Study",
                "initial_template": "full_bleed_splash_1panel",
                "page_count": 1,
                "include_covers": False,
            },
        )
        assert cr_empty.status_code == 201
        r_empty = client.get("/api/projects/wave14-empty-cast/diagnostics")
        assert r_empty.status_code == 200
        assert r_empty.json()["cast_sheets"] == "0/0"
        assert r_empty.json()["location_sheets"] == "0/0"


def test_wave14_diagnostics_regressions_sfx_order_and_ocr_gate(tmp_path: Path) -> None:
    """Regression coverage for:
    1) audio.sfx_cue_count counts kind=='sfx' beats (not nonexistent sfx_cues key),
    2) slot_unrendered severity is order-independent (s1 unrendered + s2 rendered -> s1 is error),
    3) OCR warning or failed QA prevents status=='ready' even when readiness_score >= 90,
    4) exports.video_export_items exposes reel + .srt/.vtt sidecars and issues_total."""
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "wave14-reg-demo",
                    "title": "Regression Test",
                    "initial_template": "vertical_drop_3panel",
                    "page_count": 1,
                    "include_covers": False,
                },
            ).status_code
            == 201
        )
        store = app.state.project_store
        pdir = store.project_dir("wave14-reg-demo")
        _seed_test_image(pdir / "renders" / "r2.png")

        # 1. s1 unrendered, s2 rendered -> s1 must still be severity=='error' (order-independent!)
        proj = store.get_project("wave14-reg-demo")
        proj.pages[0].slots["s2"].renders.append(
            PanelRender(
                render_id="r2",
                image_path="renders/r2.png",
                width=512,
                height=512,
                seed=2,
                engine_id="blueprint-local",
                qa_report=VlmQaReport(passed=True, score=96, ocr_baked_text_detected=False),
            )
        )
        proj.pages[0].slots["s2"].active_render_id = "r2"
        proj.pages[0].slots["s2"].sfx.append(SfxItem(text="CRACK!"))
        proj.pages[0].slots["s2"].sfx.append(SfxItem(text="ZAP!"))
        store.save_project(proj)

        d_partial = client.get("/api/projects/wave14-reg-demo/diagnostics").json()
        s1_issue = next(
            it for it in d_partial["issues"] if it["code"] == "slot_unrendered" and it["slot_id"] == "s1"
        )
        assert s1_issue["severity"] == "error"
        assert d_partial["audio"]["sfx_cue_count"] == 2
        assert d_partial["issues_total"] == len(d_partial["issues"])

        # 2. All 3 slots rendered & composited (score would be 95/100) BUT s1 has OCR warning ->
        #    MUST remain needs_attention, NEVER ready!
        _seed_test_image(pdir / "renders" / "r1.png")
        _seed_test_image(pdir / "renders" / "r3.png")
        _seed_test_image(pdir / "pages" / "page_001.png")
        (pdir / "exports").mkdir(parents=True, exist_ok=True)
        (pdir / "exports" / "wave14-reg-demo_episode_reel_landscape.mp4").write_bytes(b"ftypmp42")
        (pdir / "exports" / "wave14-reg-demo_episode_reel_landscape.vtt").write_text("WEBVTT\n\n")
        (pdir / "exports" / "wave14-reg-demo_episode_reel_landscape.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")

        proj = store.get_project("wave14-reg-demo")
        for sid, rid, has_ocr in (("s1", "r1", True), ("s3", "r3", False)):
            proj.pages[0].slots[sid].renders.append(
                PanelRender(
                    render_id=rid,
                    image_path=f"renders/{rid}.png",
                    width=512,
                    height=512,
                    seed=7,
                    engine_id="blueprint-local",
                    qa_report=VlmQaReport(
                        passed=True,
                        score=92,
                        ocr_baked_text_detected=has_ocr,
                        ocr_detected_texts=["RE"] if has_ocr else [],
                    ),
                )
            )
            proj.pages[0].slots[sid].active_render_id = rid
        proj.pages[0].composite_path = "pages/page_001.png"
        proj.pages[0].critic_report = PageCriticReport(passed=True, score=94, issues=[])
        store.save_project(proj)

        d_ocr = client.get("/api/projects/wave14-reg-demo/diagnostics").json()
        assert d_ocr["readiness_score"] >= 90
        assert d_ocr["ocr_warning_count"] == 1
        assert d_ocr["status"] == "needs_attention"
        items = d_ocr["exports"]["video_export_items"]
        assert len(items) == 1
        assert items[0]["is_reel"] is True
        assert items[0]["vtt_url"].endswith(".vtt")
        assert items[0]["srt_url"].endswith(".srt")


def test_wave14_mcp_get_project_diagnostics_parity(tmp_path: Path) -> None:
    app = create_app(
        config_path=tmp_path / "studio.yaml",
        local_config_path=tmp_path / "studio.local.yaml",
        projects_dir=tmp_path / "projects",
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/projects",
                json={
                    "slug": "wave14-mcp-diag",
                    "title": "MCP Diagnostics Parity",
                    "initial_template": "vertical_drop_3panel",
                    "page_count": 1,
                    "include_covers": False,
                },
            ).status_code
            == 201
        )

    async def _run() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        server = PanelPressMCPServer(
            lambda: httpx.AsyncClient(transport=transport, base_url="http://testserver")
        )
        try:
            res = await server.call_tool("get_project_diagnostics", {"slug": "wave14-mcp-diag"})
            assert res.get("isError") is not True
            import json

            return json.loads(res["content"][0]["text"])
        finally:
            await server.aclose()

    payload = asyncio.run(_run())
    assert payload["ok"] is True
    assert payload["slug"] == "wave14-mcp-diag"
    # Legacy MCP keys preserved
    for key in ("cast_sheets", "slots_rendered", "slots_qa_passed", "pages", "audio", "exports"):
        assert key in payload
    # New Wave 14 keys surfaced via MCP
    for key in ("readiness_score", "status", "location_sheets", "ocr_warning_count", "continuity", "active_jobs", "issues"):
        assert key in payload


def test_wave14_job_manager_list_for_slug_isolates_and_orders() -> None:
    mgr = JobManager()
    gate = threading.Event()
    mgr.submit("j_other", meta={"kind": "render_slot", "slug": "other-slug"}, fn=lambda _e: {"ok": 1})
    mgr.submit("j_done", meta={"kind": "render_slot", "slug": "target-slug"}, fn=lambda _e: {"ok": 1})
    mgr.submit(
        "j_running",
        meta={"kind": "export_episode_reel", "slug": "target-slug"},
        fn=lambda ev: {"ok": 1} if gate.wait(timeout=2.0) or ev.is_set() else {},
    )
    try:
        items = mgr.list_for_slug("target-slug")
        assert [it["job_id"] for it in items] == ["j_running", "j_done"]
        running_only = mgr.list_for_slug("target-slug", include_recent=False)
        assert [it["job_id"] for it in running_only] == ["j_running"]
    finally:
        gate.set()


def test_wave14_diffusers_worker_sana_quantize_and_from_pipe_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SANA 1.5 registered in model_registry.yaml and worker defaults
    reg = get_model_registry()
    sana_entry = reg.get("sana_1_5_1600m")
    assert sana_entry is not None
    assert sana_entry.provider_model_id == "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    assert (
        resolve_provider_model_id("sana_1_5_1600m", adapter="openai_image", default_model="")
        == "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    )
    assert "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers" in DEFAULT_OPEN_DIFFUSERS_MODELS
    sana_defaults = resolve_worker_model_defaults("Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers")
    assert sana_defaults["steps"] == 20
    assert sana_defaults["cfg"] == 4.5

    # CLI flags & invalid quantization fail-fast (python -O safe)
    parsed = build_worker_parser().parse_args(
        ["--quantize", "nf4", "--cpu-offload", "--evict-cache-on-swap", "--min-cache-free-gb", "3.5"]
    )
    assert parsed.quantize == "nf4"
    assert parsed.cpu_offload is True
    assert parsed.evict_cache_on_swap is True
    assert parsed.min_cache_free_gb == 3.5

    with pytest.raises(ValueError, match="Unsupported quantization mode"):
        TorchDiffusersBackend(quantization="fp2_bogus")

    # Mock diffusers + torch to verify SANA routing, in-memory from_pipe t2i->inpaint reuse,
    # and quantization_config / cpu_offload wiring without GPU hardware.
    events: list[str] = []

    class _FakePipe:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.device = "cpu"
            self.offloaded = False

        def to(self, dev: str) -> _FakePipe:
            self.device = dev
            events.append(f"to:{self.tag}:{dev}")
            return self

        def enable_model_cpu_offload(self) -> None:
            self.offloaded = True
            events.append(f"cpu_offload:{self.tag}")

    class _FakeSanaPipeline:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakePipe:
            events.append(f"sana_load:{model_id}:q={'quantization_config' in kwargs}")
            return _FakePipe("SanaPipeline")

    class _FakeAutoInpaint:
        @classmethod
        def from_pipe(cls, pipe: _FakePipe) -> _FakePipe:
            events.append(f"inpaint_from_pipe:{pipe.tag}")
            return _FakePipe("InpaintFromPipe")

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakePipe:
            events.append(f"inpaint_from_pretrained:{model_id}")
            return _FakePipe("InpaintFromPretrained")

    class _FakePQC:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.SanaPipeline = _FakeSanaPipeline  # type: ignore[attr-defined]
    fake_diffusers.AutoPipelineForInpainting = _FakeAutoInpaint  # type: ignore[attr-defined]
    fake_diffusers.PipelineQuantizationConfig = _FakePQC  # type: ignore[attr-defined]
    fake_diffusers.DiffusionPipeline = _FakeSanaPipeline  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    fake_torch.backends = types.SimpleNamespace(mps=None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cache_dir = tmp_path / "hf_cache"
    backend = TorchDiffusersBackend(
        default_model="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        cache_dir=cache_dir,
        device="cuda",
        quantization="nf4",
        cpu_offload=True,
        evict_cache_on_swap=True,
        min_cache_free_gb=0.0,
    )
    snap0 = backend.status_snapshot()
    assert snap0["quantization"] == "nf4"
    assert snap0["cpu_offload"] is True

    # 1. Load SANA with quantization + cpu_offload
    pipe1, dev1, _ = backend._load_pipeline_locked(
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers", "t2i"
    )
    assert dev1 == "cuda"
    assert pipe1.offloaded is True
    assert "sana_load:Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers:q=True" in events
    assert "cpu_offload:SanaPipeline" in events

    # 2. Same model switched to inpaint reuses in-memory weights via from_pipe (no disk reload!)
    pipe2, _, _ = backend._load_pipeline_locked(
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers", "inpaint"
    )
    assert pipe2.tag == "InpaintFromPipe"
    assert "inpaint_from_pipe:SanaPipeline" in events

    # 3. Different model evicts old hub cache directory + unreferenced shared hub/blobs & xet
    #    while preserving blobs still referenced by another cached model snapshot
    old_cache = cache_dir / "hub" / "models--Efficient-Large-Model--SANA1.5_1.6B_1024px_diffusers"
    snap_old = old_cache / "snapshots" / "rev1"
    snap_old.mkdir(parents=True, exist_ok=True)
    shared_blobs = cache_dir / "hub" / "blobs"
    shared_blobs.mkdir(parents=True, exist_ok=True)
    orphan_blob = shared_blobs / "blob_sana_orphan"
    orphan_blob.write_bytes(b"sana-weights")
    (snap_old / "model.safetensors").symlink_to(orphan_blob)

    kept_cache = cache_dir / "hub" / "models--other--kept-model" / "snapshots" / "rev1"
    kept_cache.mkdir(parents=True, exist_ok=True)
    kept_blob = shared_blobs / "blob_kept_shared"
    kept_blob.write_bytes(b"kept-weights")
    (kept_cache / "model.safetensors").symlink_to(kept_blob)

    xet_cache = cache_dir / "xet" / "chunk_dir"
    xet_cache.mkdir(parents=True, exist_ok=True)
    (xet_cache / "chunk.bin").write_bytes(b"xet-chunk")

    pipe3, _, _ = backend._load_pipeline_locked("cagliostrolab/animagine-xl-4.0", "inpaint")
    assert pipe3.tag == "InpaintFromPretrained"
    assert not old_cache.exists()
    assert not orphan_blob.exists()
    assert not (cache_dir / "xet").exists()
    assert kept_blob.exists()


def test_wave14_diffusers_worker_sharded_blobs_quantized_vae_and_warm_preserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real-world CUDA fixes caught on RunPod A40:
    1) Sharded hub/blobs/<2hex>/<hash> eviction deletes orphan blobs inside a shared 2-hex shard
       WITHOUT deleting sibling referenced blobs or .huggingface-shared-blobs marker.
    2) Quantized pipeline without cpu_offload moves unquantized VAE to CUDA while skipping quantized modules.
    3) Unsupported inpaint mode via from_pipe ValueError fails fast WITHOUT evicting the warm t2i pipeline.
    4) /dev/shm noexec detection sets USE_HUB_KERNELS=NO."""
    assert TorchDiffusersBackend._is_noexec_path(Path("/dev/shm/hf_cache")) is True

    moved: list[str] = []

    class _FakeSubmodule:
        def __init__(self, name: str, *, quantized: bool = False) -> None:
            self.name = name
            self.is_loaded_in_4bit = quantized
            self.device = "cuda" if quantized else "cpu"

        def parameters(self) -> list[Any]:
            return []

        def to(self, dev: str) -> _FakeSubmodule:
            if self.is_loaded_in_4bit:
                raise ValueError(".to is not supported for 4-bit models")
            self.device = dev
            moved.append(f"{self.name}->{dev}")
            return self

    class _FakeQuantPipe:
        def __init__(self) -> None:
            self.transformer = _FakeSubmodule("transformer", quantized=True)
            self.text_encoder = _FakeSubmodule("text_encoder", quantized=True)
            self.vae = _FakeSubmodule("vae", quantized=False)
            self.components = {
                "transformer": self.transformer,
                "text_encoder": self.text_encoder,
                "vae": self.vae,
            }

        def to(self, dev: str) -> _FakeQuantPipe:
            raise ValueError(".to is not supported for 4-bit models")

    class _FakeSanaLoader:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeQuantPipe:
            return _FakeQuantPipe()

    class _FakeAutoInpaintReject:
        @classmethod
        def from_pipe(cls, pipe: Any) -> Any:
            raise ValueError("AutoPipeline can't find a pipeline linked to SanaPipeline")

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Any:
            raise AssertionError("Should fail fast without evicting or calling from_pretrained")

    class _FakePQC:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.SanaPipeline = _FakeSanaLoader  # type: ignore[attr-defined]
    fake_diffusers.AutoPipelineForInpainting = _FakeAutoInpaintReject  # type: ignore[attr-defined]
    fake_diffusers.PipelineQuantizationConfig = _FakePQC  # type: ignore[attr-defined]
    fake_diffusers.DiffusionPipeline = _FakeSanaLoader  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    fake_torch.backends = types.SimpleNamespace(mps=None)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cache_dir = tmp_path / "hf_sharded_cache"
    backend = TorchDiffusersBackend(
        default_model="Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        cache_dir=cache_dir,
        device="cuda",
        quantization="nf4",
        cpu_offload=False,
        evict_cache_on_swap=True,
        min_cache_free_gb=0.0,
    )

    # 1. Quantized pipeline without cpu_offload moves ONLY unquantized VAE to cuda
    pipe, dev, _ = backend._load_pipeline_locked(
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers", "t2i"
    )
    assert dev == "cuda"
    assert pipe.vae.device == "cuda"
    assert moved == ["vae->cuda"]

    # 2. Unsupported inpaint raises ValueError WITHOUT evicting warm t2i pipeline
    with pytest.raises(ValueError, match="does not support inpaint mode"):
        backend._load_pipeline_locked(
            "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers", "inpaint"
        )
    assert backend._pipeline is pipe
    assert backend._loaded_model_id == "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"

    # 3. Sharded hub/blobs/<2hex>/<sha> eviction preserves sibling referenced blob & marker!
    hub_root = cache_dir / "hub"
    shared_blobs = hub_root / "blobs"
    shard_01 = shared_blobs / "01"
    shard_ff = shared_blobs / "ff"
    shard_01.mkdir(parents=True, exist_ok=True)
    shard_ff.mkdir(parents=True, exist_ok=True)
    marker = shared_blobs / ".huggingface-shared-blobs"
    marker.write_text("v1")

    orphan_same_shard = shard_01 / "01aaaa_orphan"
    orphan_same_shard.write_bytes(b"orphan1")
    kept_same_shard = shard_01 / "01bbbb_kept"
    kept_same_shard.write_bytes(b"kept1")
    orphan_own_shard = shard_ff / "ffcccc_orphan"
    orphan_own_shard.write_bytes(b"orphan2")

    old_snap = hub_root / "models--org--evict-me" / "snapshots" / "rev1"
    old_snap.mkdir(parents=True, exist_ok=True)
    (old_snap / "a.bin").symlink_to(orphan_same_shard)
    (old_snap / "b.bin").symlink_to(orphan_own_shard)

    kept_snap = hub_root / "models--org--keep-me" / "snapshots" / "rev1"
    kept_snap.mkdir(parents=True, exist_ok=True)
    (kept_snap / "k.bin").symlink_to(kept_same_shard)

    backend._evict_model_cache_locked("org/evict-me")
    assert marker.is_file(), ".huggingface-shared-blobs marker must be preserved"
    assert kept_same_shard.is_file(), "Sibling referenced blob in shared 2-hex shard must survive"
    assert not orphan_same_shard.exists()
    assert not orphan_own_shard.exists()
    assert not shard_ff.exists(), "Empty shard directory should be pruned"

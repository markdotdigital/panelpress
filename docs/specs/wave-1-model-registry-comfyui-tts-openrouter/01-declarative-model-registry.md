# 01 — Declarative Model Capability Registry & Foundation Contracts

**Navigation:** [00 — Overview & Market Matrix](00-overview-and-market-matrix.md) | [02 — ComfyUI Adapter & Workflows](02-comfyui-adapter-and-workflows.md) | [03 — Kokoro-82M TTS & OpenRouter VLM](03-kokoro-tts-and-openrouter-vlm.md)  
**Milestone Ownership:** `M1: Foundation Registry + Schema Contracts`

---

## 1. Current Codebase Inventory (Exact Audit Across All Wave 1 Touchpoints)

| File | Symbol / Lines | Hardcoded Knowledge | Migration Plan |
| :--- | :--- | :--- | :--- |
| `src/panelpress/approval_gate.py` | `expected_model_footprint_gb` (L206–225) | `if/elif` GiB VRAM/RAM table (`minimax_h3` 26GB, `flux_2_dev` 18GB, `krea_2` 16GB, `flux_3_klein` 10GB, `qwen_image_2.1` 12GB, `sdxl` 7GB, etc.) | Query `model_registry.resolve_model_capability(model)` -> `footprint_gb` / `min_vram_gb`, falling back to regex/default if unmatched |
| `src/panelpress/approval_gate.py` | `revoke_approval` (L675–681), `evaluate_node_eligibility` (L841–844), `sec_var` (L893) | Hardcoded adapter tuple `("draw_things_grpc", "tiiny_ai", "runpod_serverless", "openai_image", "blueprint")`, cloud lease check, `engine.secret_env` only | Add `"comfyui"` to image adapter revocation loop; derive image adapter set dynamically from `EngineRegistry` when passed; use `engine.api_key_env or engine.secret_env or "secret"` |
| `src/panelpress/model_manager.py` | `_RECOMMENDED_CHECKPOINT_SPECS` (L119–220), `_RECOMMENDED_LORA_SPECS` (L223–284), `CURATED_DRAWTHINGS_CATALOG` (L286–500), `CURATED_DRAWTHINGS_LORA_CATALOG` (L502–539) | ~420 lines of curated checkpoint/LoRA metadata dicts, genres/purpose tags, version tags | Seed `src/panelpress/data/model_registry.yaml` with full superset + keep backward-compatible views/helpers backed by registry |
| `src/panelpress/model_manager.py` | `_normalize_arch_group` (L586–614), `_infer_style_tags_and_purpose` (L617–665), `annotate_model_catalog_entry` (L668–770), `classify_model_family` (L872–898), `_is_tiiny_image_model` (L1139–1152) | `if/elif` chains for `flux` / `qwen_image` / `z_image` / `sdxl_anime` / `sdxl_general` / `sd15` / `video`, style tags, purpose tags, LoRA compatibility | Resolve via `resolve_model_capability()` first (inheriting `family`, `style_tags`, `purpose_tags`, `recommended_genres`, `min_vram_gb`, `max_refs`, `lora_format`, `prompt_syntax`), fallback to existing token rules for unknown models |
| `src/panelpress/model_manager.py` | `list_engine_models` / `load_engine_model` / `unload_engine_model` / `download_engine_model` / `media_type` (L1478–1485) | Branches on `draw_things_grpc`, `tiiny_ai`, `openai_image`, `runpod_serverless`; everything except `tiiny_ai`/`lm_studio` defaults `media_type` to `"image"` | Read generic `probe_res.inventory` or call `getattr(registry.get_image_adapter("comfyui"), "list_models", None)` without importing `comfyui.py` directly; set `media_type="text"` for `ollama`/`openai_compat`/`openrouter` and `"audio"` for `kokoro_tts` |
| `src/panelpress/adapters/base.py` & `registry.py` | `AdapterRenderRequest` (L90–115), `AdapterInpaintRequest` (L128–150), `EngineRegistry` (L193–229, L338–344) | No `explicit_knobs` tracking; `AdapterInpaintRequest` lacks `auto_align`; `EngineRegistry` lacks `_tts_adapters`, `role == "tts"`, and `ImportError` guards for M2/M3 | Add `explicit_knobs: set[str]` on both request dataclasses + `auto_align: bool = False` on `AdapterInpaintRequest`; add `_tts_adapters` + `register_tts_adapter`/`get_tts_adapter` + `role == "tts"` in `probe()` + `try/except ImportError` guards for `comfyui` and `kokoro_tts` |
| `src/panelpress/adapters/drawthings_client.py` | `remap_hf_model_id` (L607–626), `_REF_CAPABLE_MODEL_TOKENS` (L629–644), `_MODERN_DIT_TOKENS` (L646–668), `_pick_best_environment_model` (L681–695) | Token tuples & `if/elif` model selection | Hydrate from `model_registry` (`hf_aliases`, `supports_kontext`, `family`, `purpose_tags`) |
| `src/panelpress/adapters/drawthings_client.py` | `normalize_drawthings_knobs` (L698–1151) | ~450 lines of per-model `sampler`, `steps`, `cfg_scale`, `clip_skip`, `shift`, `hires_fix`, `resolution_dependent_shift`, LoRA step detection | Lookup `sampler_defaults` & `supports_kontext` / `negative_prompt_supported` from `model_registry` first, preserving exact return dict & explicit LoRA/caller override precedence |
| `src/panelpress/adapters/drawthings_client.py` | `compile_drawthings_prompt` (L1274–1853), `render_panel` / `inpaint_panel` (L2459–2765) | Booru vs prose prompt formatting (`<Picture N>`, `image N shows`), SDXL/FLUX LoRA filtering, Fooocus inpaint LoRA attach | Lookup `prompt_syntax`, `max_refs`, `lora_format` from `model_registry`, preserving all DrawThings prompt contracts |
| `src/panelpress/adapters/drawthings_grpc.py` | `PACK_MODEL_SPECS` (L1125–1400), ref/kontext checks (L2571–2610) | DrawThings-specific `.ckpt` companion metadata & ref-token checks | Keep `PACK_MODEL_SPECS` intact for DrawThings gRPC download/install, supplement `is_kontext_ref`/`is_native_multi_ref`/`is_illustrious_or_pony` from `model_registry` |
| `src/panelpress/charsheet_kit.py` | `QWEN_21_CHARSHEET_MODEL` (L15), `classify_charsheet_model` (L512–656), `detect_charsheet_warnings` (L659–715), `craft_charsheet_prompts` (L740–972) | Hardcoded `CharsheetModelCaps` per model (`danbooru` vs `natural_prose` vs `zimage_izt`, `supports_kontext`, `supports_ref_image`) | Consult `model_registry` (`prompt_syntax`, `supports_kontext`, `max_refs`, `recommended_genres`, `lora_format`) with exact `CharsheetModelCaps` output |
| `src/panelpress/render_service.py` | `_is_multi_ref_moodboard_model` (L546–562), `select_hybrid_chapter_model` (L565–690), `_compile_prompts` (L1054–1093), `_execute_candidate_render` (L1572–1576), `_resolve_auto_reference_model` (L1635–1706), `inpaint_slot` (L2029–2033), `build_cast_sheet_spec` (L2297–2340), `_find_reference_capable_engine` (L3053–3099), `render_location_sheet` (L3425–3441) | Hardcoded model token checks (`flux_3_klein`, `qwen_image_2.1`, `z_image_turbo`, `nova_anime_xl`, `wai_shuffle_noob`); `_compile_prompts` only compiles traits/`art_style` for `draw_things_grpc`; unconditional coercion to SDXL defaults shadows ComfyUI registry defaults | Populate `explicit_knobs` cleanly on `AdapterRenderRequest`/`AdapterInpaintRequest`; compile `prompt_syntax` (`booru_tags` vs `natural_prose` vs `hybrid_sdxl`), Cast Bible traits, and `art_style` for `comfyui` too; consult `model_registry` (`recommend_models`, `max_refs`, `supports_multi_ref`, `supports_kontext`) |
| `src/panelpress/chapter_runner.py` | `_get_installed_models` (L520), `_resolve_slot_model_for_job` (L549) | Returns `[eng.default_model]` and skips hybrid chapter model routing whenever `eng.adapter != "draw_things_grpc"` | Allow `comfyui` (via `list_engine_models` / `probe.models`) and `model_registry` hybrid routing when multi-checkpoint models are installed |
| `src/panelpress/style_presets.py` | `GENRE_STYLE_PRESETS` (L14–237), `_PRESET_ALIASES` | **Exactly 7** canonical presets (`color_shonen`, `bw_noir_manga`, `cyberpunk_hyperreal`, `vice_sunset_gta`, `horror_occult`, `whimsical_fantasy`, `slice_of_life_indie`) enforced by `test_genre_chrome_and_harmonize.py:68` | Map all 7 canonical `GENRE_STYLE_PRESETS` IDs + `_PRESET_ALIASES` + recommendation genres (`anime`, `manga_bw`, `photoreal`, `charsheet`, `environment`) in `model_registry` without changing the 7-preset count |
| `src/panelpress/qa_service.py` & `page_critic.py` & `render_service.py` | `_VLM_MODE_BY_ADAPTER`, `_PREFIX_TO_ADAPTER`, `_ADAPTER_PRIORITY`, fallback vision tokens (L597), `json_mode` checks (`qa_service.py` L767, L943, L2012, L2040), `real_vlm` check (`render_service.py` L2782) | Only recognizes `tiiny_ai`, `lm_studio`, `ollama`, `openai_compat`; `L597` misses `gpt-4o`/`claude`/`llama-4`/`pixtral`/`qwen3-vl` | Add `"openrouter": "openrouter_vlm"` to `_VLM_MODE_BY_ADAPTER`, `_PREFIX_TO_ADAPTER`, `_ADAPTER_PRIORITY`, all `json_mode` sites (`767, 943, 2012, 2040`), `real_vlm`, L597 vision tokens, and `showrunner.py` `_engine_probably_supports_vision` |
| `src/panelpress/showrunner.py` | `_engine_probably_supports_vision` (L7336–7350), hardcoded model recommendation prompt text (L7457), `tool_calls` parser (L7984–7991) | Hardcoded adapter/VLM checks & prose prompt hints; expects nested `{"id", "type": "function", "function": {"name", "arguments"}}` | Add `"openrouter"` to vision check; dynamically append genre-ranked installed recommendations when available; ensure `OpenAICompatAdapter`/`OpenRouterAdapter` emit exact nested `tool_calls` shape |
| `src/panelpress/audio_service.py` | `build_playback_script` (L699–708), `_select_tiiny_tts_engine`, `synthesize_text_cached` (L1035–1140), `auto_cast_project_voices` (L1159) | `build_playback_script` hardcodes `TIINY_TTS_VOICEDESIGN_MODEL`; `synthesize_text_cached` falls straight to `browser_speech`; `auto_cast_project_voices` omits `"openrouter"` | Align `build_playback_script` + `synthesize_text_cached` TTS cache key resolution; insert local Apache-2.0 **Kokoro-82M** tier safely preserving `test_audio_playback.py`; include `"openrouter"` (or `get_writer_adapter`) in `auto_cast_project_voices` |
| `src/panelpress/models.py` | `AdapterType` (L54–63), `EngineRole` (L53), `EngineConfig._validate_adapter_constraints` (L1076–1086) | Closed `Literal`s without `comfyui`, `openrouter`, `kokoro_tts` | Extend `AdapterType` and `EngineRole`, update `_validate_adapter_constraints` |
| `frontend/src/types/api.ts`, `EnginesDrawer.tsx`, `utils/slice3.ts`, `ProjectModal.tsx`, `CastBibleModal.tsx` | `AdapterType`, `ADAPTER_META`, `filterImageCheckpoints`, `pickDefaultImageEngineId`, `isImageModelId` (`CastBibleModal.tsx:84–89`) | Missing `comfyui`, `openrouter`, `kokoro_tts`; checkpoint sort ignores `recommendation_score`; `isImageModelId` omits `illustrious`/`pony`/`noob`/`ideogram`/`krea`/`ernie`/`hidream`/`minimax`/`gpt-image`/`gemini` | Update TS types, `ADAPTER_META`, `resolveAdapterSelectionDefaults`, recommendation badges/sorting, `isImageModelId`, then rebuild `src/panelpress/static/` |

---

## 2. Target Architecture — Declarative Model Capability Registry

**Deliverables:** `src/panelpress/model_registry.py` + `src/panelpress/data/model_registry.yaml`

### 2.1 Bundle File & Override Merge Order
1. **Bundled registry:** `src/panelpress/data/model_registry.yaml` (loaded via `importlib.resources` or `Path(__file__).resolve().parent / "data" / "model_registry.yaml"`).
2. **Optional user/studio override:**
   - Environment path `PANELPRESS_MODEL_REGISTRY_PATH` (if set and exists), OR
   - `~/.config/panelpress/model_registry.yaml` (if exists), OR
   - Inline `model_registry_overrides` mapping inside `studio.local.yaml` / `studio.yaml` if present (non-breaking: `StudioConfig` ignores or optionally stores `model_registry_overrides: list[dict[str, Any]] | dict[str, Any] = Field(default_factory=dict)` with `extra="ignore"` behavior preserved).
3. **Optional per-project override:** `<project_dir>/model_registry.yaml` when resolving within a project context.
4. **Merge semantics & cache isolation:**
   - Entries match by `id` (or normalized alias). Override entries deep-merge field-by-field (`sampler_defaults`, `recommended_genres`, `runtime_compatibility`, `aliases`, etc.) onto bundled entries, or register brand-new custom entries without modifying `EngineConfig` or breaking `studio.yaml`.
   - **Cache isolation:** `get_model_registry(..., project_dir=..., studio_overrides=...)` cache MUST be keyed by `(str(project_dir.resolve()) if project_dir else None, override_mtime_or_hash)` so project overrides never leak across projects.
   - **Deterministic matching precedence (`resolve_model_capability`):** `exact id or exact alias match` > `longest / most-specific pattern match` (ties broken deterministically by `spec.id`) > `None` (caller falls back to legacy regex/heuristics so unknown custom models + `normalize_drawthings_knobs` return keys like `is_qwen21`, `is_flux3_klein`, `wai_shuffle_noob` `v_pred`, `dmd2`/`lightning` LoRA overrides, `panel_type="environment"`, and `is_inpaint=True` remain 100% intact).

### 2.2 Pydantic Schema (`src/panelpress/model_registry.py`)

```python
PromptSyntax = Literal[
    "natural_prose",     # FLUX, Qwen-Image, Z-Image, Ideogram, GPT Image, Gemini
    "booru_tags",        # Illustrious, Pony, NoobAI, WAI, Nova Anime XL
    "hybrid_sdxl",       # SDXL Base, Juggernaut, Realistic Vision
    "zimage_izt",        # CharacterDesignSheet / IZT template syntax
]

LoraFormat = Literal[
    "flux",              # FLUX.1 / FLUX.2 / FLUX.3 LoRAs
    "sdxl",              # Standard SDXL LoRAs
    "pony_sdxl",         # Pony / Illustrious / NoobAI SDXL LoRAs
    "qwen_image",        # Qwen-Image LoRAs
    "z_image",           # Z-Image LoRAs
    "none",              # Cloud / closed models with no LoRA support
]

class SamplerDefaultsSpec(BaseModel):
    sampler: str = "DPM++ 2M AYS"             # DrawThings canonical label
    comfy_sampler: str = "dpmpp_2m"           # ComfyUI KSampler sampler_name
    comfy_scheduler: str = "karras"           # ComfyUI KSampler scheduler
    steps: int = Field(default=28, ge=1, le=150)
    cfg_scale: float = Field(default=5.0, ge=0.0, le=30.0)
    guidance_embed: float | None = None       # e.g. 3.5 for FluxGuidance node
    clip_skip: int = Field(default=1, ge=1, le=4)
    shift: float | None = None                # AuraFlow / FlowMatch shift (e.g. 1.0–3.0)
    hires_fix: bool | None = None
    resolution_dependent_shift: bool | None = None
    negative_prompt_supported: bool = True

class ModelCapabilitySpec(BaseModel):
    id: str
    display_name: str
    family: str                               # e.g. "flux_1", "flux_2", "flux_3", "sdxl", "illustrious", "pony", "noobai", "qwen_image", "z_image", "cloud_multiref", "ideogram", "krea", "minimax", "hidream", "ernie"
    arch_group: str                           # e.g. "flux", "sdxl_anime", "sdxl_general", "qwen_image", "z_image", "cloud"
    asset_kind: Literal["checkpoint", "lora", "control"] = "checkpoint"
    aliases: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)   # lowercase substring or glob patterns
    min_vram_gb: float = Field(default=8.0, ge=0.0)
    footprint_gb: float = Field(default=8.0, ge=0.0)
    max_refs: int = Field(default=0, ge=0)
    lora_format: LoraFormat = "none"
    prompt_syntax: PromptSyntax = "natural_prose"
    sampler_defaults: SamplerDefaultsSpec = Field(default_factory=SamplerDefaultsSpec)
    recommended_genres: dict[str, int] = Field(default_factory=dict)  # genre_key -> affinity 0..100
    supports_inpaint: bool = True
    supports_kontext: bool = False
    supports_multi_ref: bool = False
    default_resolution: tuple[int, int] = (1024, 1024)
    runtime_compatibility: list[str] = Field(default_factory=list)    # e.g. ["draw_things_grpc", "comfyui", "tiiny_ai", "runpod_serverless", "openai_image"]
    comfyui_workflow_template: str | None = None                      # e.g. "flux_lora_gguf.json", "sdxl_illustrious_lora_ipa.json", "qwen_image_edit_multiref.json"
    purpose_tags: list[str] = Field(default_factory=list)
    style_tags: list[str] = Field(default_factory=list)
    charsheet_warnings: list[str] = Field(default_factory=list)
    architecture_notes: str = ""
```

### 2.3 Required Bundled Model Coverage in `model_registry.yaml`

At minimum, `src/panelpress/data/model_registry.yaml` MUST declaratively encode all required families and existing PanelPress catalog models:
1. **FLUX Family:**
   - `flux_1_dev` (`FLUX.1 [dev]` — 12–16 GB VRAM, `max_refs=1` via Kontext/IP-Adapter, `lora_format=flux`, `prompt_syntax=natural_prose`, `comfyui_workflow_template=flux_lora_gguf.json`, `sampler_defaults`: Euler/Flux `steps=28`, `cfg=1.0`, `guidance_embed=3.5`, `negative_prompt_supported=False`)
   - `flux_1_schnell` (`FLUX.1 [schnell]` — 12 GB VRAM, 4 steps, `guidance_embed=1.0`)
   - `flux_1_kontext` (`FLUX.1 Kontext [dev]` — `supports_kontext=True`, `max_refs=2`, `flux_lora_gguf.json`)
   - `flux_2_dev` & `flux_2_klein_4b` / `flux_2_klein_9b` (`FLUX.2`, `flux_2_klein_9b_kv_q8p.ckpt`, `flux_2_klein_4b_q8p.ckpt` — `supports_kontext=True`, `supports_multi_ref=True`, `max_refs=4`)
   - `flux_3_klein` (`flux_3_klein_q8p.ckpt`, `flux_3_klein_base_q8p.ckpt` — `min_vram_gb=10`, `footprint_gb=10`, `supports_kontext=True`, `supports_multi_ref=True`, `max_refs=4`, `steps=8`/`24`)
   - Sibling next-gen DiTs already tested in `test_nextgen_models.py`: `ideogram_4_6`, `ideogram_4`, `krea_2`, `minimax_h3`, `ernie_image`, `hidream_i1`.
2. **SDXL + Anime/Cartoon Family:**
   - `sdxl_base` (`SDXL 1.0 Base`, `juggernaut_xl`, `realistic_vision_xl` — `min_vram_gb=7.0`, `footprint_gb=7.0`, `lora_format=sdxl`, `prompt_syntax=hybrid_sdxl`, `comfyui_workflow_template=sdxl_illustrious_lora_ipa.json`)
   - `illustrious_xl` (`Illustrious XL`, `hassaku_xl_illustrious`, `wai_nsfw_illustrious` — `min_vram_gb=7.0`, `lora_format=pony_sdxl`, `prompt_syntax=booru_tags`, `clip_skip=2`, `recommended_genres`: `manga_bw: 96, shonen_action: 95, seinen_noir: 90, anime: 98`)
   - `pony_diffusion_v6` (`Pony Diffusion V6 XL` — `lora_format=pony_sdxl`, `prompt_syntax=booru_tags`, `clip_skip=2`)
   - `noobai_xl` (`NoobAI XL`, `wai_shuffle_noob_f16.ckpt`, `nova_anime_xl_f16.ckpt` — `lora_format=pony_sdxl`, `prompt_syntax=booru_tags`, `clip_skip=2`)
3. **Qwen-Image Family:**
   - `qwen_image_2_1` (`qwen_image_2.1_q8p.ckpt` — `min_vram_gb=12.0`, `footprint_gb=12.0`, `supports_kontext=True`, `max_refs=2`, `lora_format=qwen_image`, `prompt_syntax=natural_prose`, `comfyui_workflow_template=qwen_image_edit_multiref.json`)
   - `qwen_image_2_1_turbo` (`qwen_image_2.1_turbo_q8p.ckpt`, `steps=8`, `cfg=1.0`, `shift=1.0`)
   - `qwen_image_edit_2511` (`qwen-image-edit-2511`, `qwen-image-2512`, `qwen-image-t2i` — `supports_multi_ref=True`, `max_refs=3`, `runtime_compatibility: [comfyui, runpod_serverless, tiiny_ai]`)
4. **Z-Image Family:**
   - `z_image_turbo` (`z_image_turbo_1.0_q8p.ckpt`, `Z-Image-Turbo`, `z-image-turbo` — `min_vram_gb=6.0`, `footprint_gb=6.0`, `lora_format=z_image`, `prompt_syntax=natural_prose`, `steps=8`, `cfg=1.0`, `shift=3.0`, `recommended_genres`: `environment: 94, shonen_action: 84, sci_fi: 88`, `runtime_compatibility: [draw_things_grpc, comfyui, tiiny_ai]`)
   - `z_image_base` (`Z-Image`)
   - `character_design_sheet_izt` (`CharacterDesignSheet.ckpt` — `prompt_syntax=zimage_izt`, `recommended_genres`: `charsheet: 99`)
5. **Cloud Multi-Ref Family:**
   - `cloud_flux_kontext` (`flux-2-pro`, `flux-2-max`, `flux-kontext-pro`, `flux-kontext-max` — `min_vram_gb=0.0`, `max_refs=4`, `supports_kontext=True`, `supports_multi_ref=True`, `runtime_compatibility: [runpod_serverless, openai_image, openrouter]`)
   - `cloud_gemini_image` (`gemini-2.5-flash-image`, `gemini-3-pro-image-preview`, `nano-banana` — `min_vram_gb=0.0`, `max_refs=4`, `supports_multi_ref=True`, `runtime_compatibility: [openrouter, openai_image]`)
   - `cloud_gpt_image` (`gpt-image-1`, `gpt-image-1.5`, `dall-e-3` — `min_vram_gb=0.0`, `max_refs=4` on `gpt-image-1*`, `runtime_compatibility: [openai_image]`)
6. **LoRA Specs (`asset_kind: "lora"`):**
   - `fooocus_inpaint_v2_6`, `sdxl_lightning_8_step`, `dmd2_sdxl_4_step`, plus generic FLUX / SDXL / Illustrious / Qwen LoRA compatibility rules (`lora_format`).

### 2.4 Query & Genre-Ranked Recommendation Engine

```python
class ModelRecommendation(BaseModel):
    model_id: str                     # installed filename if matching installed model, else spec.id
    spec_id: str
    display_name: str
    family: str
    arch_group: str
    score: float                      # 0.0..100.0 composite ranking (NOT alphabetical)
    genre_score: int
    vram_fit: Literal["fits", "tight", "exceeds", "cloud", "unknown"]
    min_vram_gb: float
    max_refs: int
    lora_format: LoraFormat
    prompt_syntax: PromptSyntax
    supports_inpaint: bool
    supports_kontext: bool
    supports_multi_ref: bool
    installed: bool = False
    reasons: list[str] = Field(default_factory=list)

def get_model_registry(*, project_dir: Path | None = None, studio_overrides: Any = None, force_reload: bool = False) -> ModelRegistry
def resolve_model_capability(model_name: str | None, *, adapter: str | None = None, project_dir: Path | None = None) -> ModelCapabilitySpec | None
def recommend_models(
    *,
    genre: str | None = None,
    vram_gb: float | None = None,
    runtime: str | None = None,
    requires_refs: int = 0,
    requires_inpaint: bool = False,
    installed_models: list[str] | None = None,
    asset_kind: str = "checkpoint",
    include_uninstalled: bool = False,
    limit: int = 25,
) -> list[ModelRecommendation]
```

**Genre Mapping & Scoring Rules:**
- Map all **7** canonical `GENRE_STYLE_PRESETS` IDs (`color_shonen`, `bw_noir_manga`, `cyberpunk_hyperreal`, `vice_sunset_gta`, `horror_occult`, `whimsical_fantasy`, `slice_of_life_indie`) and `_PRESET_ALIASES` (plus recommendation genres `anime`, `manga_bw`, `photoreal`, `charsheet`, `environment`) to canonical genre keys without modifying `len(GENRE_STYLE_PRESETS) == 7`.
- Score formula (deterministic, tie-broken cleanly without alphabetical bias on equally scored families — tie-break by `installed DESC`, `max_refs DESC`, `min_vram_gb ASC`, `spec.id ASC`):
  - `genre_score` (`0..100`, weight `0.60`): explicit `recommended_genres[genre]` affinity, else best matching tag affinity (`0.40`).
  - `vram_bonus`: `+15` if `vram_gb is None` or `min_vram_gb <= vram_gb`; `-45` penalty (or `"exceeds"`) if `min_vram_gb > vram_gb`; `+5` for cloud models when `vram_gb` is low (`<= 8 GB`).
  - `ref_bonus`: `+12` if `requires_refs > 0` and `max_refs >= requires_refs`; `-35` penalty if `requires_refs > 0` and `max_refs == 0`.
  - `runtime_bonus`: `+10` if `runtime` matches `runtime_compatibility` (or adapter matches).
  - `installed_bonus`: `+8` if present in `installed_models`.

### 2.5 New & Extended HTTP Endpoints (`src/panelpress/api/engines.py`)
- `GET /api/models/registry` -> returns bundled + override registry specs (safe JSON, zero secrets).
- `GET /api/models/recommend?genre=...&vram_gb=...&runtime=...&engine_id=...&requires_refs=0&include_uninstalled=true` -> returns ranked `ModelRecommendation[]` (if `engine_id` is passed, auto-populates `runtime` from engine adapter, `vram_gb` from cached probe/headroom when available, and `installed_models` from `list_engine_models`).
- `GET /api/engines/{engine_id}/models`: accept optional `genre: str | None = Query(default=None)` and `vram_gb: float | None = Query(default=None)`. Enrich `EngineModelEntry` with `min_vram_gb`, `max_refs`, `lora_format`, `prompt_syntax`, `recommended_genres`, `recommendation_score`, `supports_kontext`, `supports_multi_ref`, and sort installed models by `recommendation_score DESC` when `genre` is supplied (while keeping backward compatibility when omitted).

---

## 3. Shared Adapter, Registry, Packaging & Service Contracts (M1)

1. **`pyproject.toml`:**
   - Add `"websockets>=12.0"` explicitly to `project.dependencies`.
   - Include `src/panelpress/data/**` and `src/panelpress/workflows/**` in `[tool.hatch.build.targets.wheel].artifacts`.
2. **`src/panelpress/adapters/base.py` & `src/panelpress/adapters/registry.py`:**
   - Add `explicit_knobs: set[str] = Field(default_factory=set)` (or dataclass `field(default_factory=set)`) to both `AdapterRenderRequest` and `AdapterInpaintRequest`, plus `auto_align: bool = False` on `AdapterInpaintRequest`.
   - Extend `EngineRegistry` with `_tts_adapters`, `register_tts_adapter`, `get_tts_adapter`, `role == "tts"` handling in `probe()`, and `try/except ImportError` guards for `"comfyui"`, `"kokoro_tts"`, and `"openrouter"` so parallel milestones `M2`/`M3`/`M4` cleanly integrate without circular dependencies.
3. **`src/panelpress/models.py`:**
   - Extend `EngineRole = Literal["image", "writer", "both", "tts"]` and `AdapterType` with `"comfyui"`, `"openrouter"`, `"kokoro_tts"`.
   - Update `EngineConfig._validate_adapter_constraints` for all three new adapter types.
4. **`src/panelpress/render_service.py` & `src/panelpress/chapter_runner.py`:**
   - Record only caller/slot/project-specified knobs in `explicit_knobs` before applying fallback defaults so `ComfyUIAdapter` uses `model_registry` defaults instead of being shadowed by SDXL fallback values.
   - Extend `_compile_prompts` to compile `prompt_syntax` (`booru_tags` vs `natural_prose` vs `hybrid_sdxl`), Cast Bible traits, and `art_style` for `"comfyui"` as well as `"draw_things_grpc"`.
   - Update `chapter_runner.py` (`_get_installed_models`, `_resolve_slot_model_for_job`) so `"comfyui"` supports installed-model enumeration and `model_registry` hybrid chapter routing.

---

## 4. Verification Requirements (`tests/test_model_registry.py`)

- Validate `model_registry.yaml` schema integrity and coverage of `FLUX` (`1`/`2`/`3`), `SDXL`/`Illustrious`/`Pony`/`NoobAI`, `Qwen-Image`, `Z-Image`, and `Cloud Multi-Ref`.
- Test user/project override deep-merge (verifying override wins on `min_vram_gb`/`sampler_defaults`, unknown custom checkpoints still fall back cleanly, and `studio.yaml` remains unchanged), plus project cache isolation.
- Test genre-ranked `recommend_models(...)` (e.g., `seinen_noir_manga` / `manga_bw` vs `photoreal` / `cyberpunk_neon` vs low-VRAM `8GB` filtering — strictly non-alphabetical).
- Test `GET /api/models/registry`, `GET /api/models/recommend`, and `GET /api/engines/{id}/models?genre=...`.

"""Clean-room model lifecycle manager: browse, load, unload, and download for image & writer engines."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

from panelpress.adapters.drawthings_client import (
    discover_drawthings_http_url,
)
from panelpress.adapters.drawthings_grpc import (
    discover_drawthings_grpc_endpoint,
    files_exist_on_drawthings_grpc,
    invalidate_drawthings_grpc_cache,
    is_video_model_spec,
    upload_file_to_drawthings_grpc,
)
from panelpress.adapters.registry import EngineRegistry
from panelpress.adapters.tiiny import (
    _is_protected_tiiny_model,
    discover_tiiny,
    ensure_tiiny_model_loaded,
    stop_tiiny_model,
    swap_tiiny_chat_model,
)
from panelpress.adapters.writer import (
    discover_lmstudio,
    ensure_lmstudio_model_loaded,
    is_embedding_model_id,
)
from panelpress.approval_gate import (
    ApprovalRequiredError,
    HeadroomIneligibleError,
    clear_headroom_cache,
)
from panelpress.config import ConfigManager
from panelpress.json_utils import sanitize_for_json
from panelpress.model_registry import recommend_models, resolve_model_capability
from panelpress.models import (
    EngineConfig,
    EngineModelDownloadRequest,
    EngineModelLoadRequest,
    EngineModelUnloadRequest,
    ProjectPatchRequest,
    utc_now_iso,
)
from panelpress.project_store import ProjectStore
from panelpress.sse import SSEBus

DRAWTHINGS_CATALOG_URL = "https://models.drawthings.ai/models.json"
DRAWTHINGS_LORA_CATALOG_URL = "https://models.drawthings.ai/loras.json"
DRAWTHINGS_CDN_BASE = "https://static.libnnc.org"
_CATALOG_TTL_SEC = 900.0
_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[str, Any] = {"ts": 0.0, "items": None, "source": "fallback"}
_LORA_CATALOG_LOCK = threading.Lock()
_LORA_CATALOG_CACHE: dict[str, Any] = {"ts": 0.0, "items": None, "source": "fallback"}

_DOWNLOADS_LOCK = threading.Lock()
_ACTIVE_DOWNLOADS: dict[str, dict[str, Any]] = {}

_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+-]*$")
_SUPPORT_ASSET_TOKENS: tuple[str, ...] = (
    "_vae",
    "vae_",
    "clip_vit",
    "open_clip",
    "text_encoder",
    "t5_xxl",
    "t5_encoder",
    "umt5",
    "qwen_3_vl",
    "qwen_2.5_vl",
    "qwen_3_",
    "llama_3",
    "ministral_",
    "mistral_small_",
    "long_clip",
    "long_open_clip",
    "vision_model",
    "image_encoder",
    "siglip",
    "eva02",
    "projector",
    "taesd",
    "refiner_clip",
)
_COMPANION_FIELDS: tuple[str, ...] = (
    "autoencoder",
    "text_encoder",
    "clip_encoder",
    "t5_encoder",
    "image_encoder",
    "stage_models",
)
_VIDEO_VERSION_PREFIXES: tuple[str, ...] = (
    "ltx",
    "wan",
    "hunyuan",
    "svd",
    "mochi",
    "cogvideo",
)
_LEGACY_MODEL_VERSIONS: frozenset[str] = frozenset(
    {"v1", "v2", "ssd_1b", "wurstchen_v3.0_stage_c"}
)

# Curated recommended checkpoints: (rank_score, style_tags, recommended_for)
_RECOMMENDED_CHECKPOINT_SPECS: dict[str, tuple[int, tuple[str, ...], str]] = {
    "qwen_image_2.1_turbo_q8p.ckpt": (
        10,
        ("cast_adherence", "graphic_novel", "anime", "bw_manga", "photoreal", "cyberpunk", "fast_turbo"),
        "Best all-around cast consistency & multi-style",
    ),
    "flux_3_klein_q8p.ckpt": (
        12,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel", "anime", "bw_manga"),
        "Next-gen FLUX.3 multi-ref (up to 10 refs), cinematic realism",
    ),
    "ideogram_4.6_dev_q8p.ckpt": (
        15,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel", "fast_turbo"),
        "Multi-ref editing + best-in-class in-panel text & signage",
    ),
    "qwen_image_2.1_q8p.ckpt": (
        18,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel", "anime", "bw_manga"),
        "Undistilled Qwen 2.1 full quality for hero panels & covers",
    ),
    "krea_2_turbo_q8p.ckpt": (
        22,
        ("photoreal", "cyberpunk", "graphic_novel", "fast_turbo"),
        "12B 8-step cinematic key-art, environments & covers",
    ),
    "flux_2_klein_9b_kv_q8p.ckpt": (
        25,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel", "fast_turbo"),
        "Fast KV-cached FLUX.2 9B multi-ref editing & realism",
    ),
    "z_image_turbo_1.0_q8p.ckpt": (
        30,
        ("photoreal", "cyberpunk", "graphic_novel", "anime", "bw_manga", "fast_turbo"),
        "Fast sharp scenes, cyberpunk & environments",
    ),
    "ernie_image_turbo_f16.ckpt": (
        35,
        ("photoreal", "graphic_novel", "fast_turbo"),
        "Apache 2.0 8-step structured layouts, comics & signage",
    ),
    "ideogram_4_fast_q8p.ckpt": (
        38,
        ("photoreal", "graphic_novel", "cyberpunk", "fast_turbo"),
        "Native 2K T2I with sharp multilingual typography",
    ),
    "minimax_h3_image_q8p.ckpt": (
        42,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel", "fast_turbo"),
        "6-step ultra-high-res (up to 16 refs; heavy 32B encoder)",
    ),
    "flux_1_kontext_dev_q8p.ckpt": (
        44,
        ("cast_adherence", "photoreal", "cyberpunk", "graphic_novel"),
        "Cyberpunk / photoreal + reference editing",
    ),
    "juggernaut_xl_ragnarok_f16.ckpt": (
        45,
        ("photoreal", "cyberpunk", "graphic_novel"),
        "Photoreal / cinematic SDXL",
    ),
    "wai_shuffle_noob_f16.ckpt": (
        50,
        ("anime", "bw_manga", "graphic_novel"),
        "High-precision anime & B&W manga linework",
    ),
    "nova_anime_xl_il_v6_q8p.ckpt": (
        54,
        ("anime", "bw_manga", "graphic_novel"),
        "Illustrious anime & B&W manga linework",
    ),
    "nova_anime_xl_f16.ckpt": (
        55,
        ("anime", "bw_manga", "graphic_novel"),
        "Illustrious anime & B&W manga linework",
    ),
    "flux_1_krea_dev_q8p.ckpt": (
        65,
        ("photoreal", "cyberpunk", "graphic_novel"),
        "Crisp photoreal & cinematic lighting",
    ),
    "flux_1_dev_q8p.ckpt": (
        70,
        ("photoreal", "cyberpunk", "graphic_novel"),
        "High-detail FLUX.1 foundation model",
    ),
    "chroma_1_hd_r0.1_q8p.ckpt": (
        75,
        ("anime", "graphic_novel", "photoreal", "bw_manga"),
        "Versatile CFG-steerable anime & comic style",
    ),
    "pony_diffusion_v6_xl_q8p.ckpt": (
        80,
        ("anime", "graphic_novel"),
        "Expressive stylized character SDXL",
    ),
    "flux_1_schnell_q8p.ckpt": (
        85,
        ("photoreal", "cyberpunk", "fast_turbo"),
        "4-step fast FLUX.1 drafts",
    ),
    "anima_turbo_1.0_q8p.ckpt": (
        48,
        ("anime", "graphic_novel", "fast_turbo"),
        "Fast 2B Cosmos-based anime, retro OVA & stylized comic illustration",
    ),
    "anima_aesthetic_1.1_q8p.ckpt": (
        53,
        ("anime", "graphic_novel"),
        "High-aesthetic 2B Cosmos-based anime & illustration",
    ),
    "animagine-xl-4.0-opt.safetensors": (
        46,
        ("anime", "bw_manga", "graphic_novel"),
        "Top-scoring SDXL checkpoint for Ligne Claire, Ukiyo-e, Retro OVA & Sumi-e",
    ),
    "dreamshaper_xl_v2.1_turbo_q6p_q8p.ckpt": (
        43,
        ("graphic_novel", "photoreal", "cyberpunk", "fast_turbo"),
        "Fast 8-step Western comic, stained-glass, fantasy & claymation SDXL Turbo",
    ),
    "playground_v2.5_q6p_q8p.ckpt": (
        41,
        ("graphic_novel", "photoreal", "anime"),
        "High-aesthetic EDM diffusion for Art Deco, woodcut, claymation & painterly comic plates",
    ),
}

# Curated recommended LoRAs: (rank_score, style_tags, recommended_for)
_RECOMMENDED_LORA_SPECS: dict[str, tuple[int, tuple[str, ...], str]] = {
    "qwen_edit_2509_anything2real_lora_f16.ckpt": (
        15,
        ("photoreal", "cyberpunk"),
        "Converts stylized renders toward photoreal",
    ),
    "qwen_edit_2509_relight_lora_f16.ckpt": (
        20,
        ("photoreal", "cyberpunk", "graphic_novel"),
        "Dramatic cyberpunk & noir scene relighting",
    ),
    "qwen_edit_2509_multiple_angles_lora_f16.ckpt": (
        25,
        ("cast_adherence", "utility"),
        "Multi-angle character camera control",
    ),
    "qwen_image_2512_lightning_4_step_v1.0_lora_f16.ckpt": (
        30,
        ("fast_turbo", "utility"),
        "4-step acceleration for Qwen Image",
    ),
    "qwen_image_1.0_lightning_8_step_v2.0_lora_f16.ckpt": (
        35,
        ("fast_turbo", "utility"),
        "8-step acceleration for Qwen Image",
    ),
    "fix_hands_slider_lora_f16.ckpt": (
        40,
        ("utility", "anime", "photoreal"),
        "Cleaner SDXL finger & hand anatomy",
    ),
    "dmd2_sdxl_4_step_lora_f16.ckpt": (
        45,
        ("fast_turbo", "utility"),
        "4-step SDXL speed LoRA (LCM / CFG 1.0)",
    ),
    "sdxl_lightning_8_step_lora_f16.ckpt": (
        50,
        ("fast_turbo", "utility"),
        "8-step SDXL speed LoRA",
    ),
    "fooocus_inpaint_v2.6_lora_q8p.ckpt": (
        55,
        ("utility",),
        "Targeted SDXL inpaint repair",
    ),
    "amateur_photography_v3.5__dev__lora_f16.ckpt": (
        60,
        ("photoreal", "cyberpunk"),
        "Naturalistic candid photography look (FLUX)",
    ),
    "boring_reality_v2_lora_f16.ckpt": (
        65,
        ("photoreal", "cyberpunk"),
        "Anti-gloss grounded realism (FLUX)",
    ),
    "flux_2_dev_turbo_lora_f16.ckpt": (
        70,
        ("fast_turbo", "utility"),
        "Distilled turbo LoRA for FLUX.2 dev",
    ),
    "ccxl_mucha_art_style_lora_f16.ckpt": (
        32,
        ("graphic_novel", "anime"),
        "Art Nouveau Mucha ornamental framing & ink linework (SDXL)",
    ),
    "papercut_sdxl_lora_f16.ckpt": (
        36,
        ("graphic_novel",),
        "Layered cut-paper diorama storybook illustration (SDXL)",
    ),
    "pixel_art_xl_v1.1_lora_f16.ckpt": (
        38,
        ("graphic_novel", "cyberpunk"),
        "Crisp 16-bit pixel-art comic panels (SDXL)",
    ),
    "ghibli_cartoon_art_lora_f16.ckpt": (
        42,
        ("anime", "graphic_novel"),
        "Soft hand-painted Ghibli-inspired storybook cel look (FLUX.1)",
    ),
    "qwen_edit_2509_fusion_lora_f16.ckpt": (
        22,
        ("cast_adherence", "graphic_novel", "utility"),
        "Multi-reference character & environment fusion (Qwen Image)",
    ),
    "qwen_edit_2509_white_to_scene_lora_f16.ckpt": (
        24,
        ("cast_adherence", "graphic_novel", "utility"),
        "Places turnaround character sheets cleanly into comic scenes (Qwen Image)",
    ),
    "pony__people_s_works_v8_illusv_2.0_stable_lora_f16.ckpt": (
        34,
        ("anime", "graphic_novel"),
        "High-detail painterly comic & anime linework boost (SDXL)",
    ),
    "hyper_sdxl_8_step_lora_f16.ckpt": (
        44,
        ("fast_turbo", "utility"),
        "High-coherence 8-step SDXL acceleration LoRA",
    ),
    "smiling_slider_lora_f16.ckpt": (
        62,
        ("utility", "anime", "graphic_novel"),
        "Fine facial smile/expression slider for SDXL characters",
    ),
    "surprised_look_slider_lora_f16.ckpt": (
        63,
        ("utility", "anime", "graphic_novel"),
        "Expressive shock/surprise facial slider for SDXL characters",
    ),
    "age_slider_lora_f16.ckpt": (
        64,
        ("utility", "anime", "graphic_novel"),
        "Character age variation slider for SDXL",
    ),
}

CURATED_DRAWTHINGS_CATALOG: list[dict[str, Any]] = [
    {
        "file": "nova_anime_xl_il_v6_q8p.ckpt",
        "name": "Nova Anime XL (Illustrious v6 Q8p)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "asset_kind": "checkpoint",
        "size_gb": 3.5,
        "ram_gb": 8.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/nova_anime_xl_il_v6_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 6.5,
        "default_sampler": "DPM++ 2M AYS",
        "companion_files": [],
        "description": "Illustrious SDXL anime/comic checkpoint quantized for Apple Silicon.",
    },
    {
        "file": "juggernaut_xl_ragnarok_f16.ckpt",
        "name": "Juggernaut XL Ragnarok (FP16)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "asset_kind": "checkpoint",
        "size_gb": 6.5,
        "ram_gb": 12.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/juggernaut_xl_ragnarok_f16.ckpt",
        "default_steps": 28,
        "default_cfg": 6.0,
        "default_sampler": "DPM++ 2M Karras",
        "companion_files": [],
        "description": "Versatile SDXL comic and cinematic illustration checkpoint.",
    },
    {
        "file": "pony_diffusion_v6_xl_q8p.ckpt",
        "name": "Pony Diffusion V6 XL (Q8p)",
        "family": "sdxl",
        "version": "sdxl_base_v0.9",
        "asset_kind": "checkpoint",
        "size_gb": 3.5,
        "ram_gb": 8.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/pony_diffusion_v6_xl_q8p.ckpt",
        "default_steps": 26,
        "default_cfg": 7.0,
        "default_sampler": "Euler A",
        "companion_files": [],
        "description": "Expressive anime & stylized character SDXL checkpoint.",
    },
    {
        "file": "flux_1_dev_q8p.ckpt",
        "name": "FLUX.1 [dev] (Q8p)",
        "family": "flux",
        "version": "flux1",
        "asset_kind": "checkpoint",
        "size_gb": 11.9,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_1_dev_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 3.5,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["flux_1_vae_f16.ckpt"],
        "description": "High-detail FLUX.1 dev diffusion transformer.",
    },
    {
        "file": "flux_1_schnell_q8p.ckpt",
        "name": "FLUX.1 [schnell] (Q8p)",
        "family": "flux",
        "version": "flux1",
        "asset_kind": "checkpoint",
        "size_gb": 11.9,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_1_schnell_q8p.ckpt",
        "default_steps": 4,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["flux_1_vae_f16.ckpt"],
        "description": "4-step fast FLUX.1 schnell checkpoint.",
    },
    {
        "file": "flux_1_kontext_dev_q8p.ckpt",
        "name": "FLUX.1 Kontext [dev] (Q8p)",
        "family": "kontext",
        "version": "flux1",
        "asset_kind": "checkpoint",
        "size_gb": 11.9,
        "ram_gb": 20.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_1_kontext_dev_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 2.5,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["flux_1_vae_f16.ckpt"],
        "description": "Reference-conditioned identity & scene editing checkpoint.",
    },
    {
        "file": "qwen_image_2.1_turbo_q8p.ckpt",
        "name": "Qwen Image 2.1 Turbo (Q8p)",
        "family": "qwen",
        "version": "qwen_image_2.1",
        "asset_kind": "checkpoint",
        "size_gb": 10.5,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/qwen_image_2.1_turbo_q8p.ckpt",
        "default_steps": 8,
        "default_cfg": 1.5,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["qwen_image_2.1_vae_f16.ckpt"],
        "description": "Multi-reference cast identity consistency model.",
    },
    {
        "file": "z_image_turbo_1.0_q8p.ckpt",
        "name": "Z-Image Turbo 1.0 (Q8p)",
        "family": "z_image",
        "version": "z_image",
        "asset_kind": "checkpoint",
        "size_gb": 6.4,
        "ram_gb": 12.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/z_image_turbo_1.0_q8p.ckpt",
        "default_steps": 8,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "companion_files": [],
        "description": "Fast high-sharpness environment & scene renderer.",
    },
    {
        "file": "flux_3_klein_q8p.ckpt",
        "name": "FLUX.3 [klein] 5.6B",
        "family": "flux",
        "version": "flux3_5b",
        "modifier": "kontext",
        "asset_kind": "checkpoint",
        "size_gb": 5.9,
        "ram_gb": 12.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_3_klein_q8p.ckpt",
        "default_steps": 16,
        "default_cfg": 1.0,
        "default_sampler": "DDIM Trailing",
        "companion_files": ["flux_2_vae_f16.ckpt", "qwen_3_vl_4b_instruct_i8x.ckpt"],
        "description": "Next-gen FLUX.3 5.6B multi-reference composition and photoreal comic renderer (up to 10 refs).",
    },
    {
        "file": "ideogram_4.6_dev_q8p.ckpt",
        "name": "Ideogram 4.6 [dev]",
        "family": "ideogram",
        "version": "ideogram_4.6",
        "modifier": "kontext",
        "asset_kind": "checkpoint",
        "size_gb": 9.6,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/ideogram_4.6_dev_q8p.ckpt",
        "default_steps": 12,
        "default_cfg": 1.0,
        "default_sampler": "DDIM Trailing",
        "companion_files": ["flux_2_vae_f16.ckpt", "qwen_3_vl_8b_instruct_q8p.ckpt"],
        "description": "9.3B multi-reference editing & T2I with top-tier in-panel text and signage rendering.",
    },
    {
        "file": "qwen_image_2.1_q8p.ckpt",
        "name": "Qwen Image 2.1",
        "family": "qwen",
        "version": "qwen_image_2.1",
        "modifier": "kontext",
        "asset_kind": "checkpoint",
        "size_gb": 7.4,
        "ram_gb": 16.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/qwen_image_2.1_q8p.ckpt",
        "default_steps": 24,
        "default_cfg": 4.0,
        "default_sampler": "DDIM Trailing",
        "companion_files": ["qwen_image_2.1_vae_f16.ckpt", "qwen_3_vl_8b_instruct_i8x.ckpt"],
        "description": "Undistilled Qwen Image 2.1 for high-detail multi-reference hero panels and covers.",
    },
    {
        "file": "krea_2_turbo_q8p.ckpt",
        "name": "Krea 2 Turbo",
        "family": "krea",
        "version": "krea_2",
        "modifier": "none",
        "asset_kind": "checkpoint",
        "size_gb": 13.4,
        "ram_gb": 20.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/krea_2_turbo_q8p.ckpt",
        "default_steps": 8,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["qwen_image_vae_f16.ckpt", "qwen_3_vl_4b_q8p.ckpt"],
        "description": "12B distilled Diffusion Transformer for cinematic lighting, key-art, and environments.",
    },
    {
        "file": "flux_2_klein_9b_kv_q8p.ckpt",
        "name": "FLUX.2 [klein] 9B KV",
        "family": "flux",
        "version": "flux2_9b",
        "modifier": "kontext_kv",
        "asset_kind": "checkpoint",
        "size_gb": 9.5,
        "ram_gb": 18.0,
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_2_klein_9b_kv_q8p.ckpt",
        "default_steps": 4,
        "default_cfg": 1.0,
        "default_sampler": "Euler A Trailing",
        "companion_files": ["flux_2_vae_f16.ckpt", "qwen_3_8b_q8p.ckpt"],
        "description": "KV-cached 9B FLUX.2 model for fast multi-reference editing and photorealism.",
    },
]

CURATED_DRAWTHINGS_LORA_CATALOG: list[dict[str, Any]] = [
    {
        "file": "qwen_image_2512_lightning_4_step_v1.0_lora_f16.ckpt",
        "name": "Qwen Image 2512 Lightning 4-Step v1.0",
        "family": "qwen",
        "version": "qwen_image",
        "asset_kind": "lora",
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/qwen_image_2512_lightning_4_step_v1.0_lora_f16.ckpt",
        "prefix": "",
        "weight": 1.0,
        "description": "4-step acceleration LoRA for Qwen Image.",
    },
    {
        "file": "qwen_image_1.0_lightning_8_step_v2.0_lora_f16.ckpt",
        "name": "Qwen Image 1.0 Lightning 8-Step v2.0",
        "family": "qwen",
        "version": "qwen_image",
        "asset_kind": "lora",
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/qwen_image_1.0_lightning_8_step_v2.0_lora_f16.ckpt",
        "prefix": "",
        "weight": 1.0,
        "description": "8-step acceleration LoRA for Qwen Image.",
    },
    {
        "file": "flux_2_dev_turbo_lora_f16.ckpt",
        "name": "FLUX.2 [dev] Turbo",
        "family": "flux",
        "version": "flux2",
        "asset_kind": "lora",
        "media_type": "image",
        "download_url": f"{DRAWTHINGS_CDN_BASE}/flux_2_dev_turbo_lora_f16.ckpt",
        "prefix": "",
        "weight": 1.0,
        "description": "Distilled turbo LoRA for FLUX.2 dev.",
    },
]


def validate_model_filename(raw: str, *, allow_repo_slash: bool = False) -> str:
    """Validate a model identifier/filename, rejecting traversal or control chars."""
    if not isinstance(raw, str):
        raise ValueError("Model name must be a string")
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 240:
        raise ValueError("Model name must be 1..240 characters")
    if "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe model filename {raw!r}: path separators and '..' are forbidden")
    if any(ord(ch) < 32 for ch in cleaned):
        raise ValueError("Model name contains illegal control characters")
    if not allow_repo_slash:
        if "/" in cleaned:
            raise ValueError(f"Unsafe model filename {raw!r}: path separators and '..' are forbidden")
        return cleaned
    if "/" in cleaned:
        if cleaned.startswith("/") or cleaned.endswith("/") or "//" in cleaned:
            raise ValueError(f"Unsafe model identifier {raw!r}: malformed slash placement")
        parts = cleaned.split("/")
        if len(parts) > 4:
            raise ValueError(f"Unsafe model identifier {raw!r}: too many path segments")
        for seg in parts:
            if seg in {".", ".."} or any(ch.isspace() for ch in seg) or not _REPO_SEGMENT_RE.fullmatch(seg):
                raise ValueError(f"Unsafe model identifier {raw!r}: invalid segment {seg!r}")
    return cleaned


def validate_download_url(url: str) -> str:
    """Ensure download URLs use https:// (or localhost http:// for local testing)."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("Download URL cannot be empty")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return cleaned
    if scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}:
        return cleaned
    raise ValueError(
        f"Download URL must use https:// (or http://localhost for local tests), got {url!r}"
    )


def _normalize_arch_group(
    version: str,
    family: str,
    filename: str,
    *,
    asset_kind: str | None = None,
) -> str:
    ver = str(version or "").strip().lower()
    fam = str(family or "").strip().lower()
    low = str(filename or "").strip().lower()
    if ver in _LEGACY_MODEL_VERSIONS or fam == "sd15":
        return f"legacy_{ver or 'sd15'}"
    spec = resolve_model_capability(filename, asset_kind=asset_kind)
    if spec is not None:
        if spec.arch_group in {"sdxl_anime", "sdxl_general", "sdxl"}:
            return "sdxl"
        return spec.arch_group
    if ver == "qwen_image_2.1" or "qwen_image_2.1" in low or "qwen-image-2.1" in low:
        return "qwen_image_2.1"
    if ver == "qwen_image" or "qwen" in fam or "qwen" in low:
        return "qwen_image"
    if ver in {"flux3_5b"} or "flux_3" in low or "flux-3" in low:
        return "flux3"
    if ver in {"flux2", "flux2_4b", "flux2_9b"} or "flux_2" in low or "flux-2" in low:
        return "flux2"
    if ver in {"flux1"} or ("kontext" in fam and "flux" in low) or "flux_1" in low or "flux1" in low:
        return "flux1"
    if ver.startswith("ideogram") or "ideogram" in fam or "ideogram" in low:
        return "ideogram"
    if ver.startswith("krea") or "krea_2" in low or fam == "krea":
        return "krea"
    if ver.startswith("minimax") or "minimax" in fam or "minimax" in low:
        return "minimax"
    if ver.startswith("ernie") or "ernie" in fam or "ernie" in low:
        return "ernie"
    if ver.startswith("hidream") or "hidream" in fam or "hidream" in low:
        return "hidream"
    if ver == "z_image" or fam == "z_image" or "z_image" in low or "z-image" in low:
        return "z_image"
    if ver.startswith("sdxl") or fam == "sdxl":
        return "sdxl"
    return ver or fam or "other"


def _infer_style_tags_and_purpose(
    *,
    filename: str,
    name: str,
    family: str,
    version: str,
    asset_kind: str,
    description: str,
    supports_reference: bool,
) -> tuple[list[str], str]:
    blob = f"{filename} {name} {description}".lower()
    tags: list[str] = []
    if supports_reference:
        tags.append("cast_adherence")
    if any(tok in blob for tok in ("anime", "illustrious", "noob", "pony", "wai_", "nova_anime", "animagine")):
        tags.extend(["anime", "bw_manga", "graphic_novel"])
    if any(tok in blob for tok in ("manga", "lineart", "line art", "ink", "screentone", "comic")):
        tags.extend(["bw_manga", "graphic_novel"])
    if any(tok in blob for tok in ("photo", "real", "juggernaut", "realvis", "reality", "krea", "chroma")):
        tags.append("photoreal")
    if any(tok in blob for tok in ("cyber", "neon", "noir", "scifi", "sci-fi", "relight")):
        tags.append("cyberpunk")
    if any(tok in blob for tok in ("turbo", "schnell", "lightning", "dmd2", "instant", "fast")):
        tags.append("fast_turbo")
    if family in {"qwen", "kontext", "z_image", "flux", "ideogram", "krea", "minimax", "ernie", "hidream"} and "photoreal" not in tags:
        tags.append("photoreal")
    if family in {"qwen", "kontext", "z_image", "flux", "ideogram", "krea", "minimax"} and "cyberpunk" not in tags:
        tags.append("cyberpunk")
    if family in {"qwen", "z_image", "flux", "ideogram", "krea", "ernie", "hidream"} and "bw_manga" not in tags:
        tags.extend(["bw_manga", "graphic_novel"])
    if not tags:
        tags.append("utility" if asset_kind == "lora" else "graphic_novel")
    deduped = list(dict.fromkeys(tags))

    if version in _LEGACY_MODEL_VERSIONS or family == "sd15":
        purpose = "Legacy SD 1.5 / 2.x model"
    elif supports_reference:
        purpose = "Reference-capable cast consistency & scene rendering"
    elif "photoreal" in deduped and "anime" in deduped:
        purpose = "Versatile anime, B&W manga & photoreal"
    elif "photoreal" in deduped:
        purpose = "Photoreal, cyberpunk & cinematic scenes"
    elif "anime" in deduped:
        purpose = "Anime & B&W manga linework"
    elif "fast_turbo" in deduped:
        purpose = "Fast turbo draft rendering"
    else:
        purpose = str(description or "").strip()[:72] or "General image asset"
    return deduped, purpose


def annotate_model_catalog_entry(
    entry: dict[str, Any],
    *,
    installed_arch_groups: set[str] | None = None,
) -> dict[str, Any]:
    """Attach smart rank, style tags, tier (`recommended`/`modern`/`legacy`), and LoRA compatibility."""
    fname = str(entry.get("file") or "").strip()
    name = str(entry.get("name") or fname).strip()
    family = str(entry.get("family") or classify_model_family(fname, str(entry.get("version") or ""))).strip().lower()
    version = str(entry.get("version") or "").strip().lower()
    asset_kind = str(entry.get("asset_kind") or "checkpoint").strip().lower()
    description = str(entry.get("description") or "").strip()
    modifier = str(entry.get("modifier") or "").strip().lower()
    low_f = fname.lower()
    low_name = name.lower()

    spec = resolve_model_capability(fname, asset_kind=asset_kind)
    supports_reference = bool(
        family in {"qwen", "kontext"}
        or modifier in {"kontext", "kontext_kv"}
        or (spec is not None and (spec.supports_kontext or spec.supports_multi_ref))
        or any(
            tok in low_f or tok in version
            for tok in (
                "qwen_image",
                "qwen-image",
                "kontext",
                "klein",
                "ideogram_4.6",
                "ideogram-4.6",
                "minimax_h3_image",
                "flux_2_dev",
                "flux2_dev",
                "flux_3",
                "flux3_",
            )
        )
    )
    is_legacy = bool(version in _LEGACY_MODEL_VERSIONS or family == "sd15")
    arch_group = _normalize_arch_group(version, family, fname, asset_kind=asset_kind)

    if asset_kind == "lora":
        compat = (
            True
            if not installed_arch_groups
            else (arch_group in installed_arch_groups)
        )
    else:
        compat = True

    rec_spec = (
        _RECOMMENDED_LORA_SPECS.get(low_f)
        if asset_kind == "lora"
        else _RECOMMENDED_CHECKPOINT_SPECS.get(low_f)
    )
    if rec_spec is not None:
        rank_score, rec_tags, rec_for = rec_spec
        tier = "recommended"
        style_tags = list(rec_tags)
        recommended_for = rec_for
    elif spec is not None and not is_legacy and spec.rank_score is not None and spec.rank_score < 200:
        rank_score = int(spec.rank_score)
        tier = "recommended"
        style_tags = list(spec.style_tags or []) or _infer_style_tags_and_purpose(
            filename=fname,
            name=name,
            family=family,
            version=version,
            asset_kind=asset_kind,
            description=description,
            supports_reference=supports_reference,
        )[0]
        recommended_for = spec.recommended_for or description or spec.display_name
    else:
        style_tags, recommended_for = _infer_style_tags_and_purpose(
            filename=fname,
            name=name,
            family=family,
            version=version,
            asset_kind=asset_kind,
            description=description,
            supports_reference=supports_reference,
        )
        if is_legacy:
            tier = "legacy"
            rank_score = 900
        else:
            tier = "modern"
            if asset_kind == "lora":
                base_rank = 210 if arch_group in {"qwen_image", "qwen_image_2.1", "sdxl", "flux1"} else 280
                if any(tok in low_f for tok in ("lightning", "turbo", "dmd2", "hand", "inpaint")):
                    base_rank -= 25
            else:
                if arch_group in {"qwen_image", "qwen_image_2.1"}:
                    base_rank = 200
                elif arch_group in {"flux3", "ideogram", "krea", "minimax", "ernie"}:
                    base_rank = 210
                elif arch_group in {"z_image", "flux2"}:
                    base_rank = 220
                elif arch_group in {"flux1", "hidream"}:
                    base_rank = 240
                elif arch_group == "sdxl":
                    base_rank = 260
                else:
                    base_rank = 300
                if "edit" in low_f or "canny" in low_f or "depth" in low_f or "fill" in low_f:
                    base_rank += 35
            if "(5-bit)" in low_name or "q5p" in low_f or "(exact)" in low_name:
                base_rank += 40
            rank_score = base_rank

    entry["tier"] = tier
    entry["rank_score"] = int(rank_score)
    entry["style_tags"] = style_tags
    entry["recommended_for"] = recommended_for
    entry["supports_reference"] = supports_reference
    entry["compatible_with_installed"] = compat
    if spec is not None:
        entry.setdefault("registry_id", spec.id)
        entry.setdefault("registry_family", spec.family)
        entry.setdefault("cost_tier", spec.cost_tier)
        if not entry.get("default_steps"):
            entry["default_steps"] = int(spec.sampler_defaults.steps)
        if entry.get("default_cfg") is None:
            entry["default_cfg"] = float(spec.sampler_defaults.cfg_scale)
        if not entry.get("default_sampler"):
            entry["default_sampler"] = spec.sampler_defaults.sampler
    if spec is not None and not is_legacy:
        entry.setdefault("min_vram_gb", spec.min_vram_gb)
        entry.setdefault("max_refs", spec.max_refs)
        entry.setdefault("lora_format", spec.lora_format)
        entry.setdefault("prompt_syntax", spec.prompt_syntax)
        entry.setdefault("recommended_genres", dict(spec.recommended_genres))
        entry.setdefault("supports_kontext", spec.supports_kontext)
        entry.setdefault("supports_multi_ref", spec.supports_multi_ref)
        entry.setdefault("supports_inpaint", spec.supports_inpaint)
    return entry


def summarize_installed_style_capabilities(
    engines: list[EngineConfig],
    registry: EngineRegistry,
) -> str:
    """Build a compact 2-4 line summary of installed image models and style coverage for Showrunner."""
    lines: list[str] = []
    for eng in engines:
        if not eng.enabled or eng.role not in {"image", "both"} or eng.adapter == "blueprint":
            continue
        pr = registry.cached_probe(eng)
        inv_models = (pr.inventory or {}).get("models") or [] if isinstance(pr.inventory, dict) else []
        model_names: list[str] = []
        style_set: set[str] = set()
        if inv_models:
            for item in inv_models:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("file") or item.get("name") or "").strip()
                if not fname or is_video_model_spec(item):
                    continue
                ann = annotate_model_catalog_entry(
                    {
                        "file": fname,
                        "name": str(item.get("name") or fname),
                        "version": str(item.get("version") or ""),
                        "family": classify_model_family(fname, str(item.get("version") or "")),
                        "asset_kind": "checkpoint",
                        "description": str(item.get("note") or ""),
                    }
                )
                model_names.append(fname)
                style_set.update(ann.get("style_tags") or [])
        else:
            raw_list = list(pr.models or [])
            if not raw_list and eng.default_model:
                raw_list = [eng.default_model]
            for fname in raw_list:
                clean = str(fname or "").strip()
                if not clean or is_video_model_spec(clean):
                    continue
                if eng.adapter == "tiiny_ai" and not any(
                    tok in clean.lower()
                    for tok in ("characterdesignsheet", "z-image", "z_image", "qwen-image", "qwen_image")
                ):
                    continue
                ann = annotate_model_catalog_entry(
                    {
                        "file": clean,
                        "name": clean,
                        "family": classify_model_family(clean),
                        "asset_kind": "checkpoint",
                    }
                )
                model_names.append(clean)
                style_set.update(ann.get("style_tags") or [])
        if model_names:
            tags_str = ", ".join(sorted(style_set)) or "general"
            lines.append(
                f"- {eng.id} ({eng.adapter}): installed=[{', '.join(model_names[:6])}] | styles=[{tags_str}]"
            )
    return "\n".join(lines) if lines else "- No non-blueprint image checkpoints probed yet."


def _is_support_asset_filename(fname: str) -> bool:
    low = str(fname or "").strip().lower()
    return any(tok in low for tok in _SUPPORT_ASSET_TOKENS)


def _is_video_catalog_entry(raw: dict[str, Any] | str) -> bool:
    if is_video_model_spec(raw):
        return True
    if isinstance(raw, dict):
        ver = str(raw.get("version") or "").strip().lower()
        if any(ver.startswith(pref) for pref in _VIDEO_VERSION_PREFIXES):
            return True
    return False


def _extract_companion_files(raw: dict[str, Any] | None) -> list[str]:
    if not isinstance(raw, dict):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for field in _COMPANION_FIELDS:
        val = raw.get(field)
        candidates = val if isinstance(val, list) else [val]
        for cand in candidates:
            if not isinstance(cand, str):
                continue
            fname = cand.strip()
            if not fname or fname in seen:
                continue
            low = fname.lower()
            if low.endswith(".ckpt") or low.endswith(".ckpt-tensordata") or low.endswith(".safetensors"):
                seen.add(fname)
                out.append(fname)
    return out


def classify_model_family(filename: str, version: str = "") -> str:
    low = f"{filename} {version}".lower()
    if _is_video_catalog_entry({"file": filename, "version": version}):
        return "video"
    spec = resolve_model_capability(filename)
    if spec is not None:
        if spec.supports_kontext and spec.family == "flux_1":
            return "kontext"
        if spec.family in {"flux_1", "flux_2", "flux_3"}:
            return "flux"
        if spec.family == "qwen_image":
            return "qwen"
        if spec.family in {"illustrious", "pony", "noobai", "sdxl"}:
            return "sdxl"
        if spec.family in {"z_image", "ideogram", "krea", "minimax", "ernie", "hidream", "anima"}:
            return spec.family
    if "anima" in low or "cosmos2.5" in low:
        return "anima"
    if "kontext" in low:
        return "kontext"
    if "qwen" in low:
        return "qwen"
    if "z_image" in low or "z-image" in low or "zimage" in low:
        return "z_image"
    if "ideogram" in low:
        return "ideogram"
    if "krea_2" in low or "krea-2" in low or "krea2" in low:
        return "krea"
    if "minimax" in low:
        return "minimax"
    if "ernie" in low:
        return "ernie"
    if "hidream" in low:
        return "hidream"
    if "flux" in low:
        return "flux"
    if "xl" in low or "illustrious" in low or "pony" in low or "sdxl" in low or "noob" in low:
        return "sdxl"
    if "sd1" in low or "v1-" in low or "v1." in low:
        return "sd15"
    return "other"


def _normalize_catalog_entry(
    raw: dict[str, Any],
    *,
    asset_kind: str = "checkpoint",
) -> dict[str, Any] | None:
    file_name = str(raw.get("file") or "").strip()
    if not file_name:
        return None
    try:
        file_name = validate_model_filename(file_name)
    except ValueError:
        return None
    version = str(raw.get("version") or "").strip()
    is_vid = _is_video_catalog_entry(raw) or _is_video_catalog_entry(file_name)
    media_type = str(raw.get("media_type") or ("video" if is_vid else "image")).lower()
    family = str(raw.get("family") or classify_model_family(file_name, version))
    dl_url = str(raw.get("download_url") or raw.get("url") or "").strip()
    if not dl_url:
        dl_url = f"{DRAWTHINGS_CDN_BASE}/{urllib.parse.quote(file_name)}"
    raw_weight = raw.get("weight")
    if isinstance(raw_weight, dict):
        weight_val = raw_weight.get("value")
    elif isinstance(raw_weight, (int, float)):
        weight_val = raw_weight
    else:
        weight_val = None
    return {
        "file": file_name,
        "name": str(raw.get("name") or file_name),
        "family": family,
        "version": version,
        "modifier": str(raw.get("modifier") or "").strip().lower(),
        "asset_kind": str(raw.get("asset_kind") or asset_kind),
        "size_gb": raw.get("size_gb"),
        "ram_gb": raw.get("ram_gb"),
        "media_type": media_type,
        "download_url": dl_url,
        "default_steps": raw.get("default_steps"),
        "default_cfg": raw.get("default_cfg"),
        "default_sampler": raw.get("default_sampler"),
        "companion_files": [c for c in _extract_companion_files(raw) if c != file_name],
        "prefix": str(raw.get("prefix") or "").strip(),
        "weight": weight_val,
        "description": str(raw.get("description") or raw.get("note") or "").strip(),
    }


def fetch_drawthings_catalog(
    *,
    refresh: bool = False,
    timeout: float = 4.0,
) -> list[dict[str, Any]]:
    """Fetch official Draw Things catalog with TTL cache and curated clean-room fallback."""
    now = time.monotonic()
    with _CATALOG_LOCK:
        cached_items = _CATALOG_CACHE.get("items")
        cached_ts = float(_CATALOG_CACHE.get("ts") or 0.0)
        if not refresh and isinstance(cached_items, list) and (now - cached_ts) < _CATALOG_TTL_SEC:
            return [dict(item) for item in cached_items]

    items: list[dict[str, Any]] | None = None
    source = "fallback"
    if os.environ.get("PANELPRESS_DISABLE_REMOTE_CATALOG", "").strip() != "1":
        try:
            req = urllib.request.Request(
                DRAWTHINGS_CATALOG_URL,
                headers={"Accept": "application/json", "User-Agent": "PanelPress/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw_data, list):
                normalized: list[dict[str, Any]] = []
                seen_files: set[str] = set()
                for entry in raw_data:
                    if not isinstance(entry, dict):
                        continue
                    norm = _normalize_catalog_entry(entry, asset_kind="checkpoint")
                    if norm and norm["file"] not in seen_files:
                        seen_files.add(norm["file"])
                        normalized.append(norm)
                if normalized:
                    items = normalized
                    source = "remote"
        except Exception:
            items = None

    if items is None:
        items = [dict(item) for item in CURATED_DRAWTHINGS_CATALOG]
        source = "fallback"

    with _CATALOG_LOCK:
        _CATALOG_CACHE["ts"] = now
        _CATALOG_CACHE["items"] = items
        _CATALOG_CACHE["source"] = source
    return [dict(item) for item in items]


def fetch_drawthings_lora_catalog(
    *,
    force_refresh: bool = False,
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Fetch official Draw Things LoRA catalog with TTL cache and curated fallback."""
    now = time.monotonic()
    with _LORA_CATALOG_LOCK:
        cached_items = _LORA_CATALOG_CACHE.get("items")
        cached_ts = float(_LORA_CATALOG_CACHE.get("ts") or 0.0)
        if not force_refresh and isinstance(cached_items, list) and (now - cached_ts) < _CATALOG_TTL_SEC:
            return [dict(item) for item in cached_items]

    items: list[dict[str, Any]] | None = None
    source = "fallback"
    if os.environ.get("PANELPRESS_DISABLE_REMOTE_CATALOG", "").strip() != "1":
        try:
            req = urllib.request.Request(
                DRAWTHINGS_LORA_CATALOG_URL,
                headers={"Accept": "application/json", "User-Agent": "PanelPress/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw_data, list):
                normalized: list[dict[str, Any]] = []
                seen_files: set[str] = set()
                for entry in raw_data:
                    if not isinstance(entry, dict):
                        continue
                    norm = _normalize_catalog_entry(entry, asset_kind="lora")
                    if norm and norm["file"] not in seen_files:
                        seen_files.add(norm["file"])
                        normalized.append(norm)
                if normalized:
                    items = normalized
                    source = "remote"
        except Exception:
            items = None

    if items is None:
        items = [dict(item) for item in CURATED_DRAWTHINGS_LORA_CATALOG]
        source = "fallback"

    with _LORA_CATALOG_LOCK:
        _LORA_CATALOG_CACHE["ts"] = now
        _LORA_CATALOG_CACHE["items"] = items
        _LORA_CATALOG_CACHE["source"] = source
    return [dict(item) for item in items]


def _node_agent_url(engine: EngineConfig) -> str | None:
    raw = str((engine.extra or {}).get("node_agent_url") or "").strip().rstrip("/")
    if not raw:
        return None
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw
    return None


def _node_agent_headers(engine: EngineConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token_env = str((engine.extra or {}).get("node_agent_token_env") or "PANELPRESS_NODE_AGENT_TOKEN").strip()
    token = (os.environ.get(token_env) or "").strip() if token_env else ""
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _node_agent_request(
    engine: EngineConfig,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    base = _node_agent_url(engine)
    if not base:
        raise RuntimeError("node_agent_url is not configured")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers=_node_agent_headers(engine),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw else {}
        return parsed if isinstance(parsed, dict) else {"ok": True}


def get_active_downloads(engine_id: str | None = None) -> list[dict[str, Any]]:
    with _DOWNLOADS_LOCK:
        vals = [
            dict(v)
            for v in _ACTIVE_DOWNLOADS.values()
            if engine_id is None or v.get("engine_id") == engine_id
        ]
    vals.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    return sanitize_for_json(vals[:20])


def _update_download_job(
    job_id: str,
    *,
    engine_id: str,
    model: str,
    status: str,
    bytes_done: int = 0,
    bytes_total: int = 0,
    message: str = "",
    sse_bus: SSEBus | None = None,
) -> dict[str, Any]:
    pct = (
        max(0, min(100, int(round((bytes_done / float(bytes_total)) * 100))))
        if bytes_total > 0
        else (100 if status == "completed" else 0)
    )
    entry = {
        "job_id": job_id,
        "engine_id": engine_id,
        "model": model,
        "status": status,
        "bytes_done": int(bytes_done),
        "bytes_total": int(bytes_total),
        "pct": pct,
        "message": message,
        "updated_at": utc_now_iso(),
    }
    with _DOWNLOADS_LOCK:
        _ACTIVE_DOWNLOADS[job_id] = entry
        if len(_ACTIVE_DOWNLOADS) > 100:
            oldest = sorted(_ACTIVE_DOWNLOADS.items(), key=lambda kv: str(kv[1].get("updated_at") or ""))
            for k, _ in oldest[:-50]:
                _ACTIVE_DOWNLOADS.pop(k, None)
    if sse_bus is not None:
        sse_bus.publish_all("engine.model_download", entry)
    return entry


def _is_tiiny_image_model(model_name: str, probe_res: Any = None) -> bool:
    clean = str(model_name or "").strip()
    if not clean:
        return False
    low = clean.lower()
    details = getattr(probe_res, "details", None)
    if isinstance(details, dict):
        img_set = {str(m).strip().lower() for m in (details.get("image_models") or []) if str(m).strip()}
        if low in img_set:
            return True
    spec = resolve_model_capability(clean, adapter="tiiny_ai")
    if spec is not None and "tiiny_ai" in spec.runtime_compatibility:
        return True
    return any(
        tok in low
        for tok in ("z-image", "z_image", "qwen-image", "qwen_image", "characterdesignsheet")
    )


def _enforce_protected_node_for_model_op(
    engine: EngineConfig,
    *,
    registry: EngineRegistry,
    sse_bus: SSEBus,
    model_name: str,
    panel_id: str,
    job_id: str | None = None,
) -> None:
    if engine.guard_policy is None:
        return
    gate = registry.approval_gate
    cached = registry.cached_probe(engine)
    eval_res = gate.evaluate_node_eligibility(
        engine,
        model_name=model_name,
        probe_result=cached if cached.status != "unknown" else None,
        wedged_state=registry.get_wedged_state(engine.id),
        force_refresh=True,
    )
    if not eval_res.eligible:
        raise HeadroomIneligibleError(eval_res.reason, engine_id=engine.id, headroom=eval_res)
    if engine.guard_policy.require_human_approval and not gate.is_approved(
        engine, panel_id=panel_id, job_id=job_id
    ):
        app_state = gate.get_approval_state(engine)
        reason = f"{engine.name} requires human approval for model operation on {model_name}."
        sse_bus.publish_all(
            "engine.approval_required",
            {
                "engine_id": engine.id,
                "scope": "panel",
                "job_id": job_id,
                "panel_id": panel_id,
                "reason": reason,
            },
        )
        raise ApprovalRequiredError(
            reason,
            engine_id=engine.id,
            scope="panel",
            job_id=job_id,
            panel_id=panel_id,
            reason=reason,
            headroom=eval_res,
            approval=app_state,
        )


def _extract_model_meta_fields(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {}
    fname = str(item.get("file") or item.get("name") or "").strip()
    return {
        "name": str(item.get("name") or "").strip(),
        "version": str(item.get("version") or "").strip(),
        "modifier": str(item.get("modifier") or "").strip().lower(),
        "size_gb": item.get("size_gb"),
        "ram_gb": item.get("ram_gb"),
        "default_steps": item.get("default_steps"),
        "default_cfg": item.get("default_cfg"),
        "default_sampler": item.get("default_sampler"),
        "companion_files": [c for c in _extract_companion_files(item) if c != fname],
        "prefix": str(item.get("prefix") or "").strip(),
        "description": str(item.get("description") or item.get("note") or "").strip(),
    }


def _resolve_lmstudio_discovery(engine: EngineConfig, *, timeout: float = 1.5) -> dict[str, Any]:
    extra = engine.extra or {}
    urls = [str(engine.endpoint or "").strip()]
    raw_extra = extra.get("urls")
    if isinstance(raw_extra, list):
        urls.extend(str(u or "").strip() for u in raw_extra if str(u or "").strip())
    match_tokens = tuple(str(t) for t in (extra.get("match_tokens") or ()) if t)
    os_match = str(extra.get("os_match") or "").strip() or None
    allow_ts = bool(extra.get("tailscale_discover", True))
    return discover_lmstudio(
        timeout=timeout,
        urls=urls,
        match_tokens=match_tokens,
        os_match=os_match,
        allow_tailscale=allow_ts,
    )


def _resolve_tiiny_connection(engine: EngineConfig) -> tuple[list[str], str | None, str | None]:
    urls: list[str] = []
    if engine.endpoint:
        urls.append(str(engine.endpoint).strip().rstrip("/"))
    extra = engine.extra or {}
    raw_extra = extra.get("urls")
    if isinstance(raw_extra, list):
        for u in raw_extra:
            cleaned = str(u or "").strip().rstrip("/")
            if cleaned and cleaned not in urls:
                urls.append(cleaned)
    api_key = (
        (os.environ.get(engine.api_key_env) or "").strip()
        if engine.api_key_env
        else ""
    ) or None
    raw_caller = extra.get("caller")
    caller = str(raw_caller).strip() if raw_caller else None
    return urls, api_key, caller


def _catalog_source_mode() -> str:
    with _CATALOG_LOCK:
        src = str(_CATALOG_CACHE.get("source") or "fallback")
    return "remote" if src == "remote" else "fallback"


def list_engine_models(
    engine: EngineConfig,
    *,
    registry: EngineRegistry,
    include_catalog: bool = True,
    include_video: bool = False,
    refresh_catalog: bool = False,
    genre: str | None = None,
    vram_gb: float | None = None,
) -> dict[str, Any]:
    """Browse installed models (from Echo/probe/ComfyUI/node_agent) merged with catalogs & registry."""
    probe_res = registry.cached_probe(engine)
    if probe_res.status == "unknown" and engine.enabled:
        try:
            probe_res = registry.probe(engine)
        except Exception:
            pass

    active_model = str(probe_res.active_model or engine.default_model or "").strip() or None
    loaded_set = {str(m).strip() for m in (probe_res.loaded_models or []) if str(m).strip()}
    checkpoint_entries: dict[str, dict[str, Any]] = {}
    lora_entries: dict[str, dict[str, Any]] = {}
    support_entries: dict[str, dict[str, Any]] = {}
    installed_all_files: set[str] = set()
    known_companions: set[str] = set()

    def _is_entry_loaded(fname: str) -> bool:
        if loaded_set:
            return fname in loaded_set
        return fname == active_model

    # 1. From probe inventory (`draw_things_grpc` Echo override + ComfyUI + files)
    inv = dict(probe_res.inventory or {})
    if engine.adapter == "comfyui" and not inv.get("models") and not inv.get("loras"):
        comfy_adp = registry.get_image_adapter("comfyui")
        list_fn = getattr(comfy_adp, "list_models", None) if comfy_adp is not None else None
        if callable(list_fn):
            try:
                comfy_listed = list_fn(engine) or {}
                if isinstance(comfy_listed, dict):
                    if comfy_listed.get("checkpoints") and not inv.get("models"):
                        inv["models"] = list(comfy_listed["checkpoints"])
                    if comfy_listed.get("loras") and not inv.get("loras"):
                        inv["loras"] = list(comfy_listed["loras"])
            except Exception:
                pass
    for m in inv.get("models") or []:
        if not isinstance(m, dict):
            continue
        fname = str(m.get("file") or m.get("name") or "").strip()
        if not fname:
            continue
        installed_all_files.add(fname)
        meta = _extract_model_meta_fields(m)
        known_companions.update(meta["companion_files"])
        is_vid = _is_video_catalog_entry(m) or _is_video_catalog_entry(fname)
        checkpoint_entries[fname] = {
            "file": fname,
            "name": meta["name"] or fname,
            "family": classify_model_family(fname, meta["version"]),
            "version": meta["version"],
            "modifier": meta["modifier"],
            "asset_kind": "checkpoint",
            "media_type": "video" if is_vid else "image",
            "installed": True,
            "loaded": fname == active_model,
            "source": "installed",
            "size_gb": meta["size_gb"],
            "ram_gb": meta["ram_gb"],
            "download_url": None,
            "default_steps": meta["default_steps"],
            "default_cfg": meta["default_cfg"],
            "default_sampler": meta["default_sampler"],
            "companion_files": meta["companion_files"],
            "missing_companions": [],
            "description": meta["description"],
        }

    for l_item in inv.get("loras") or []:
        if isinstance(l_item, dict):
            fname = str(l_item.get("file") or l_item.get("name") or "").strip()
            ver = str(l_item.get("version") or "").strip()
            disp = str(l_item.get("name") or fname)
            prefix = str(l_item.get("prefix") or "").strip()
            size_gb = l_item.get("size_gb")
        else:
            fname = str(l_item or "").strip()
            ver = ""
            disp = fname
            prefix = ""
            size_gb = None
        if not fname:
            continue
        installed_all_files.add(fname)
        is_vid = _is_video_catalog_entry({"file": fname, "version": ver})
        lora_entries[fname] = {
            "file": fname,
            "name": disp,
            "family": classify_model_family(fname, ver),
            "version": ver,
            "asset_kind": "lora",
            "media_type": "video" if is_vid else "image",
            "installed": True,
            "loaded": False,
            "source": "installed",
            "size_gb": size_gb,
            "ram_gb": None,
            "download_url": None,
            "prefix": prefix,
            "description": "",
        }

    for cn_item in inv.get("control_nets") or []:
        if isinstance(cn_item, dict):
            fname = str(cn_item.get("file") or cn_item.get("name") or "").strip()
            ver = str(cn_item.get("version") or "").strip()
            disp = str(cn_item.get("name") or fname)
            known_companions.update(_extract_companion_files(cn_item))
        else:
            fname = str(cn_item or "").strip()
            ver = ""
            disp = fname
        if not fname:
            continue
        installed_all_files.add(fname)
        support_entries[fname] = {
            "file": fname,
            "name": disp,
            "family": classify_model_family(fname, ver),
            "version": ver,
            "asset_kind": "controlnet",
            "media_type": "image",
            "installed": True,
            "loaded": False,
            "source": "installed",
            "size_gb": None,
            "ram_gb": None,
            "download_url": None,
            "description": "",
        }

    for up_item in inv.get("upscalers") or []:
        if isinstance(up_item, dict):
            fname = str(up_item.get("file") or up_item.get("name") or "").strip()
            disp = str(up_item.get("name") or fname)
        else:
            fname = str(up_item or "").strip()
            disp = fname
        if not fname:
            continue
        installed_all_files.add(fname)
        support_entries[fname] = {
            "file": fname,
            "name": disp,
            "family": "other",
            "version": "",
            "asset_kind": "upscaler",
            "media_type": "image",
            "installed": True,
            "loaded": False,
            "source": "installed",
            "size_gb": None,
            "ram_gb": None,
            "download_url": None,
            "description": "",
        }

    # Include files + probe.models (+ loaded_models for Tiiny resident visibility)
    extra_probe_names: list[Any] = list(inv.get("files") or []) + list(probe_res.models or [])
    if engine.adapter != "draw_things_grpc":
        extra_probe_names.extend(list(probe_res.loaded_models or []))

    tiiny_details = dict(probe_res.details or {}) if engine.adapter == "tiiny_ai" else {}
    tiiny_npu_map = dict(tiiny_details.get("model_npu_map") or {})
    tiiny_chat_set = {
        str(m).strip() for m in (tiiny_details.get("chat_models") or []) if str(m).strip()
    }
    tiiny_image_set = {
        str(m).strip() for m in (tiiny_details.get("image_models") or []) if str(m).strip()
    }
    vlm_set = {str(m).strip() for m in (probe_res.vlm_models or []) if str(m).strip()}

    for fname in extra_probe_names:
        fs = str(fname or "").strip()
        if not fs:
            continue
        installed_all_files.add(fs)
        if fs in checkpoint_entries or fs in lora_entries or fs in support_entries:
            continue
        if engine.adapter == "draw_things_grpc":
            low = fs.lower()
            if not (low.endswith(".ckpt") or low.endswith(".ckpt-tensordata")):
                continue
            if fs in known_companions or _is_support_asset_filename(fs):
                support_entries[fs] = {
                    "file": fs,
                    "name": fs,
                    "family": classify_model_family(fs),
                    "version": "",
                    "asset_kind": "support",
                    "media_type": "image",
                    "installed": True,
                    "loaded": False,
                    "source": "installed",
                    "size_gb": None,
                    "ram_gb": None,
                    "download_url": None,
                    "description": "VAE / encoder / companion weight",
                }
                continue
        is_vid = _is_video_catalog_entry(fs)
        fs_low = fs.lower()
        if engine.adapter == "tiiny_ai":
            is_tiiny_image = fs in tiiny_image_set or any(
                tok in fs_low
                for tok in ("z-image", "z_image", "qwen-image", "qwen_image", "characterdesignsheet")
            )
            is_tiiny_chat = (fs in tiiny_chat_set or fs in vlm_set) and not is_tiiny_image
            is_protected = _is_protected_tiiny_model(fs) or (
                bool(tiiny_chat_set or tiiny_image_set)
                and not is_tiiny_chat
                and not is_tiiny_image
            )
            fam = "vlm" if fs in vlm_set else ("llm" if is_tiiny_chat else "tiiny")
            entry_media_type = "video" if is_vid else ("text" if is_tiiny_chat else "image")
        elif engine.adapter in {"lm_studio", "ollama", "openai_compat", "openrouter", "mlx_local"}:
            is_protected = False
            fam = "vlm" if fs in vlm_set else "llm"
            entry_media_type = "text"
        elif engine.adapter in {"kokoro_tts", "qwen3_tts"}:
            is_protected = False
            fam = "tts"
            entry_media_type = "audio"
        else:
            is_protected = False
            fam = classify_model_family(fs)
            entry_media_type = "video" if is_vid else "image"
        checkpoint_entries[fs] = {
            "file": fs,
            "name": fs,
            "family": fam,
            "version": "",
            "asset_kind": "support" if is_protected else "checkpoint",
            "media_type": entry_media_type,
            "installed": True,
            "loaded": _is_entry_loaded(fs),
            "source": "installed",
            "size_gb": None,
            "ram_gb": None,
            "download_url": None,
            "companion_files": [],
            "missing_companions": [],
            "protected": is_protected,
            "npu_pct": tiiny_npu_map.get(fs),
            "description": "Protected resident Tiiny NPU service" if is_protected else "",
        }

    # 2. Optional node_agent installed inventory
    agent_url = _node_agent_url(engine)
    if agent_url:
        try:
            agent_resp = _node_agent_request(engine, "/models/list", timeout=3.0)
            for item in agent_resp.get("models") or []:
                if not isinstance(item, dict):
                    continue
                fs = str(item.get("file") or "").strip()
                if not fs:
                    continue
                installed_all_files.add(fs)
                is_vid = _is_video_catalog_entry(fs)
                size_bytes = item.get("size_bytes")
                size_gb = (
                    round(float(size_bytes) / (1024**3), 2)
                    if isinstance(size_bytes, (int, float))
                    else None
                )
                existing = (
                    checkpoint_entries.get(fs)
                    or lora_entries.get(fs)
                    or support_entries.get(fs)
                )
                if existing is None:
                    is_sup = (
                        engine.adapter == "draw_things_grpc"
                        and (fs in known_companions or _is_support_asset_filename(fs))
                    )
                    target_bucket = support_entries if is_sup else checkpoint_entries
                    target_bucket[fs] = {
                        "file": fs,
                        "name": fs,
                        "family": classify_model_family(fs),
                        "version": "",
                        "asset_kind": "support" if is_sup else "checkpoint",
                        "media_type": "video" if is_vid else "image",
                        "installed": True,
                        "loaded": False if is_sup else _is_entry_loaded(fs),
                        "source": "installed",
                        "size_gb": size_gb,
                        "ram_gb": None,
                        "download_url": None,
                        "companion_files": [],
                        "missing_companions": [],
                        "description": "",
                    }
                elif existing.get("size_gb") is None and size_gb is not None:
                    existing["size_gb"] = size_gb
        except Exception:
            pass

    # 2b. Cloud multi-ref fallback catalog when probe returned no models (unprobed or missing key)
    if (
        engine.adapter in {"fal_ai", "gemini_image", "openai_image"}
        and not checkpoint_entries
    ):
        from panelpress.adapters.cloud_image import is_native_openai_endpoint
        from panelpress.adapters.fal_ai import FAL_CATALOG_MODELS
        from panelpress.adapters.gemini_image import GEMINI_IMAGE_CATALOG_MODELS
        from panelpress.model_registry import get_model_registry

        cloud_candidates: list[str] = []
        if engine.default_model:
            cloud_candidates.append(engine.default_model)
        if engine.adapter == "fal_ai":
            cloud_candidates.extend(FAL_CATALOG_MODELS)
        elif engine.adapter == "gemini_image":
            cloud_candidates.extend(GEMINI_IMAGE_CATALOG_MODELS)
        elif engine.adapter == "openai_image" and is_native_openai_endpoint(engine.endpoint):
            cloud_candidates.extend(("gpt-image-1", "gpt-image-1.5", "dall-e-3"))

        for spec in get_model_registry().specs:
            if spec.asset_kind == "checkpoint" and engine.adapter in spec.runtime_compatibility:
                cand_id = str(
                    spec.provider_model_id
                    or (spec.aliases[0] if spec.aliases else spec.id)
                ).strip()
                if cand_id:
                    cloud_candidates.append(cand_id)

        for fname in cloud_candidates:
            clean_f = str(fname or "").strip()
            if not clean_f or clean_f in checkpoint_entries:
                continue
            installed_all_files.add(clean_f)
            checkpoint_entries[clean_f] = {
                "file": clean_f,
                "name": clean_f,
                "family": classify_model_family(clean_f),
                "version": "",
                "asset_kind": "checkpoint",
                "media_type": "image",
                "installed": True,
                "loaded": clean_f == active_model,
                "source": "catalog",
                "min_vram_gb": 0.0,
                "size_gb": None,
                "ram_gb": None,
                "download_url": None,
                "companion_files": [],
                "missing_companions": [],
                "description": "",
            }

    # 3. Merge official/curated Draw Things checkpoint & LoRA catalogs
    catalog_count = 0
    lora_catalog_count = 0
    if include_catalog and engine.adapter == "draw_things_grpc":
        catalog = fetch_drawthings_catalog(refresh=refresh_catalog)
        for cat in catalog:
            fs = str(cat.get("file") or "").strip()
            if not fs:
                continue
            catalog_count += 1
            if fs in checkpoint_entries:
                ex = checkpoint_entries[fs]
                ex["source"] = "both"
                for k in (
                    "name",
                    "family",
                    "version",
                    "modifier",
                    "size_gb",
                    "ram_gb",
                    "download_url",
                    "default_steps",
                    "default_cfg",
                    "default_sampler",
                    "companion_files",
                    "description",
                ):
                    if not ex.get(k) and cat.get(k):
                        ex[k] = cat[k]
            elif fs not in lora_entries and fs not in support_entries:
                checkpoint_entries[fs] = {
                    **cat,
                    "asset_kind": "checkpoint",
                    "installed": False,
                    "loaded": fs == active_model,
                    "source": "catalog",
                    "missing_companions": [],
                }

        lora_catalog = fetch_drawthings_lora_catalog(force_refresh=refresh_catalog)
        for lcat in lora_catalog:
            fs = str(lcat.get("file") or "").strip()
            if not fs:
                continue
            lora_catalog_count += 1
            if fs in lora_entries:
                ex = lora_entries[fs]
                ex["source"] = "both"
                for k in ("name", "family", "version", "download_url", "prefix", "weight", "description"):
                    if not ex.get(k) and lcat.get(k):
                        ex[k] = lcat[k]
            elif fs not in checkpoint_entries and fs not in support_entries:
                lora_entries[fs] = {
                    **lcat,
                    "asset_kind": "lora",
                    "installed": False,
                    "loaded": False,
                    "source": "catalog",
                }

    # Populate missing_companions for checkpoints so UI can flag missing VAEs/encoders
    for entry in checkpoint_entries.values():
        companions = [cf for cf in (entry.get("companion_files") or []) if cf != entry.get("file")]
        if entry.get("installed") and companions:
            entry["missing_companions"] = [
                cf for cf in companions if cf not in installed_all_files
            ]
        else:
            entry["missing_companions"] = []

    installed_arch_groups: set[str] = set()
    for cp in checkpoint_entries.values():
        if cp.get("installed") and not cp.get("protected"):
            installed_arch_groups.add(
                _normalize_arch_group(
                    str(cp.get("version") or ""),
                    str(cp.get("family") or ""),
                    str(cp.get("file") or ""),
                )
            )

    for cp in checkpoint_entries.values():
        annotate_model_catalog_entry(cp, installed_arch_groups=installed_arch_groups)
    for lr in lora_entries.values():
        annotate_model_catalog_entry(lr, installed_arch_groups=installed_arch_groups)

    models_list = [
        item
        for item in checkpoint_entries.values()
        if include_video or item.get("media_type") != "video"
    ]
    if genre is not None or vram_gb is not None:
        installed_names = [
            str(m.get("file") or "")
            for m in models_list
            if m.get("installed") and m.get("file")
        ]
        recs = recommend_models(
            genre=genre,
            vram_gb=vram_gb,
            runtime=engine.adapter,
            installed_models=installed_names,
            include_uninstalled=True,
            limit=max(200, len(models_list) + 50),
        )
        rec_by_id = {r.model_id: r for r in recs}
        rec_by_spec = {r.spec_id: r for r in recs}
        for m in models_list:
            fname = str(m.get("file") or "")
            rec = rec_by_id.get(fname)
            if rec is None:
                spec = resolve_model_capability(fname, adapter=engine.adapter)
                if spec is not None:
                    rec = rec_by_spec.get(spec.id)
            if rec is not None:
                m["recommendation_score"] = rec.score
                m["vram_fit"] = rec.vram_fit
    if genre is not None:
        models_list.sort(
            key=lambda m: (
                0 if m.get("installed") else 1,
                1 if m.get("protected") else 0,
                -float(m.get("recommendation_score") or 0.0),
                int(m.get("rank_score") if m.get("rank_score") is not None else 500),
                str(m.get("name") or m.get("file") or "").lower(),
            )
        )
    else:
        models_list.sort(
            key=lambda m: (
                0 if m.get("loaded") else (1 if m.get("installed") else 2),
                1 if m.get("protected") else 0,
                int(m.get("rank_score") if m.get("rank_score") is not None else 500),
                str(m.get("name") or m.get("file") or "").lower(),
            )
        )
    installed_count = sum(1 for m in models_list if m.get("installed"))

    loras_list = [
        item
        for item in lora_entries.values()
        if include_video or item.get("media_type") != "video"
    ]
    loras_list.sort(
        key=lambda m: (
            0 if m.get("installed") else 1,
            0 if m.get("compatible_with_installed", True) else 1,
            int(m.get("rank_score") if m.get("rank_score") is not None else 500),
            str(m.get("name") or m.get("file") or "").lower(),
        )
    )
    lora_installed_count = sum(1 for m in loras_list if m.get("installed"))

    support_list = sorted(
        support_entries.values(),
        key=lambda m: (
            str(m.get("asset_kind") or ""),
            str(m.get("name") or m.get("file") or "").lower(),
        ),
    )

    return sanitize_for_json(
        {
            "ok": True,
            "engine_id": engine.id,
            "adapter": engine.adapter,
            "status": probe_res.status,
            "online": probe_res.online,
            "active_model": active_model,
            "default_model": engine.default_model,
            "node_agent_configured": bool(agent_url),
            "installed_count": installed_count,
            "catalog_count": catalog_count,
            "models": models_list,
            "loras": loras_list,
            "support_assets": support_list,
            "lora_installed_count": lora_installed_count,
            "lora_catalog_count": lora_catalog_count,
            "support_count": len(support_list),
            "catalog_source": _catalog_source_mode() if engine.adapter == "draw_things_grpc" else "probe",
            "active_downloads": get_active_downloads(engine.id),
        }
    )


def load_engine_model(
    engine: EngineConfig,
    req: EngineModelLoadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
    project_store: ProjectStore | None = None,
) -> dict[str, Any]:
    """Select/load a primary model on an engine and optionally sync project/slot overrides."""
    model_name = validate_model_filename(
        req.model,
        allow_repo_slash=(engine.adapter != "draw_things_grpc"),
    )
    if engine.adapter == "draw_things_grpc":
        if is_video_model_spec(model_name):
            raise ValueError(
                f"Video checkpoints are not permitted for still comic panels: {model_name!r}"
            )
        cached_inv = registry.cached_probe(engine).inventory or {}
        inv_model_names = {
            str(m.get("file") or m.get("name") or "").strip()
            for m in (cached_inv.get("models") or [])
            if isinstance(m, dict)
        }
        non_ckpt_names: set[str] = set()
        for bucket_key in ("loras", "control_nets", "upscalers"):
            for item in cached_inv.get(bucket_key) or []:
                fname = (
                    str(item.get("file") or item.get("name") or "").strip()
                    if isinstance(item, dict)
                    else str(item or "").strip()
                )
                if fname:
                    non_ckpt_names.add(fname)
        for m in cached_inv.get("models") or []:
            non_ckpt_names.update(_extract_companion_files(m))
        if model_name not in inv_model_names and (
            model_name in non_ckpt_names or _is_support_asset_filename(model_name)
        ):
            raise ValueError(
                f"{model_name!r} is a LoRA or support asset and cannot be loaded as a primary checkpoint. "
                "Attach LoRAs per panel or character instead."
            )

    _enforce_protected_node_for_model_op(
        engine,
        registry=registry,
        sse_bus=sse_bus,
        model_name=model_name,
        panel_id=f"model_load:{model_name}",
    )

    if req.persist_default:
        if (
            engine.role == "both"
            and engine.adapter == "tiiny_ai"
            and _is_tiiny_image_model(model_name, registry.cached_probe(engine))
        ):
            next_extra = dict(engine.extra or {})
            next_extra["default_image_model"] = model_name
            config_manager.patch_engine(engine.id, {"extra": next_extra})
        else:
            config_manager.patch_engine(engine.id, {"default_model": model_name})
        updated_eng = config_manager.get_engine(engine.id) or engine
    else:
        updated_eng = engine

    load_mode = "configured_default"
    note = ""
    loaded_models_after: list[str] | None = None
    tiiny_npu_used: int | None = None

    if req.prewarm and updated_eng.adapter == "draw_things_grpc":
        agent_url = _node_agent_url(updated_eng)
        if agent_url:
            try:
                _node_agent_request(
                    updated_eng,
                    "/models/load",
                    method="POST",
                    payload={"model": model_name},
                    timeout=10.0,
                )
                load_mode = "node_agent_loaded"
            except Exception as exc:
                note = f"node_agent load failed ({exc}); configured default for next render."
        if load_mode == "configured_default":
            try:
                http_url = discover_drawthings_http_url(updated_eng.endpoint, engine=updated_eng)
                http_req = urllib.request.Request(
                    f"{http_url}/sdapi/v1/options",
                    data=json.dumps({"sd_model_checkpoint": model_name, "model": model_name}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    load_mode = "http_preloaded"
            except Exception:
                try:
                    ep = discover_drawthings_grpc_endpoint("auto", engine=updated_eng, timeout=1.5)
                    ep_host = str(ep.get("host") or "")
                    ep_port = int(ep.get("port") or 7859)
                    use_tls = ep.get("transport", "tls") == "tls"
                    secret = (
                        (os.environ.get(updated_eng.secret_env) or "").strip()
                        if updated_eng.secret_env
                        else None
                    )
                    exists = files_exist_on_drawthings_grpc(
                        ep_host, ep_port, [model_name], shared_secret=secret, use_tls=use_tls, timeout=3.0
                    )
                    if exists.get(model_name):
                        load_mode = "grpc_configured_on_next_render"
                    else:
                        load_mode = "grpc_pending_download"
                        note = f"Model {model_name!r} was not reported in remote FilesExist yet."
                except Exception:
                    load_mode = "grpc_configured_on_next_render"
    elif req.prewarm and updated_eng.adapter == "lm_studio":
        info = _resolve_lmstudio_discovery(updated_eng, timeout=2.0)
        if not info.get("up") or not info.get("url"):
            raise RuntimeError(f"LM Studio unreachable at {updated_eng.endpoint}")
        ctx_len = (updated_eng.extra or {}).get("context_length")
        ok_loaded = ensure_lmstudio_model_loaded(
            str(info["url"]),
            model_name,
            loaded_models=list(info.get("loaded_models") or []),
            context_length=int(ctx_len) if ctx_len is not None else None,
        )
        if not ok_loaded:
            raise RuntimeError(f"LM Studio failed to load model {model_name!r}")
        clear_headroom_cache()
        post_info = _resolve_lmstudio_discovery(updated_eng, timeout=2.0)
        loaded_models_after = list(post_info.get("loaded_models") or [model_name])
        load_mode = "lm_studio_loaded"
    elif req.prewarm and updated_eng.adapter == "tiiny_ai":
        if _is_protected_tiiny_model(model_name):
            load_mode = "tiiny_protected_resident"
        else:
            urls, api_key, caller = _resolve_tiiny_connection(updated_eng)
            if not urls:
                raise RuntimeError("Tiiny NPU endpoint is not configured.")
            info = discover_tiiny(
                urls=urls,
                timeout=2.5,
                include_catalog=True,
                api_key=api_key,
                npu_cap=updated_eng.npu_cap_pct,
                caller=caller,
            )
            if not info.get("up") or not info.get("url"):
                raise RuntimeError(
                    f"Tiiny NPU unreachable at {updated_eng.endpoint}: {info.get('reason')}"
                )
            base_url = str(info["url"])
            img_models = set(info.get("image_models") or [])
            if model_name in img_models:
                res = ensure_tiiny_model_loaded(
                    base_url,
                    model_name,
                    npu_cap=updated_eng.npu_cap_pct,
                    api_key=api_key,
                    caller=caller,
                    catalog_npu_map=info.get("model_npu_map") or {},
                )
            else:
                res = swap_tiiny_chat_model(
                    base_url,
                    model_name,
                    npu_cap=updated_eng.npu_cap_pct,
                    api_key=api_key,
                    caller=caller,
                    catalog_npu_map=info.get("model_npu_map") or {},
                )
            tiiny_npu_used = int(res.get("npu_used") or 0)
            load_mode = f"tiiny_{res.get('status') or 'launched'}"
            try:
                refreshed = registry.probe(updated_eng)
                loaded_models_after = list(refreshed.loaded_models or [])
            except Exception:
                loaded_models_after = [model_name]

    cached = registry.cached_probe(updated_eng)
    cached.active_model = model_name
    if model_name not in cached.models:
        cached.models = [model_name, *cached.models]
    if loaded_models_after is not None:
        cached.loaded_models = loaded_models_after
    if tiiny_npu_used is not None:
        cached.npu_used = tiiny_npu_used
        cached.npu_headroom = max(0, int(updated_eng.npu_cap_pct) - tiiny_npu_used)
    with registry._lock:  # update cached active_model consistently
        registry._probe_cache[updated_eng.id] = cached

    if req.project_slug and project_store is not None:
        if req.slot_id and req.page_number is not None:
            project_store.update_slot_fields(
                req.project_slug,
                req.slot_id,
                {"model_override": model_name},
                page_number=req.page_number,
            )
        else:
            project_store.patch_project(
                req.project_slug,
                ProjectPatchRequest(default_image_engine_id=updated_eng.id),
            )

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": updated_eng.id,
            "status": cached.status,
            "active_model": model_name,
            "summary": f"{updated_eng.name} model set to {model_name} ({load_mode})",
        },
    )
    out: dict[str, Any] = {
        "ok": True,
        "engine_id": updated_eng.id,
        "model": model_name,
        "load_mode": load_mode,
        "persisted_default": req.persist_default,
        "note": note,
    }
    if tiiny_npu_used is not None:
        out["npu_used"] = tiiny_npu_used
    return sanitize_for_json(out)


def unload_engine_model(
    engine: EngineConfig,
    req: EngineModelUnloadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    """Attempt live memory unload via node_agent / LM Studio / Tiiny / HTTP API, and clear active state."""
    target_model = (
        validate_model_filename(
            req.model,
            allow_repo_slash=(engine.adapter != "draw_things_grpc"),
        )
        if req.model
        else None
    )
    if engine.guard_policy is not None and engine.guard_policy.require_human_approval:
        _enforce_protected_node_for_model_op(
            engine,
            registry=registry,
            sse_bus=sse_bus,
            model_name=target_model or engine.default_model or "active_model",
            panel_id=f"model_unload:{target_model or 'active'}",
        )
    unload_mode = "cleared_selection_only"
    note = ""
    unloaded_items: list[str] = []
    remaining_loaded: list[str] | None = None
    tiiny_npu_used: int | None = None

    if engine.adapter == "draw_things_grpc":
        agent_url = _node_agent_url(engine)
        if agent_url:
            try:
                agent_res = _node_agent_request(
                    engine,
                    "/models/unload",
                    method="POST",
                    payload={"reason": req.reason or "PanelPress unload request"},
                    timeout=15.0,
                )
                unload_mode = str(agent_res.get("mode") or "node_agent_unloaded")
                note = str(agent_res.get("note") or "")
            except Exception as exc:
                note = f"node_agent unload failed ({exc}); cleared selection locally."

        if unload_mode == "cleared_selection_only":
            try:
                http_url = discover_drawthings_http_url(engine.endpoint, engine=engine)
                http_req = urllib.request.Request(
                    f"{http_url}/sdapi/v1/unload-checkpoint",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    unload_mode = "http_unloaded"
            except Exception:
                if not note:
                    note = (
                        "Draw Things gRPC does not expose a native remote memory-evict RPC; "
                        "cleared active model selection. Configure node_agent_url to recycle headless gRPCServerCLI."
                    )
    elif engine.adapter == "ollama" and engine.endpoint:
        cached_model = target_model or registry.cached_probe(engine).active_model or engine.default_model
        if cached_model:
            try:
                http_req = urllib.request.Request(
                    f"{engine.endpoint.rstrip('/')}/api/generate",
                    data=json.dumps({"model": cached_model, "keep_alive": 0}).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(http_req, timeout=8.0):
                    unload_mode = "ollama_unloaded"
            except Exception as exc:
                note = f"Ollama keep_alive=0 request failed ({exc}); cleared selection locally."
    elif engine.adapter == "lm_studio":
        info = _resolve_lmstudio_discovery(engine, timeout=2.0)
        if not info.get("up") or not info.get("url"):
            note = f"LM Studio unreachable at {engine.endpoint}; cleared local selection."
        else:
            base_url = str(info["url"]).rstrip("/")
            inst_map: dict[str, list[str]] = dict(info.get("loaded_instance_ids") or {})
            evict_ids: list[str] = []
            for loaded_mid, inst_list in inst_map.items():
                if target_model and loaded_mid != target_model:
                    continue
                if is_embedding_model_id(loaded_mid):
                    continue
                for inst_id in inst_list:
                    if inst_id and inst_id not in evict_ids:
                        evict_ids.append(inst_id)
            if not evict_ids:
                unload_mode = "lm_studio_already_unloaded"
                note = "No loaded LM Studio LLM instances matched."
            else:
                errors: list[str] = []
                for inst_id in evict_ids:
                    u_req = urllib.request.Request(
                        f"{base_url}/api/v1/models/unload",
                        data=json.dumps({"instance_id": inst_id}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(u_req, timeout=45.0) as resp:
                            resp.read()
                        unloaded_items.append(inst_id)
                    except Exception as exc:
                        errors.append(f"{inst_id}: {exc}")
                clear_headroom_cache()
                if errors and not unloaded_items:
                    raise RuntimeError(f"LM Studio unload failed: {'; '.join(errors)}")
                unload_mode = "lm_studio_unloaded"
                post_info = _resolve_lmstudio_discovery(engine, timeout=2.0)
                remaining_loaded = list(post_info.get("loaded_models") or [])
                if errors:
                    note = f"Unloaded {len(unloaded_items)}; partial errors: {'; '.join(errors)}"
    elif engine.adapter == "tiiny_ai":
        if target_model and _is_protected_tiiny_model(target_model):
            raise ValueError(
                f"Refusing to stop protected Tiiny resident service {target_model!r}."
            )
        urls, api_key, caller = _resolve_tiiny_connection(engine)
        info = discover_tiiny(
            urls=urls,
            timeout=2.5,
            include_catalog=False,
            api_key=api_key,
            npu_cap=engine.npu_cap_pct,
            caller=caller,
        )
        if not info.get("up") or not info.get("url"):
            note = f"Tiiny NPU unreachable at {engine.endpoint}; cleared local selection."
        else:
            base_url = str(info["url"])
            running_set = set(info.get("running_models") or [])
            if target_model:
                to_stop = [target_model] if target_model in running_set else []
            else:
                seen_stop: set[str] = set()
                to_stop = []
                for bucket_key in ("running_chat_models", "running_image_models"):
                    for mid in info.get(bucket_key) or []:
                        if mid and mid not in seen_stop and not _is_protected_tiiny_model(mid):
                            seen_stop.add(mid)
                            to_stop.append(mid)
            if not to_stop:
                unload_mode = "tiiny_already_stopped"
                note = "No non-protected Tiiny models were running."
            else:
                for mid in to_stop:
                    stop_res = stop_tiiny_model(
                        base_url,
                        mid,
                        api_key=api_key,
                        caller=caller,
                    )
                    unloaded_items.append(mid)
                    tiiny_npu_used = int(stop_res.get("npu_used") or 0)
                unload_mode = "tiiny_stopped"
                try:
                    refreshed = registry.probe(engine)
                    remaining_loaded = list(refreshed.loaded_models or [])
                    tiiny_npu_used = refreshed.npu_used
                except Exception:
                    remaining_loaded = [m for m in running_set if m not in set(unloaded_items)]
    elif engine.adapter == "comfyui":
        comfy_adp = registry.get_image_adapter("comfyui")
        unload_fn = getattr(comfy_adp, "unload_models", None) if comfy_adp is not None else None
        if callable(unload_fn):
            try:
                unload_res = unload_fn(engine)
                if isinstance(unload_res, dict):
                    unload_mode = str(unload_res.get("unload_mode") or "comfyui_freed")
                    note = str(unload_res.get("note") or "")
                else:
                    unload_mode = "comfyui_freed"
            except Exception as exc:
                note = f"ComfyUI /free failed ({exc}); cleared local selection."
    elif engine.adapter == "mlx_local":
        mlx_adp = registry.get_writer_adapter("mlx_local")
        clear_fn = getattr(mlx_adp, "clear_cache", None) if mlx_adp is not None else None
        if callable(clear_fn):
            clear_fn()
            unload_mode = "mlx_cache_cleared"
            remaining_loaded = []
    elif engine.adapter == "qwen3_tts":
        tts_adp = registry.get_tts_adapter("qwen3_tts")
        clear_fn = getattr(tts_adp, "clear_cache", None) if tts_adp is not None else None
        if callable(clear_fn):
            clear_fn()
            unload_mode = "qwen3_tts_cache_cleared"
            remaining_loaded = []

    if req.clear_default:
        if (
            engine.role == "both"
            and engine.adapter == "tiiny_ai"
            and target_model
            and _is_tiiny_image_model(target_model, registry.cached_probe(engine))
        ):
            next_extra = dict(engine.extra or {})
            next_extra["default_image_model"] = None
            config_manager.patch_engine(engine.id, {"extra": next_extra})
        else:
            config_manager.patch_engine(engine.id, {"default_model": None})

    cached = registry.cached_probe(engine)
    if remaining_loaded is not None:
        cached.loaded_models = remaining_loaded
        cached.active_model = remaining_loaded[0] if remaining_loaded else None
    elif target_model:
        cached.loaded_models = [m for m in cached.loaded_models if m != target_model]
        if cached.active_model == target_model:
            cached.active_model = cached.loaded_models[0] if cached.loaded_models else None
    else:
        cached.active_model = None
        if engine.adapter in {"lm_studio", "ollama", "mlx_local", "qwen3_tts"}:
            cached.loaded_models = []
    if tiiny_npu_used is not None:
        cached.npu_used = tiiny_npu_used
        cached.npu_headroom = max(0, int(engine.npu_cap_pct) - tiiny_npu_used)
    with registry._lock:
        registry._probe_cache[engine.id] = cached

    sse_bus.publish_all(
        "engine.status",
        {
            "engine_id": engine.id,
            "status": cached.status,
            "active_model": cached.active_model,
            "summary": f"{engine.name} model unloaded ({unload_mode})",
        },
    )
    out: dict[str, Any] = {
        "ok": True,
        "engine_id": engine.id,
        "unload_mode": unload_mode,
        "cleared_default": req.clear_default,
        "unloaded": unloaded_items,
        "note": note,
    }
    if tiiny_npu_used is not None:
        out["npu_used"] = tiiny_npu_used
    return sanitize_for_json(out)


def _stream_download_to_path(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None,
    on_progress: Any,
    timeout: float = 1800.0,
) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "PanelPress/1.0"})
    hasher = hashlib.sha256()
    bytes_done = 0
    last_emit = 0.0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_len = resp.headers.get("Content-Length")
        bytes_total = int(raw_len) if raw_len and raw_len.isdigit() else 0
        with dest_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                hasher.update(chunk)
                bytes_done += len(chunk)
                now = time.monotonic()
                if (now - last_emit) >= 0.25 or (bytes_total and bytes_done >= bytes_total):
                    last_emit = now
                    on_progress(bytes_done, bytes_total)
    digest_hex = hasher.hexdigest().lower()
    if expected_sha256:
        clean_expected = expected_sha256.strip().lower()
        if digest_hex != clean_expected:
            raise ValueError(
                f"SHA-256 mismatch for {dest_path.name}: expected {clean_expected}, got {digest_hex}"
            )
    return digest_hex, bytes_done


def _resolve_download_staging_dir(config_manager: ConfigManager | None) -> Path | None:
    """Resolve model download staging directory on persistent/mounted storage instead of /tmp."""
    env_tmp = (os.environ.get("PANELPRESS_TMP_DIR") or "").strip()
    if env_tmp:
        target = Path(env_tmp).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target
    if config_manager is not None:
        raw_proj = str(config_manager.load().server.projects_dir or "").strip()
        if raw_proj:
            target = Path(raw_proj).expanduser().resolve() / ".tmp"
            target.mkdir(parents=True, exist_ok=True)
            return target
    return None


def _run_download_job(
    *,
    job_id: str,
    engine: EngineConfig,
    filename: str,
    download_url: str,
    sha256: str | None,
    set_as_default: bool,
    companion_files: list[str] | None = None,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    _update_download_job(
        job_id,
        engine_id=engine.id,
        model=filename,
        status="started",
        message=f"Starting download of {filename}",
        sse_bus=sse_bus,
    )
    companions_installed: list[str] = []
    try:
        agent_url = _node_agent_url(engine)
        if agent_url:
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="downloading",
                message=f"Node agent downloading {filename}",
                sse_bus=sse_bus,
            )
            agent_res = _node_agent_request(
                engine,
                "/models/download",
                method="POST",
                payload={
                    "filename": filename,
                    "url": download_url,
                    "sha256": sha256,
                },
                timeout=1800.0,
            )
            bytes_total = int(agent_res.get("bytes") or 0)
            invalidate_drawthings_grpc_cache(engine.id)
            if set_as_default:
                config_manager.patch_engine(engine.id, {"default_model": filename})
            registry.remove_cached_probe(engine.id)
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="completed",
                bytes_done=bytes_total,
                bytes_total=bytes_total,
                message=f"Downloaded {filename} via node agent",
                sse_bus=sse_bus,
            )
            sse_bus.publish_all(
                "engine.status",
                {
                    "engine_id": engine.id,
                    "summary": f"Installed {filename} via node agent",
                },
            )
            return {
                "ok": True,
                "job_id": job_id,
                "engine_id": engine.id,
                "model": filename,
                "via": "node_agent",
                "bytes": bytes_total,
                "sha256": agent_res.get("sha256"),
                "set_as_default": set_as_default,
                "companions_installed": companions_installed,
            }

        clean_companions = [
            str(c).strip()
            for c in (companion_files or [])
            if str(c).strip() and str(c).strip() != filename
        ]
        missing_companions: list[str] = list(clean_companions)
        if clean_companions:
            cached = registry.cached_probe(engine)
            inv = cached.inventory if isinstance(cached.inventory, dict) else {}
            known_present = {
                str(f).strip()
                for f in (list(inv.get("files") or []) + [
                    m.get("file") for m in (inv.get("models") or []) if isinstance(m, dict)
                ])
                if str(f).strip()
            }
            try:
                sec = (os.environ.get(engine.secret_env) or "").strip() or None if engine.secret_env else None
                ep = discover_drawthings_grpc_endpoint("auto", engine=engine, shared_secret=sec, timeout=2.0)
                exists_map = files_exist_on_drawthings_grpc(
                    str(ep["host"]),
                    int(ep["port"]),
                    clean_companions,
                    shared_secret=sec,
                    use_tls=ep.get("transport", "tls") == "tls",
                    timeout=5.0,
                )
                for cf, present in (exists_map or {}).items():
                    if present:
                        known_present.add(cf)
            except Exception:
                pass
            missing_companions = [cf for cf in clean_companions if cf not in known_present]

        staging_dir = _resolve_download_staging_dir(config_manager)
        with tempfile.TemporaryDirectory(
            prefix="panelpress-dl-",
            dir=str(staging_dir) if staging_dir is not None else None,
        ) as tmp_dir:
            tmp_root = Path(tmp_dir)
            for idx, comp in enumerate(missing_companions, start=1):
                comp_url = validate_download_url(f"{DRAWTHINGS_CDN_BASE}/{urllib.parse.quote(comp)}")
                comp_file = tmp_root / comp
                _stream_download_to_path(
                    comp_url,
                    comp_file,
                    expected_sha256=None,
                    on_progress=lambda done, total, _comp=comp, _idx=idx: _update_download_job(
                        job_id,
                        engine_id=engine.id,
                        model=filename,
                        status="downloading",
                        bytes_done=done,
                        bytes_total=total,
                        message=f"Downloading companion {_comp} ({_idx}/{len(missing_companions)})",
                        sse_bus=sse_bus,
                    ),
                )
                _update_download_job(
                    job_id,
                    engine_id=engine.id,
                    model=filename,
                    status="uploading",
                    bytes_done=0,
                    bytes_total=comp_file.stat().st_size,
                    message=f"Uploading companion {comp} ({idx}/{len(missing_companions)})",
                    sse_bus=sse_bus,
                )
                upload_file_to_drawthings_grpc(
                    comp_file,
                    remote_filename=comp,
                    engine=engine,
                    skip_if_exists=True,
                    progress_cb=lambda sent, total, _comp=comp, _idx=idx: _update_download_job(
                        job_id,
                        engine_id=engine.id,
                        model=filename,
                        status="uploading",
                        bytes_done=sent,
                        bytes_total=total,
                        message=f"Uploading companion {_comp} ({_idx}/{len(missing_companions)})",
                        sse_bus=sse_bus,
                    ),
                )
                comp_file.unlink(missing_ok=True)
                companions_installed.append(comp)

            tmp_file = tmp_root / filename
            digest_hex, bytes_done = _stream_download_to_path(
                download_url,
                tmp_file,
                expected_sha256=sha256,
                on_progress=lambda done, total: _update_download_job(
                    job_id,
                    engine_id=engine.id,
                    model=filename,
                    status="downloading",
                    bytes_done=done,
                    bytes_total=total,
                    message=f"Downloading {filename}",
                    sse_bus=sse_bus,
                ),
            )
            _update_download_job(
                job_id,
                engine_id=engine.id,
                model=filename,
                status="uploading",
                bytes_done=0,
                bytes_total=bytes_done,
                message=f"Streaming {filename} to Draw Things gRPC",
                sse_bus=sse_bus,
            )
            upload_res = upload_file_to_drawthings_grpc(
                tmp_file,
                remote_filename=filename,
                engine=engine,
                progress_cb=lambda sent, total: _update_download_job(
                    job_id,
                    engine_id=engine.id,
                    model=filename,
                    status="uploading",
                    bytes_done=sent,
                    bytes_total=total,
                    message=f"Uploading {filename} to Draw Things",
                    sse_bus=sse_bus,
                ),
            )
        invalidate_drawthings_grpc_cache(engine.id)
        if set_as_default:
            config_manager.patch_engine(engine.id, {"default_model": filename})
        registry.remove_cached_probe(engine.id)
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="completed",
            bytes_done=bytes_done,
            bytes_total=bytes_done,
            message=f"Installed {filename} via Draw Things UploadFile",
            sse_bus=sse_bus,
        )
        sse_bus.publish_all(
            "engine.status",
            {
                "engine_id": engine.id,
                "summary": f"Installed {filename} on {engine.name}",
            },
        )
        return {
            "ok": True,
            "job_id": job_id,
            "engine_id": engine.id,
            "model": filename,
            "via": "grpc_upload",
            "bytes": bytes_done,
            "sha256": digest_hex,
            "upload": upload_res,
            "set_as_default": set_as_default,
            "companions_installed": companions_installed,
        }
    except Exception as exc:
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="failed",
            message=str(exc),
            sse_bus=sse_bus,
        )
        raise


def _resolve_catalog_companions(filename: str) -> list[str]:
    """Return filtered companion filenames required by a catalog checkpoint."""
    clean_name = str(filename or "").strip()
    if not clean_name:
        return []
    catalog = fetch_drawthings_catalog()
    for item in catalog:
        if item.get("file") == clean_name or item.get("name") == clean_name:
            out: list[str] = []
            seen: set[str] = set()
            for comp in item.get("companion_files") or []:
                cs = str(comp or "").strip()
                if cs and cs != clean_name and cs not in seen:
                    seen.add(cs)
                    out.append(cs)
            return out
    return []


def _resolve_catalog_download(filename: str) -> tuple[str, str]:
    """Return `(download_url, asset_kind)` across checkpoints, LoRAs, and known companions."""
    catalog = fetch_drawthings_catalog()
    for item in catalog:
        if item.get("file") == filename or item.get("name") == filename:
            dl = str(item.get("download_url") or "").strip()
            if dl:
                return dl, str(item.get("asset_kind") or "checkpoint")

    lora_catalog = fetch_drawthings_lora_catalog()
    for item in lora_catalog:
        if item.get("file") == filename or item.get("name") == filename:
            dl = str(item.get("download_url") or "").strip()
            if dl:
                return dl, "lora"

    for item in catalog:
        if filename in (item.get("companion_files") or []):
            return f"{DRAWTHINGS_CDN_BASE}/{urllib.parse.quote(filename)}", "support"

    return "", "checkpoint"


def download_engine_model(
    engine: EngineConfig,
    req: EngineModelDownloadRequest,
    *,
    config_manager: ConfigManager,
    registry: EngineRegistry,
    sse_bus: SSEBus,
) -> dict[str, Any]:
    """Download a model checkpoint, LoRA, or companion asset to the engine."""
    if engine.adapter != "draw_things_grpc":
        raise ValueError(
            f"Remote model download is only supported for 'draw_things_grpc' engines, got {engine.adapter!r}"
        )

    filename = validate_model_filename(req.model)
    if not (filename.endswith(".ckpt") or filename.endswith(".ckpt-tensordata")):
        raise ValueError(
            f"Draw Things assets must end with .ckpt or .ckpt-tensordata, got {filename!r}"
        )
    if _is_video_catalog_entry(filename):
        raise ValueError(f"Video checkpoints are not permitted for still comic panels: {filename!r}")

    job_id = f"dl_{uuid4().hex[:10]}"
    _enforce_protected_node_for_model_op(
        engine,
        registry=registry,
        sse_bus=sse_bus,
        model_name=filename,
        panel_id=f"model_download:{filename}",
        job_id=job_id,
    )

    resolved_url = (req.download_url or "").strip()
    catalog_url, matched_kind = _resolve_catalog_download(filename)
    if not resolved_url:
        resolved_url = catalog_url
    if not resolved_url:
        raise ValueError(
            f"No download_url provided and {filename!r} was not found in the Draw Things catalog"
        )
    validated_url = validate_download_url(resolved_url)
    effective_set_as_default = bool(req.set_as_default and matched_kind == "checkpoint")
    companions_for_job = (
        _resolve_catalog_companions(filename)
        if (bool(getattr(req, "include_companions", True)) and matched_kind == "checkpoint")
        else []
    )

    if req.async_download:
        _update_download_job(
            job_id,
            engine_id=engine.id,
            model=filename,
            status="started",
            message=f"Queued download of {filename}",
            sse_bus=sse_bus,
        )

        def _bg() -> None:
            try:
                _run_download_job(
                    job_id=job_id,
                    engine=engine,
                    filename=filename,
                    download_url=validated_url,
                    sha256=req.sha256,
                    set_as_default=effective_set_as_default,
                    companion_files=companions_for_job,
                    config_manager=config_manager,
                    registry=registry,
                    sse_bus=sse_bus,
                )
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()
        return sanitize_for_json(
            {
                "ok": True,
                "queued": True,
                "job_id": job_id,
                "engine_id": engine.id,
                "model": filename,
                "asset_kind": matched_kind,
                "status": "started",
                "companion_files": companions_for_job,
            }
        )

    res = _run_download_job(
        job_id=job_id,
        engine=engine,
        filename=filename,
        download_url=validated_url,
        sha256=req.sha256,
        set_as_default=effective_set_as_default,
        companion_files=companions_for_job,
        config_manager=config_manager,
        registry=registry,
        sse_bus=sse_bus,
    )
    res["asset_kind"] = matched_kind
    return sanitize_for_json(res)


def recommend_models_for_style(
    engine: EngineConfig,
    style_preset: str | None,
    *,
    registry: EngineRegistry,
    vram_gb: float | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Rank installed models on `engine` for a canonical style preset or genre alias."""
    from panelpress.style_presets import resolve_style_preset

    resolved = resolve_style_preset(style_preset)
    genre_key = str(resolved["id"]) if resolved is not None else str(style_preset or "").strip()
    if not genre_key:
        return []
    listed = list_engine_models(
        engine,
        registry=registry,
        include_catalog=False,
        include_video=False,
        genre=genre_key,
        vram_gb=vram_gb,
    )
    installed_files = [
        str(m.get("file") or "").strip()
        for m in (listed.get("models") or [])
        if isinstance(m, dict) and m.get("installed") and m.get("file")
    ]
    recs = recommend_models(
        genre=genre_key,
        vram_gb=vram_gb,
        runtime=engine.adapter,
        installed_models=installed_files,
        asset_kind="checkpoint",
        include_uninstalled=False,
        limit=max(1, int(limit)),
    )
    return [r.model_dump(mode="json") for r in recs]

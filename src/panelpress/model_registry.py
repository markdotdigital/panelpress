"""Declarative Model Capability Registry & genre-ranked recommendation engine."""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from panelpress.style_presets import _PRESET_ALIASES, GENRE_STYLE_PRESETS

PromptSyntax = Literal[
    "natural_prose",
    "booru_tags",
    "hybrid_sdxl",
    "zimage_izt",
]

LoraFormat = Literal[
    "flux",
    "sdxl",
    "pony_sdxl",
    "qwen_image",
    "qwen_image_2.1",
    "z_image",
    "none",
]


class SamplerDefaultsSpec(BaseModel):
    sampler: str = "DPM++ 2M AYS"
    comfy_sampler: str = "dpmpp_2m"
    comfy_scheduler: str = "karras"
    steps: int = Field(default=28, ge=1, le=150)
    cfg_scale: float = Field(default=5.0, ge=0.0, le=30.0)
    guidance_embed: float | None = None
    clip_skip: int = Field(default=1, ge=1, le=4)
    shift: float | None = None
    hires_fix: bool | None = None
    resolution_dependent_shift: bool | None = None
    negative_prompt_supported: bool = True


class ModelCapabilitySpec(BaseModel):
    id: str
    display_name: str
    family: str
    arch_group: str
    asset_kind: Literal["checkpoint", "lora", "control"] = "checkpoint"
    aliases: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    min_vram_gb: float = Field(default=8.0, ge=0.0)
    footprint_gb: float = Field(default=8.0, ge=0.0)
    max_refs: int = Field(default=0, ge=0)
    cost_tier: Literal["free_local", "low", "medium", "high"] = "free_local"
    cost_per_image_usd: float | None = Field(default=None, ge=0.0)
    provider_model_id: str | None = None
    lora_format: LoraFormat = "none"
    prompt_syntax: PromptSyntax = "natural_prose"
    sampler_defaults: SamplerDefaultsSpec = Field(default_factory=SamplerDefaultsSpec)
    recommended_genres: dict[str, int] = Field(default_factory=dict)
    supports_inpaint: bool = True
    supports_kontext: bool = False
    supports_multi_ref: bool = False
    default_resolution: tuple[int, int] = (1024, 1024)
    runtime_compatibility: list[str] = Field(default_factory=list)
    comfyui_workflow_template: str | None = None
    purpose_tags: list[str] = Field(default_factory=list)
    style_tags: list[str] = Field(default_factory=list)
    charsheet_warnings: list[str] = Field(default_factory=list)
    architecture_notes: str = ""
    rank_score: int | None = None
    recommended_for: str = ""
    drawthings_version: str = ""
    drawthings_modifier: str = ""
    reference_prompt_style: str = ""


class ModelRecommendation(BaseModel):
    model_id: str
    spec_id: str
    display_name: str
    family: str
    arch_group: str
    score: float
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


_BUNDLED_REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "model_registry.yaml"
_REGISTRY_CACHE_LOCK = threading.RLock()
_REGISTRY_CACHE: dict[tuple[str | None, str], ModelRegistry] = {}

_SUPPORT_ASSET_MARKERS: tuple[str, ...] = (
    "_vae",
    "vae_",
    "clip_vit",
    "open_clip",
    "text_encoder",
    "t5_xxl",
    "t5_encoder",
    "umt5",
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

_CANONICAL_GENRE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "color_shonen": ("color_shonen", "shonen_action", "anime", "graphic_novel"),
    "bw_noir_manga": ("bw_noir_manga", "manga_bw", "seinen_noir", "anime"),
    "cyberpunk_hyperreal": ("cyberpunk_hyperreal", "cyberpunk_neon", "cyberpunk", "photoreal", "sci_fi"),
    "vice_sunset_gta": ("vice_sunset_gta", "photoreal", "cyberpunk_hyperreal", "graphic_novel"),
    "horror_occult": ("horror_occult", "bw_noir_manga", "photoreal", "graphic_novel"),
    "whimsical_fantasy": ("whimsical_fantasy", "anime", "photoreal", "graphic_novel"),
    "slice_of_life_indie": ("slice_of_life_indie", "anime", "photoreal", "graphic_novel"),
    "anime": ("anime", "color_shonen", "bw_noir_manga"),
    "manga_bw": ("manga_bw", "bw_noir_manga", "seinen_noir", "anime"),
    "seinen_noir_manga": ("bw_noir_manga", "manga_bw", "seinen_noir", "anime"),
    "cyberpunk_neon": ("cyberpunk_hyperreal", "cyberpunk_neon", "cyberpunk", "photoreal", "sci_fi"),
    "photoreal": ("photoreal", "cyberpunk_hyperreal", "vice_sunset_gta"),
    "charsheet": ("charsheet", "cast_adherence"),
    "environment": ("environment", "photoreal"),
    "shonen_action": ("shonen_action", "color_shonen", "anime"),
    "ligne_claire_euro": ("ligne_claire_euro", "whimsical_fantasy", "slice_of_life_indie", "graphic_novel"),
    "ukiyoe_woodblock": ("ukiyoe_woodblock", "anime", "whimsical_fantasy", "graphic_novel"),
    "retro_ova_anime": ("retro_ova_anime", "anime", "color_shonen", "cyberpunk_hyperreal"),
    "risograph_zine": ("risograph_zine", "slice_of_life_indie", "vice_sunset_gta", "graphic_novel"),
    "vintage_pulp_halftone": ("vintage_pulp_halftone", "vice_sunset_gta", "color_shonen", "graphic_novel"),
    "gouache_impasto_epic": ("gouache_impasto_epic", "whimsical_fantasy", "horror_occult", "photoreal"),
    "sumie_brush_scroll": ("sumie_brush_scroll", "bw_noir_manga", "manga_bw", "anime"),
    "art_nouveau_mucha": ("art_nouveau_mucha", "whimsical_fantasy", "ligne_claire_euro", "gouache_impasto_epic"),
    "pixel_art_16bit": ("pixel_art_16bit", "cyberpunk_hyperreal", "retro_ova_anime", "risograph_zine"),
    "papercut_diorama": ("papercut_diorama", "whimsical_fantasy", "risograph_zine", "slice_of_life_indie"),
    "stained_glass_gothic": ("stained_glass_gothic", "horror_occult", "art_nouveau_mucha", "whimsical_fantasy"),
    "blueprint_cyber_manual": ("blueprint_cyber_manual", "cyberpunk_hyperreal", "ligne_claire_euro", "risograph_zine"),
    "woodcut_linocut_noir": ("woodcut_linocut_noir", "bw_noir_manga", "sumie_brush_scroll", "horror_occult"),
    "claymation_stopmotion": ("claymation_stopmotion", "papercut_diorama", "whimsical_fantasy", "gouache_impasto_epic"),
    "art_deco_gilded_noir": ("art_deco_gilded_noir", "art_nouveau_mucha", "vice_sunset_gta", "bw_noir_manga"),
    "chiaroscuro_charcoal_sketch": ("chiaroscuro_charcoal_sketch", "woodcut_linocut_noir", "sumie_brush_scroll", "bw_noir_manga"),
    "vaporwave_dreamscape": ("vaporwave_dreamscape", "cyberpunk_hyperreal", "vice_sunset_gta", "risograph_zine"),
    "botanical_illuminated_codex": ("botanical_illuminated_codex", "art_nouveau_mucha", "whimsical_fantasy", "watercolor_fable"),
}


def _normalize_genre_token(genre: str | None) -> str:
    raw = str(genre or "").strip().lower()
    if not raw:
        return ""
    return re.sub(r"[\s\-/&]+", "_", raw).strip("_")


def _resolve_weighted_genre_keys(genre: str | None) -> list[tuple[str, float]]:
    norm = _normalize_genre_token(genre)
    if not norm:
        return []
    base_keys: list[tuple[str, float]] = [(norm, 1.0)]
    exact_matched = False
    if norm in _PRESET_ALIASES:
        canonical = _PRESET_ALIASES[norm]
        if canonical != norm:
            base_keys.append((canonical, 0.94))
        exact_matched = True
    elif norm in GENRE_STYLE_PRESETS or norm in _CANONICAL_GENRE_FALLBACKS:
        exact_matched = True
    else:
        for preset_id, preset in GENRE_STYLE_PRESETS.items():
            if any(_normalize_genre_token(kw) == norm for kw in preset.get("keywords") or []):
                if preset_id != norm:
                    base_keys.append((preset_id, 0.94))
                exact_matched = True

    if exact_matched:
        expanded: list[tuple[str, float]] = []
        seen: set[str] = set()
        for k, w in base_keys:
            if k not in seen:
                seen.add(k)
                expanded.append((k, w))
            for fb in _CANONICAL_GENRE_FALLBACKS.get(k, ()):
                if fb not in seen:
                    seen.add(fb)
                    expanded.append((fb, 0.94))
        return expanded

    expanded = [(norm, 1.0)]
    seen = {norm}
    if "_" in norm:
        sub_stop = {"the", "and", "for", "with", "from", "into", "style"}
        token_hit_idx = 0
        for tok in norm.split("_"):
            if len(tok) < 3 or tok in sub_stop:
                continue
            matched_for_tok: list[str] = []
            if tok in _PRESET_ALIASES:
                matched_for_tok.append(_PRESET_ALIASES[tok])
            if tok in GENRE_STYLE_PRESETS or tok in _CANONICAL_GENRE_FALLBACKS:
                matched_for_tok.append(tok)
            for preset_id, preset in GENRE_STYLE_PRESETS.items():
                if any(_normalize_genre_token(kw) == tok for kw in preset.get("keywords") or []):
                    matched_for_tok.append(preset_id)
            if matched_for_tok:
                weight = 0.94 if token_hit_idx == 0 else 0.86
                for mk in matched_for_tok:
                    if mk not in seen:
                        seen.add(mk)
                        expanded.append((mk, weight))
                token_hit_idx += 1
    return expanded


def _resolve_genre_keys(genre: str | None) -> list[str]:
    return [k for k, _ in _resolve_weighted_genre_keys(genre)]


def _deep_merge_spec_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if val is None:
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_spec_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _extract_raw_entries(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        models = payload.get("models")
        if isinstance(models, list):
            return [dict(item) for item in models if isinstance(item, dict)]
        if isinstance(models, dict):
            out: list[dict[str, Any]] = []
            for k, v in models.items():
                if isinstance(v, dict):
                    entry = dict(v)
                    entry.setdefault("id", str(k))
                    out.append(entry)
            return out
        if "id" in payload:
            return [dict(payload)]
        # Map of id -> spec dict
        out = []
        for k, v in payload.items():
            if isinstance(v, dict) and k != "version":
                entry = dict(v)
                entry.setdefault("id", str(k))
                out.append(entry)
        return out
    return []


def _read_yaml_raw(path: Path) -> Any:
    if not path.is_file():
        return None
    raw_text = path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return None
    return yaml.safe_load(raw_text)


def _strip_model_ext(name: str) -> str:
    low = name.strip().lower()
    for ext in (".ckpt-tensordata", ".safetensors", ".ckpt", ".gguf", ".pt", ".bin"):
        if low.endswith(ext):
            return low[: -len(ext)]
    return low


def _is_support_asset_name(name_low: str) -> bool:
    return any(tok in name_low for tok in _SUPPORT_ASSET_MARKERS)


class ModelRegistry:
    """In-memory resolved model capability registry supporting deterministic lookup & recommendations."""

    def __init__(self, specs: list[ModelCapabilitySpec]) -> None:
        self._specs: list[ModelCapabilitySpec] = list(specs)
        self._by_id: dict[str, ModelCapabilitySpec] = {s.id.lower(): s for s in self._specs}
        self._by_alias: dict[str, list[ModelCapabilitySpec]] = {}
        for spec in self._specs:
            for alias in spec.aliases:
                al = alias.strip().lower()
                if not al:
                    continue
                self._by_alias.setdefault(al, []).append(spec)
                al_base = al.rsplit("/", 1)[-1]
                if al_base != al:
                    self._by_alias.setdefault(al_base, []).append(spec)
                al_stem = _strip_model_ext(al_base)
                if al_stem and al_stem != al_base:
                    self._by_alias.setdefault(al_stem, []).append(spec)

    @property
    def specs(self) -> list[ModelCapabilitySpec]:
        return list(self._specs)

    def get(self, spec_id: str) -> ModelCapabilitySpec | None:
        return self._by_id.get(str(spec_id or "").strip().lower())

    def resolve(
        self,
        model_name: str | None,
        *,
        adapter: str | None = None,
        asset_kind: str | None = None,
    ) -> ModelCapabilitySpec | None:
        raw = str(model_name or "").strip()
        if not raw:
            return None
        low = raw.lower()
        if _is_support_asset_name(low):
            return None

        basename = low.rsplit("/", 1)[-1]
        stem = _strip_model_ext(basename)
        adp_low = str(adapter or "").strip().lower()
        kind_low = str(asset_kind or "").strip().lower() or None

        def _pick_preferred(cands: list[ModelCapabilitySpec]) -> ModelCapabilitySpec | None:
            filtered = [c for c in cands if not kind_low or c.asset_kind == kind_low]
            if not filtered:
                return None
            ordered = sorted(
                filtered,
                key=lambda s: (
                    0 if (adp_low and adp_low in s.runtime_compatibility) else 1,
                    s.id,
                ),
            )
            return ordered[0]

        # 1. Exact id or alias match
        for probe_key in (low, basename, stem):
            if probe_key in self._by_id:
                cand = self._by_id[probe_key]
                if not kind_low or cand.asset_kind == kind_low:
                    return cand
            alias_hits = self._by_alias.get(probe_key)
            if alias_hits:
                picked = _pick_preferred(alias_hits)
                if picked is not None:
                    return picked

        # 2. Longest / most-specific pattern match
        best_score: tuple[int, int, str] | None = None
        best_spec: ModelCapabilitySpec | None = None
        for spec in self._specs:
            if kind_low and spec.asset_kind != kind_low:
                continue
            for pat in spec.patterns:
                pat_low = pat.strip().lower()
                if not pat_low:
                    continue
                matched = False
                if any(ch in pat_low for ch in ("*", "?", "[")):
                    matched = fnmatch.fnmatchcase(low, pat_low) or fnmatch.fnmatchcase(basename, pat_low)
                    specificity = len(pat_low.replace("*", "").replace("?", ""))
                else:
                    matched = pat_low in low
                    specificity = len(pat_low)
                if not matched:
                    continue
                runtime_score = 1 if (adp_low and adp_low in spec.runtime_compatibility) else 0
                # Maximize specificity & runtime_score; break ties deterministically by spec.id ASC
                cand_key = (specificity, runtime_score)
                if best_spec is None or best_score is None:
                    best_score = (cand_key[0], cand_key[1], spec.id)
                    best_spec = spec
                else:
                    prev_spec_key = (best_score[0], best_score[1])
                    if cand_key > prev_spec_key or (cand_key == prev_spec_key and spec.id < best_score[2]):
                        best_score = (cand_key[0], cand_key[1], spec.id)
                        best_spec = spec

        return best_spec

    def recommend(
        self,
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
    ) -> list[ModelRecommendation]:
        weighted_genre_keys = _resolve_weighted_genre_keys(genre)
        genre_keys = [k for k, _ in weighted_genre_keys]
        rt_low = str(runtime or "").strip().lower() or None
        kind_low = str(asset_kind or "checkpoint").strip().lower()

        candidates: list[tuple[str, ModelCapabilitySpec, bool]] = []
        matched_spec_ids: set[str] = set()

        if installed_models is not None:
            seen_installed: set[str] = set()
            for raw_m in installed_models:
                m_str = str(raw_m or "").strip()
                if not m_str or m_str in seen_installed:
                    continue
                seen_installed.add(m_str)
                spec = self.resolve(m_str, adapter=rt_low)
                if spec is not None and spec.asset_kind == kind_low:
                    candidates.append((m_str, spec, True))
                    matched_spec_ids.add(spec.id)
            if include_uninstalled:
                for spec in self._specs:
                    if spec.asset_kind == kind_low and spec.id not in matched_spec_ids:
                        candidates.append((spec.id, spec, False))
        else:
            for spec in self._specs:
                if spec.asset_kind == kind_low:
                    candidates.append((spec.id, spec, False))

        scored: list[tuple[tuple[float, int, int, float, str], ModelRecommendation]] = []
        for model_id, spec, is_installed in candidates:
            reasons: list[str] = []

            # Genre score (0..100)
            genre_score = 40
            if not genre_keys:
                if spec.recommended_genres:
                    genre_score = max(spec.recommended_genres.values())
                else:
                    genre_score = 60
            else:
                primary = genre_keys[0]
                if primary in spec.recommended_genres:
                    genre_score = int(spec.recommended_genres[primary])
                    reasons.append(f"genre:{primary}={genre_score}")
                else:
                    best_fb = 0
                    best_fb_key = ""
                    for fb, fb_weight in weighted_genre_keys[1:]:
                        val = spec.recommended_genres.get(fb)
                        if val is not None:
                            weighted_val = int(round(int(val) * fb_weight))
                            if weighted_val > best_fb:
                                best_fb = weighted_val
                                best_fb_key = fb
                    if best_fb > 0:
                        genre_score = best_fb
                        reasons.append(f"genre_alias:{best_fb_key}={genre_score}")
                    elif any(k in spec.style_tags or k in spec.purpose_tags for k in genre_keys):
                        genre_score = 65
                        reasons.append("style_tag_match")
                    else:
                        genre_score = 25

            # VRAM fit
            vram_fit: Literal["fits", "tight", "exceeds", "cloud", "unknown"]
            vram_bonus = 0.0
            if spec.min_vram_gb <= 0.0 or spec.arch_group == "cloud":
                vram_fit = "cloud"
                vram_bonus = 15.0 + (5.0 if (vram_gb is not None and vram_gb <= 8.0) else 0.0)
                reasons.append("cloud_zero_vram")
            elif vram_gb is None:
                vram_fit = "unknown"
                vram_bonus = 15.0
            elif spec.min_vram_gb > float(vram_gb):
                vram_fit = "exceeds"
                vram_bonus = -45.0
                reasons.append(f"exceeds_vram({spec.min_vram_gb:.0f}GB>{float(vram_gb):.0f}GB)")
            elif spec.min_vram_gb >= 0.85 * float(vram_gb):
                vram_fit = "tight"
                vram_bonus = 15.0
                reasons.append("tight_vram_fit")
            else:
                vram_fit = "fits"
                vram_bonus = 15.0
                reasons.append("vram_fits")

            # References
            ref_bonus = 0.0
            if requires_refs > 0:
                if spec.max_refs >= requires_refs:
                    ref_bonus = 12.0
                    reasons.append(f"refs_ok(max={spec.max_refs})")
                elif spec.max_refs == 0:
                    ref_bonus = -35.0
                    reasons.append("no_ref_support")
                else:
                    ref_bonus = -10.0

            # Inpaint
            inpaint_bonus = 0.0
            if requires_inpaint and not spec.supports_inpaint:
                inpaint_bonus = -35.0
                reasons.append("no_inpaint")

            # Runtime
            runtime_bonus = 0.0
            if rt_low:
                if rt_low in spec.runtime_compatibility:
                    runtime_bonus = 10.0
                    reasons.append(f"runtime:{rt_low}")
                elif spec.runtime_compatibility:
                    runtime_bonus = -5.0

            installed_bonus = 8.0 if is_installed else 0.0
            if is_installed:
                reasons.append("installed")

            raw_score = (
                (float(genre_score) * 0.60)
                + vram_bonus
                + ref_bonus
                + inpaint_bonus
                + runtime_bonus
                + installed_bonus
            )
            clamped_score = round(max(0.0, min(100.0, raw_score)), 2)

            rec = ModelRecommendation(
                model_id=model_id,
                spec_id=spec.id,
                display_name=spec.display_name,
                family=spec.family,
                arch_group=spec.arch_group,
                score=clamped_score,
                genre_score=genre_score,
                vram_fit=vram_fit,
                min_vram_gb=spec.min_vram_gb,
                max_refs=spec.max_refs,
                lora_format=spec.lora_format,
                prompt_syntax=spec.prompt_syntax,
                supports_inpaint=spec.supports_inpaint,
                supports_kontext=spec.supports_kontext,
                supports_multi_ref=spec.supports_multi_ref,
                installed=is_installed,
                reasons=reasons,
            )
            sort_key = (
                -raw_score,
                0 if is_installed else 1,
                -spec.max_refs,
                spec.min_vram_gb,
                spec.id,
            )
            scored.append((sort_key, rec))

        scored.sort(key=lambda item: item[0])
        cap = max(1, int(limit))
        return [rec for _, rec in scored[:cap]]


def _build_override_signature(
    *,
    env_path: Path | None,
    user_path: Path | None,
    proj_override_path: Path | None,
    studio_overrides: Any,
) -> str:
    parts: list[Any] = []
    for label, p in (
        ("env", env_path),
        ("user", user_path),
        ("proj", proj_override_path),
    ):
        if p is not None and p.is_file():
            try:
                st = p.stat()
                parts.append((label, str(p.resolve()), st.st_mtime_ns, st.st_size))
            except OSError:
                parts.append((label, str(p), None, None))
        else:
            parts.append((label, None, None, None))
    if studio_overrides:
        try:
            parts.append(("studio", json.dumps(studio_overrides, sort_keys=True, default=str)))
        except Exception:
            parts.append(("studio", repr(studio_overrides)))
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:24]


def _merge_entry_list(
    entries_by_id: dict[str, dict[str, Any]],
    order: list[str],
    raw_entries: list[dict[str, Any]],
) -> None:
    alias_to_id: dict[str, str] = {}
    for eid, spec_dict in entries_by_id.items():
        alias_to_id[eid.lower()] = eid
        for al in spec_dict.get("aliases") or []:
            if isinstance(al, str) and al.strip():
                alias_to_id[al.strip().lower()] = eid

    for raw in raw_entries:
        raw_id = str(raw.get("id") or "").strip()
        if not raw_id:
            continue
        target_id = alias_to_id.get(raw_id.lower(), raw_id)
        if target_id in entries_by_id:
            entries_by_id[target_id] = _deep_merge_spec_dicts(entries_by_id[target_id], raw)
            entries_by_id[target_id]["id"] = target_id
        else:
            new_entry = copy.deepcopy(raw)
            new_entry.setdefault("display_name", raw_id)
            new_entry.setdefault("family", "custom")
            new_entry.setdefault("arch_group", "custom")
            entries_by_id[raw_id] = new_entry
            order.append(raw_id)
            alias_to_id[raw_id.lower()] = raw_id
            for al in new_entry.get("aliases") or []:
                if isinstance(al, str) and al.strip():
                    alias_to_id[al.strip().lower()] = raw_id


def get_model_registry(
    *,
    project_dir: Path | None = None,
    studio_overrides: Any = None,
    force_reload: bool = False,
) -> ModelRegistry:
    """Load bundled model_registry.yaml merged with user, studio, and per-project overrides."""
    env_raw = (os.environ.get("PANELPRESS_MODEL_REGISTRY_PATH") or "").strip()
    env_path = Path(env_raw).expanduser() if env_raw else None
    user_path = Path("~/.config/panelpress/model_registry.yaml").expanduser()
    resolved_pdir = project_dir.resolve() if project_dir is not None else None
    proj_override_path = (resolved_pdir / "model_registry.yaml") if resolved_pdir is not None else None

    cache_key = (
        str(resolved_pdir) if resolved_pdir is not None else None,
        _build_override_signature(
            env_path=env_path,
            user_path=user_path,
            proj_override_path=proj_override_path,
            studio_overrides=studio_overrides,
        ),
    )

    with _REGISTRY_CACHE_LOCK:
        if not force_reload and cache_key in _REGISTRY_CACHE:
            return _REGISTRY_CACHE[cache_key]

    bundled_raw = _read_yaml_raw(_BUNDLED_REGISTRY_PATH)
    entries_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    _merge_entry_list(entries_by_id, order, _extract_raw_entries(bundled_raw))

    if env_path is not None and env_path.is_file():
        _merge_entry_list(entries_by_id, order, _extract_raw_entries(_read_yaml_raw(env_path)))
    elif user_path.is_file():
        _merge_entry_list(entries_by_id, order, _extract_raw_entries(_read_yaml_raw(user_path)))

    if studio_overrides:
        _merge_entry_list(entries_by_id, order, _extract_raw_entries(studio_overrides))

    if proj_override_path is not None and proj_override_path.is_file():
        _merge_entry_list(
            entries_by_id, order, _extract_raw_entries(_read_yaml_raw(proj_override_path))
        )

    specs = [ModelCapabilitySpec.model_validate(entries_by_id[eid]) for eid in order]
    registry = ModelRegistry(specs)

    with _REGISTRY_CACHE_LOCK:
        if len(_REGISTRY_CACHE) > 64:
            _REGISTRY_CACHE.clear()
        _REGISTRY_CACHE[cache_key] = registry
    return registry


def clear_model_registry_cache() -> None:
    with _REGISTRY_CACHE_LOCK:
        _REGISTRY_CACHE.clear()


def resolve_model_capability(
    model_name: str | None,
    *,
    adapter: str | None = None,
    asset_kind: str | None = None,
    project_dir: Path | None = None,
    studio_overrides: Any = None,
) -> ModelCapabilitySpec | None:
    reg = get_model_registry(project_dir=project_dir, studio_overrides=studio_overrides)
    return reg.resolve(model_name, adapter=adapter, asset_kind=asset_kind)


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
    project_dir: Path | None = None,
    studio_overrides: Any = None,
) -> list[ModelRecommendation]:
    reg = get_model_registry(project_dir=project_dir, studio_overrides=studio_overrides)
    return reg.recommend(
        genre=genre,
        vram_gb=vram_gb,
        runtime=runtime,
        requires_refs=requires_refs,
        requires_inpaint=requires_inpaint,
        installed_models=installed_models,
        asset_kind=asset_kind,
        include_uninstalled=include_uninstalled,
        limit=limit,
    )

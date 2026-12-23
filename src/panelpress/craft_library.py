"""Clean-room visual storytelling & cinematography craft recipe library."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

BUILTIN_RECIPES_PATH = Path(__file__).resolve().parent / "data" / "craft_recipes.yaml"


def _resolve_local_recipes_path(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit
    local_cfg = (os.environ.get("PANELPRESS_LOCAL_CONFIG") or "").strip()
    if local_cfg:
        cand = Path(local_cfg).expanduser().resolve().parent / "craft_recipes.local.yaml"
        if cand.is_file():
            return cand
    cwd_cand = Path("config") / "craft_recipes.local.yaml"
    if cwd_cand.is_file():
        return cwd_cand
    return None


def _merge_recipe_list(base: list[dict[str, Any]], extra: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for item in base:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id") or "").strip()
        entry = copy.deepcopy(item)
        if rid:
            by_id[rid] = entry
        ordered.append(entry)
    for item in extra:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id") or "").strip()
        if rid and rid in by_id:
            by_id[rid].update(copy.deepcopy(item))
        else:
            entry = copy.deepcopy(item)
            if rid:
                by_id[rid] = entry
            ordered.append(entry)
    return ordered


def load_craft_library(
    *,
    builtin_path: Path | None = None,
    local_path: Path | None = None,
) -> dict[str, Any]:
    """Load built-in clean-room craft recipes and merge optional local learned overrides."""
    bpath = builtin_path or BUILTIN_RECIPES_PATH
    data: dict[str, Any] = {}
    if bpath.is_file():
        loaded = yaml.safe_load(bpath.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = copy.deepcopy(loaded)

    lpath = _resolve_local_recipes_path(local_path)
    has_local = False
    if lpath is not None and lpath.is_file():
        try:
            local_data = yaml.safe_load(lpath.read_text(encoding="utf-8"))
        except Exception:
            local_data = None
        if isinstance(local_data, dict):
            has_local = True
            for list_key in (
                "camera_composition_recipes",
                "lighting_color_recipes",
                "dialogue_pacing_rules",
                "page_rhythm_patterns",
            ):
                if isinstance(local_data.get(list_key), list):
                    data[list_key] = _merge_recipe_list(
                        data.get(list_key) if isinstance(data.get(list_key), list) else [],
                        local_data[list_key],
                    )
            if isinstance(local_data.get("empirical_stats"), dict):
                data["learned_empirical_stats"] = copy.deepcopy(local_data["empirical_stats"])

    data.setdefault("schema_version", 1)
    data.setdefault("camera_composition_recipes", [])
    data.setdefault("lighting_color_recipes", [])
    data.setdefault("dialogue_pacing_rules", [])
    data.setdefault("page_rhythm_patterns", [])
    data["has_local_overrides"] = has_local
    return data


def recommend_craft_bundle(
    style_preset: str | None = None,
    beat_type: str | None = None,
    *,
    library: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select relevant camera, lighting, dialogue, and pacing recipes for a style & dramatic beat."""
    lib = library if library is not None else load_craft_library()
    style_key = (style_preset or "").strip().lower()
    beat_key = (beat_type or "").strip().lower()

    def _matches(item: dict[str, Any]) -> int:
        score = 0
        styles = [str(s).lower() for s in item.get("styles") or []]
        beats = [str(b).lower() for b in item.get("beats") or []]
        if style_key and any(style_key in s or s in style_key for s in styles):
            score += 2
        if beat_key and any(beat_key in b or b in beat_key for b in beats):
            score += 2
        if "any" in styles or "all" in styles:
            score += 1
        return score

    cams = sorted(lib.get("camera_composition_recipes") or [], key=_matches, reverse=True)[:4]
    lights = sorted(lib.get("lighting_color_recipes") or [], key=_matches, reverse=True)[:3]
    dialogue = list(lib.get("dialogue_pacing_rules") or [])[:4]
    rhythm = list(lib.get("page_rhythm_patterns") or [])[:3]
    return {
        "style_preset": style_preset,
        "beat_type": beat_type,
        "camera_composition": cams,
        "lighting_color": lights,
        "dialogue_pacing": dialogue,
        "page_rhythm": rhythm,
    }


def format_craft_guide_for_prompt(
    style_preset: str | None = None,
    *,
    library: dict[str, Any] | None = None,
) -> str:
    """Render a compact, high-signal cinematography & dialogue craft guide (~350 tokens)."""
    bundle = recommend_craft_bundle(style_preset=style_preset, library=library)
    lines = ["Modern Comic Cinematography & Subtext Craft Guide:"]

    cam_bits = [
        f"{c.get('label') or c.get('id')}: {c.get('directive')}"
        for c in bundle["camera_composition"]
        if isinstance(c, dict) and c.get("directive")
    ]
    if cam_bits:
        lines.append("- Framing & Depth: " + " | ".join(cam_bits[:3]))

    light_bits = [
        f"{lt.get('label') or lt.get('id')}: {lt.get('directive')}"
        for lt in bundle["lighting_color"]
        if isinstance(lt, dict) and lt.get("directive")
    ]
    if light_bits:
        lines.append("- Lighting & Color Script: " + " | ".join(light_bits[:2]))

    dial_bits = [
        str(d.get("directive")).strip()
        for d in bundle["dialogue_pacing"]
        if isinstance(d, dict) and d.get("directive")
    ]
    if dial_bits:
        lines.append("- Dialogue & Subtext: " + " ".join(dial_bits[:3]))

    rhy_bits = [
        str(r.get("directive")).strip()
        for r in bundle["page_rhythm"]
        if isinstance(r, dict) and r.get("directive")
    ]
    if rhy_bits:
        lines.append("- Page Rhythm: " + " ".join(rhy_bits[:2]))

    return "\n".join(lines)

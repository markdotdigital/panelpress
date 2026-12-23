"""Read-only API exposing built-in and locally learned comic craft recipes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel

from panelpress.craft_library import load_craft_library, recommend_craft_bundle

router = APIRouter(prefix="/api/craft", tags=["craft"])


class CraftRecipesResponse(BaseModel):
    ok: bool = True
    schema_version: int = 1
    has_local_overrides: bool = False
    counts: dict[str, int]
    recipes: dict[str, Any]
    recommended: dict[str, Any] | None = None


@router.get("/recipes", response_model=CraftRecipesResponse)
def get_craft_recipes(
    request: Request,
    style_preset: str | None = Query(default=None),
    beat_type: str | None = Query(default=None),
) -> CraftRecipesResponse:
    """Return built-in clean-room visual grammar recipes plus optional local learned overrides."""
    cfg_mgr = getattr(request.app.state, "config_manager", None)
    local_override = None
    if cfg_mgr is not None:
        local_override = cfg_mgr.local_path.parent / "craft_recipes.local.yaml"
    lib = load_craft_library(local_path=local_override)
    recommended = (
        recommend_craft_bundle(
            style_preset=style_preset,
            beat_type=beat_type,
            library=lib,
        )
        if (style_preset or beat_type)
        else None
    )
    return CraftRecipesResponse(
        ok=True,
        schema_version=int(lib.get("schema_version", 1)),
        has_local_overrides=bool(lib.get("has_local_overrides", False)),
        counts={
            "camera_composition": len(lib.get("camera_composition_recipes") or []),
            "lighting_color": len(lib.get("lighting_color_recipes") or []),
            "dialogue_pacing": len(lib.get("dialogue_pacing_rules") or []),
            "page_rhythm": len(lib.get("page_rhythm_patterns") or []),
        },
        recipes=lib,
        recommended=recommended,
    )

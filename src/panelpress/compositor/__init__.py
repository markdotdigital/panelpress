"""PanelPress Koma-Wari B5 compositor, lettering, font loading, and print export package."""

from __future__ import annotations

from panelpress.compositor.export import (
    build_continuity_progression_sheet,
    export_project_pdf,
    extract_512_audit_crop,
)
from panelpress.compositor.fonts import (
    FONTS_DIR,
    get_comic_font,
    get_sfx_font,
    get_title_font,
    measure_text_width,
)
from panelpress.compositor.koma import (
    apply_bw_manga_panel_grade,
    apply_style_print_finish,
    expand_polygon,
    get_slot_spec,
    harmonize_page_panel_tones,
    page_model_to_koma_spec,
    render_back_cover_overlay,
    render_front_cover_overlay,
    render_koma_page,
    render_koma_panel_onto_canvas,
)
from panelpress.compositor.lettering import (
    detect_face_and_eye_regions,
    draw_editorial_caption,
    draw_manga_balloon,
    draw_sfx,
    normalize_panel_data,
    render_panel_lettering,
    resolve_balloon_placement,
    sanitize_comic_text,
    wrap_vertical_manga_text,
)
from panelpress.compositor.video_export import (
    MotionComicExportError,
    export_motion_comic_video,
)
from panelpress.templates_meta import (
    GUTTER_COLOR,
    HEADER_BG_COLOR,
    INK_BORDER_COLOR,
    KOMA_TEMPLATE_META,
    KOMA_TEMPLATES,
    PAGE_H,
    PAGE_W,
    TEMPLATE_ALIASES,
    resolve_template_id,
    resolve_template_name,
    serialize_koma_templates_metadata,
)

__all__ = [
    "FONTS_DIR",
    "GUTTER_COLOR",
    "HEADER_BG_COLOR",
    "INK_BORDER_COLOR",
    "KOMA_TEMPLATE_META",
    "KOMA_TEMPLATES",
    "PAGE_H",
    "PAGE_W",
    "TEMPLATE_ALIASES",
    "apply_bw_manga_panel_grade",
    "apply_style_print_finish",
    "build_continuity_progression_sheet",
    "detect_face_and_eye_regions",
    "draw_editorial_caption",
    "draw_manga_balloon",
    "draw_sfx",
    "expand_polygon",
    "export_motion_comic_video",
    "export_project_pdf",
    "extract_512_audit_crop",
    "get_comic_font",
    "get_sfx_font",
    "get_slot_spec",
    "get_title_font",
    "harmonize_page_panel_tones",
    "measure_text_width",
    "MotionComicExportError",
    "normalize_panel_data",
    "page_model_to_koma_spec",
    "render_back_cover_overlay",
    "render_front_cover_overlay",
    "render_koma_page",
    "render_koma_panel_onto_canvas",
    "render_panel_lettering",
    "resolve_balloon_placement",
    "resolve_template_id",
    "resolve_template_name",
    "sanitize_comic_text",
    "serialize_koma_templates_metadata",
    "wrap_vertical_manga_text",
]

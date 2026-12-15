# Pillow `13.0.0` + OpenCV `5.1.0.95` + NumPy `2.5.5` Compositor

> Koma-Wari B5 dynamic polygon compositor, eye-aware comic lettering, `512x512` audit cropper, and 300 DPI Tankobon PDF exporter.

## Key APIs and Patterns

### 10 Canonical B5 Koma-Wari Templates (`1280x1816`)

`src/panelpress/templates_meta.py` defines `PAGE_W = 1280`, `PAGE_H = 1816`, and 10 templates (`8` interior + `front_cover_hero` + `back_cover_dossier`), each with polygon vertices, bounding boxes, floating inset flags (`is_inset`), and 64px-aligned `native_size` render targets.

### 3-Pass Koma-Wari Rendering (`src/panelpress/compositor/koma.py`)

`render_koma_page` composes B5 pages in three deterministic passes:
1. **Base Panels**: Polygon-clipped RGB artwork fitted with `ImageOps.fit(..., method=LANCZOS, centering=crop_center)` (zero aspect distortion) and `#10131a` ink borders.
2. **Floating Insets**: Matte drop shadow (`#090b10`) + gutter matte (`expand_polygon(poly, 8)`) + inset panel polygon.
3. **Lettering & Header**: Editorial header bar, or full Tankobon front/back cover typography (`CoverMeta`), barcode, and synopsis blocks.

### 6-Tier Face/Eye Detection & Collision-Free Lettering (`src/panelpress/compositor/lettering.py`)

- `detect_face_and_eye_regions` runs OpenCV Haar cascades (`frontalface_default`, `frontalface_alt2`, `profileface`, `eye`, `eye_tree_eyeglasses`) with fallback geometry to locate `face_bbox`, `eye_band_bbox`, and `tail_target`.
- Speech balloons (`Balloon`), captions (`Caption`), and `SfxItem` respect user-dragged normalized `[x0, y0, x1, y1]` / `[x, y]` slot coordinates when present, or auto-place while avoiding eye bands (`eye_band_bbox`) and panel polygon clipping.
- `sanitize_comic_text` replaces unsupported glyphs (`♥`, `♡`, em-dashes, smart quotes) so TrueType fonts never emit tofu boxes.

### 100% Native `512x512` Audit Crop & 300 DPI Print Export (`src/panelpress/compositor/export.py`)

- `extract_512_audit_crop` extracts a lossless `512x512` PNG centered on `crop_center` and raises `ValueError` if the source panel is smaller than `512x512`.
- `export_tankobon_pdf` renders all pages to B5 (`1280x1816`) and writes a multi-page PDF at `resolution=300.0` DPI.
- `build_continuity_progression_sheet` produces a 5-column multi-scene contact sheet preserving fixed slot positions.

### Permissive Bundled Fonts (`src/panelpress/compositor/fonts.py`)

| File | Role | License |
| :--- | :--- | :--- |
| `ComicNeue-Bold.ttf` / `ComicNeue-Regular.ttf` | Dialogue & captions | SIL OFL 1.1 (`fonts/OFL.txt`) |
| `Bangers-Regular.ttf` | Display titles & headers | SIL OFL 1.1 (`fonts/OFL.txt`) |
| `LuckiestGuy-Regular.ttf` | Bold SFX lettering | Apache-2.0 (`fonts/APACHE-2.0.txt`, `fonts/NOTICE`) |

## Common Pitfalls

- **Pillow Resource Leaks**: Always close temporary `RGB`/`L` mask layers (`layer.close()`, `mask.close()`) inside `try/finally` blocks during multi-page PDF or continuity exports.
- **Unquoted / Non-Normalized BBoxes**: Slot lettering coordinates are stored normalized `[0..1]` per slot so they remain valid across non-destructive template switches.

## Links

- Pillow docs: https://pillow.readthedocs.io/
- OpenCV Python docs: https://docs.opencv.org/

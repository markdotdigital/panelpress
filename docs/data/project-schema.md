# Project & Lettering Schemas (`schema_version=1`)

> Domain models defined in `src/panelpress/models.py` and persisted in `projects/<slug>/project.json`.

## `ProjectState`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `schema_version` | `Literal[1]` | yes | Schema version discriminator (`1`) |
| `slug` | `str` | yes | Lowercase URL/directory identifier (`^[a-z0-9][a-z0-9_-]{0,79}$`) |
| `title` | `str` | no | Book title (default `"UNTITLED COMIC"`) |
| `subtitle` | `str` | no | Book subtitle |
| `issue_badge` | `str` | no | Issue label (default `"ISSUE #01"`) |
| `synopsis` | `str` | no | Story blurb |
| `autonomy_level` | `1 \| 2 \| 3 \| 4 \| 5` | no | Director autonomy tier (default `2`) |
| `default_image_engine_id` | `str \| null` | no | Default image adapter ID (default `"blueprint-local"`) |
| `default_writer_engine_id` | `str \| null` | no | Default writer brain engine ID |
| `cast` | `dict[str, CastMember]` | no | Character lock & LoRA profiles |
| `pages` | `list[Page]` | yes | Ordered list (`min_length=1`) |
| `chat_history` | `list[ChatTurn]` | no | Capped at last 60 turns |
| `pdf_path` | `str \| null` | no | Relative path to latest exported PDF |
| `continuity_sheet_path` | `str \| null` | no | Relative path to latest continuity sheet |

## `Page`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `page_number` | `int` | yes | 1-based page number (`>= 1`) |
| `template_id` | `KomaTemplateId` | no | Canonical Koma-Wari template (default `"escalation_hero_insets"`) |
| `scene_header` | `str` | no | Editorial header text |
| `cover_meta` | `CoverMeta \| null` | no | Cover typography/dossier metadata for cover templates |
| `composite_path` | `str \| null` | no | Relative path to rendered `1280x1816` page PNG |
| `slots` | `dict[str, Slot]` | no | Map of `s1..s5` matching template `slot_ids` |
| `snapshots` | `list[PageSnapshot]` | no | Non-destructive rollback snapshots (capped at 20) |

## `Slot`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `slot_id` | `str` | yes | Slot key (`s1`..`s5`) |
| `panel_id` | `str` | no | Stable panel identifier (e.g., `p1_s1`) |
| `panel_type` | `"character" \| "environment"` | no | `"environment"` forces `lora_name=None`, `lora_strength=0.0` |
| `shot_scale` | `ShotScale` | no | `wide_shot`, `medium_shot`, `medium_close_up`, `close_up`, `extreme_close_up` |
| `chunks` | `list[str]` | no | 4 prompt chunks `[Identity, Wardrobe, Acc/POV, Environment]` |
| `negative_prompt` | `str` | no | Defaults to `UNIVERSAL_NEGATIVE` |
| `crop_center` | `(float, float)` | no | Normalized `[0..1]` focal point for LANCZOS fit & `512x512` audit crop |
| `approval_state` | `"draft" \| "approved"` | no | Approval status |
| `locked` | `bool` | no | Panel Lock stamp; blocks overwrite unless `override_locked=True` |
| `active_render_id` | `str \| null` | no | Currently selected `PanelRender.render_id` |
| `renders` | `list[PanelRender]` | no | Non-destructive render history |
| `balloons` | `list[Balloon]` | no | Dialogue speech balloons |
| `captions` | `list[Caption]` | no | Editorial narration captions |
| `sfx` | `list[SfxItem]` | no | Comic sound effect placements |

## `PanelRender` & `VlmQaReport`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `render_id` | `str` | yes | Unique render ID (`^[A-Za-z0-9_-]+$`) |
| `image_path` | `str` | yes | Relative path to rendered PNG |
| `crop_512_path` | `str \| null` | no | Relative path to native `512x512` audit crop |
| `width` / `height` | `int` | yes | Must be `>= 64` and divisible by `64` |
| `seed` | `int` | yes | Generation seed |
| `engine_id` | `str` | yes | Engine ID used for render |
| `is_inpaint` | `bool` | no | True for masked/img2img passes |
| `qa_report` | `VlmQaReport \| null` | no | Face/eye bands (`eye_band_bbox`), luma/edge metrics, defect flags |

## `Balloon`, `Caption`, `SfxItem`, `CoverMeta`

- **`Balloon`**: `id`, `speaker`, `text`, `position`, `coords` (`[x0, y0, x1, y1]` in `[0,1]`), `lock_coords`, `tail_target` (`[x, y]`).
- **`Caption`**: `id`, `text`, `position`, `coords` (`[x0, y0, x1, y1]`), `lock_coords`.
- **`SfxItem`**: `id`, `text`, `position`, `coords` (`[x, y]`), `color` (`#RGB`/`#RRGGBB`), `outline_color`.
- **`CoverMeta`**: `cover_title`, `cover_subtitle`, `issue_badge`, `tagline`, `credits`, `synopsis`, `dossier_subject`, `dossier_fields` (up to 6 `DossierField`), `colophon`, `barcode_code`, `accent_color`, `hide_inset`.

# Data Schema Overview

## Persistence Topology

PanelPress stores each comic book as a self-contained directory under `projects/<slug>/` managed by `ProjectStore` (`src/panelpress/project_store.py`):

```text
projects/<slug>/
  project.json          # Pydantic v2 ProjectState (schema_version=1), written atomically
  panels/               # Rendered & inpainted 64px-aligned PNGs
  crops/                # 100% native 512x512 audit crops
  masks/                # Validated Directive 5 PNG inpaint masks
  cast/                 # Character turnaround sheets
  pages/                # Composited 1280x1816 B5 PNG pages
  exports/              # 300.0 DPI Tankobon PDF & 5-column continuity sheets
```

Engine configurations live in layered YAML (`studio.yaml` base + gitignored `studio.local.yaml` runtime overrides) managed by `ConfigManager` (`src/panelpress/config.py`).

## Entity Relationship Summary

```mermaid
erDiagram
    ProjectState ||--|{ Page : contains
    ProjectState ||--o{ CastMember : cast
    ProjectState ||--o{ ChatTurn : chat_history
    Page ||--|{ Slot : slots
    Page ||--o{ PageSnapshot : snapshots
    Page ||--o| CoverMeta : cover_meta
    Slot ||--o{ PanelRender : renders
    Slot ||--o{ Balloon : balloons
    Slot ||--o{ Caption : captions
    Slot ||--o{ SfxItem : sfx
    PanelRender ||--o| VlmQaReport : qa_report
    StudioConfig ||--|| ServerConfig : server
    StudioConfig ||--o{ EngineConfig : engines
    EngineConfig ||--o| DeviceLimits : device_limits
    EngineConfig ||--o| GuardPolicy : guard_policy
```

## Storage & Concurrency Conventions

- **Atomic Writes**: All `project.json` and `studio.local.yaml` updates write to a same-directory temporary file, `flush()`, `os.fsync()`, and atomically swap via `os.replace()`.
- **Per-Project Locking & Validation Rollback**: `ProjectStore` serializes project mutations and validates the entire updated `ProjectState` before touching disk.
- **Path Traversal Guards**: `validate_slug` rejects `.`, `..`, slashes, and illegal characters; `resolve_safe_repo_path` ensures every relative file path stays strictly inside the project root.
- **Normalized Coordinates**: Balloon/caption boxes (`[x0, y0, x1, y1]`) and SFX/crop points (`[x, y]`) are normalized `[0.0, 1.0]` floats relative to the slot so lettering survives non-destructive template switches.

## Detailed Schema Docs

- [Project & Lettering Schemas](project-schema.md)
- [Engine & Config Schemas](engine-config-schema.md)

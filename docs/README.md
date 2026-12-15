# PanelPress Technical Documentation

Generated: 2026-12-01

## Tech Stack

| Category | Technology | Version | Doc |
| :--- | :--- | :--- | :--- |
| API Framework | FastAPI + Uvicorn | `0.165.0` / `0.55.0` | [fastapi.md](fastapi.md) |
| Schemas & Validation | Pydantic v2 | `2.14.4` | [pydantic.md](pydantic.md) |
| Image & Print Engine | Pillow + OpenCV + NumPy | `13.0.0` / `5.1.0.95` / `2.5.5` | [pillow-opencv-compositor.md](pillow-opencv-compositor.md) |
| Inference & Gate | gRPC + FlatBuffers + fpzip | `1.86.0` / `25.12.19` / `1.2.5` | [grpc-flatbuffers-drawthings.md](grpc-flatbuffers-drawthings.md) |
| Frontend UI | React + TypeScript + Vite + Tailwind CSS | `19.1.0` / `5.8.3` / `6.3.5` / `4.1.6` | [react-vite-tailwind.md](react-vite-tailwind.md) |
| Testing & QA | pytest + httpx + Vitest | `9.2.0` / `0.29.0` / `3.x` | [pytest-e2e.md](pytest-e2e.md) |
| Runtime & Packaging | Docker + uv + Hatchling | Python `>=3.12` | [docker-deployment.md](docker-deployment.md) |

## Data Model

Overview: [data/schema-overview.md](data/schema-overview.md)

| Schema Group | Description | Doc |
| :--- | :--- | :--- |
| Project, Page, Slot, Render, Lettering | Persistent comic book state (`projects/<slug>/project.json`) | [data/project-schema.md](data/project-schema.md) |
| Server, Engine, GuardPolicy, Approval | Layered YAML config (`studio.yaml` + `studio.local.yaml`) & leases | [data/engine-config-schema.md](data/engine-config-schema.md) |

## Updating These Docs

These files are reference material for contributors and LLM-assisted development. Keep them synchronized when dependencies, schemas, or engine adapters change (for example, ask an assistant to "update the project docs" or "refresh `docs/`").

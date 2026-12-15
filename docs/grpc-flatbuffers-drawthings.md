# gRPC `1.86.0` + FlatBuffers `25.12.19` + Engine Adapters & Gate

> Native Draw Things gRPC codec, Tiiny AI NPU adapter, Writer Brain adapters, Protected Node Approval Gate, and Directive 5 mask assertions.

## Key APIs and Patterns

### Native Draw Things gRPC Wire Codec (`src/panelpress/adapters/drawthings_grpc.py`)

Pure-Python Protobuf 3 + FlatBuffers + CCV tensor client for Draw Things (`ImageGenerationService`, default port `7859`):
- **Transport**: Embedded Draw Things Root CA (`DRAWTHINGS_ROOT_CA_PEM`) TLS channel with selective insecure retry when TLS is disabled on the peer.
- **CAS Deduplication**: `FilesExist` checks SHA-256 content hashes before `UploadFile` (`field 12`) to skip redundant transfers.
- **Per-Host Cache Invalidation**: `_GRPC_ENDPOINT_CACHE` is keyed by `normalize_engine_key(...)` (`_GRPC_CACHE_LOCK`); after `UploadFile` succeeds, `_GRPC_ENDPOINT_CACHE.pop(norm_host_id, None)` invalidates only that host entry without corrupting cache metadata.
- **CCV Tensor Codec**: Encodes/decodes 68-byte NCHW tensors (`CCV_16F` images, `CCV_8U` binary masks) with `fpzip`, `zlib`, or raw streams, rejecting `NaN` payloads and handling ARGB unpacking.
- **Safety & Watchdogs**: Per-engine GPU mutex, cooldown windows, wedged TTL tracking, and active stream cancellation on timeout or revocation.

### Protected Node Approval Gate (`src/panelpress/approval_gate.py`)

`ProtectedNodeGate` enforces 7 fail-closed operational checks against `GuardPolicy` (`headroom_url`, `min_free_gb`, `safety_margin_gb`, `require_ac`, `require_lid_open`, `reject_large_llm_gb`, `require_human_approval`):
- **Human-Only Boundary**: `POST/DELETE /api/engines/{engine_id}/approval` rejects callers with `source` in `{"showrunner", "agent", "tool", "llm", "mcp", "autonomous"}`, `from_tool=True`, `human_confirmed=False`, or truthy `X-Agent-Caller` / `X-Tool-Caller` headers with HTTP `403` (`AgentBoundaryError`).
- **Lease Scopes**: `panel` (single-use, consumed on completion), `batch` (scoped to `job_id`), and `window` (time-bounded up to `max_lease_minutes`, max `1440` min).
- **Live Revocation (`<50ms`)**: `DELETE /api/engines/{engine_id}/approval` flips the engine's `threading.Event` and aborts all active child gRPC/adapter streams immediately.

### Directive 5 Pre-Queue Mask Validation (`src/panelpress/render_service.py`)

`prepare_inpaint_mask_image` runs **before** Protected Node Gate checks or engine queueing:
- Extracts alpha channel when non-uniform, otherwise falls back to luminance (`extract_mask_luma`).
- Enforces `width >= 64`, `height >= 64`, 64px alignment (or explicit `auto_align=True` resize), and `active_pixels >= 100` (`mask_arr > 127`). Failures raise `MaskValidationError` -> HTTP `422`.

### Tiiny AI & Writer Adapters (`tiiny.py`, `writer.py`, `blueprint.py`)

- `TiinyAiAdapter` (`role="both"`): Manages 502 circuit breaker (`30s` default), protected service token guards (`embed`, `ocr`, `whisper`, `tts`, etc.), reentrant `art_mode` locking with `try/finally` chat restoration, and NPU headroom probing.
- `WriterAdapter` (`lm_studio`, `ollama`, `openai_compat`): Strips `<think>...</think>` reasoning blocks (`strip_llm_thinking`), extracts JSON cleanly, never sends unsupported `response_format` payloads to LM Studio, and checks loaded model state.
- `BlueprintAdapter` (`role="image"`): Zero-GPU fallback synthesizing 64px-aligned test cards with focal reticles, HUD overlays, and `512x512` audit frames.

## Common Pitfalls

- **Mask Alpha vs RGB Black**: A canvas mask drawn with `rgba(255,255,255,255)` strokes on transparent `rgba(0,0,0,0)` has valid alpha; `extract_mask_luma` prioritizes non-uniform alpha over RGB so transparent black doesn't invert or zero out the mask.
- **Calling Protected Node Render from Unapproved State**: Returns HTTP `202` (`status: "approval_needed"`) and emits `engine.approval_required` over SSE rather than failing with `500`.

## Links

- gRPC Python: https://grpc.io/docs/languages/python/
- FlatBuffers: https://flatbuffers.dev/

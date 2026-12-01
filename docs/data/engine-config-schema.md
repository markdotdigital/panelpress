# Engine & Config Schemas

> Layered YAML configuration (`studio.yaml` + `studio.local.yaml`) and Protected Node Gate state defined in `src/panelpress/models.py` and `src/panelpress/config.py`.

## Merge & Precedence Order

1. `studio.yaml` (`PANELPRESS_CONFIG`, read-only checked-in defaults)
2. `studio.local.yaml` (`PANELPRESS_LOCAL_CONFIG`, gitignored; target for all UI `Add Engine` / `PATCH` / `DELETE` writes)
3. Environment variables (`PANELPRESS_HOST`, `PANELPRESS_PORT`, `PANELPRESS_PROJECTS_DIR`)
4. CLI flags (`--host`, `--port`, `--projects-dir`)

Engines are merged by `id` (deep-merging nested dicts like `guard_policy` and `device_limits`). Deleting a base engine from `studio.yaml` records its ID under `removed_engine_ids` in `studio.local.yaml`.

## `EngineConfig`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | `str` | yes | Unique engine key (`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$`) |
| `name` | `str` | yes | Non-empty display label |
| `role` | `"image" \| "writer" \| "both"` | yes | Allowed role constrained by `adapter` |
| `adapter` | `AdapterType` | yes | `blueprint`, `draw_things_grpc`, `tiiny_ai`, `lm_studio`, `ollama`, `openai_compat` |
| `enabled` | `bool` | no | Default `True` |
| `endpoint` | `str \| null` | cond | Required for all adapters except `blueprint` |
| `secret_env` / `api_key_env` | `str \| null` | no | Env var names for shared secret / bearer token |
| `default_model` | `str \| null` | no | Default model identifier |
| `npu_cap_pct` | `int` | no | NPU utilization cap `1..100` (default `88`) |
| `device_limits` | `DeviceLimits \| null` | no | `downscale_qwen`, `use_cooldown`, `max_kontext_pixels`, `allow_arp_fallback` |
| `guard_policy` | `GuardPolicy \| null` | no | Enables Protected Node Approval Gate when present |

## `GuardPolicy`

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `headroom_url` | `str \| null` | `None` | HTTP/HTTPS read-only headroom endpoint (`GET /status`) |
| `min_free_gb` | `float` | `6.0` | Minimum free RAM required |
| `safety_margin_gb` | `float` | `6.0` | Required RAM remaining after estimated model footprint |
| `require_ac` | `bool` | `true` | Fail closed when running on battery |
| `require_lid_open` | `bool` | `true` | Fail closed if clamshell lid is closed |
| `reject_large_llm_gb` | `float` | `4.0` | Reject render if large local LLM is loaded in memory |
| `require_human_approval` | `bool` | `true` | Require active human approval lease |
| `max_lease_minutes` | `int` | `1440` | Maximum lease TTL (`1..1440` min) |

## `ApprovalState` (In-Memory Lease)

| Field | Type | Description |
| :--- | :--- | :--- |
| `approved` | `bool` | Whether a valid non-expired human lease is active |
| `scope` | `"none" \| "panel" \| "batch" \| "window"` | Lease scope (`panel` is single-use; `batch` is `job_id`-scoped; `window` is time-boxed) |
| `panel_id` / `job_id` | `str \| null` | Target scope identifier |
| `expires_at` / `seconds_remaining` | `float / int \| null` | Lease expiration timestamp & remaining TTL |
| `granted_by` | `str \| null` | Human caller identity (`human_ui`); agent/tool callers receive HTTP `403` |
| `cancelled_streams` | `int \| null` | Count of live streams aborted on revocation |

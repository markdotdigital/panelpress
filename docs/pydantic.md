# Pydantic v2 (`2.14.4`)

> Strict domain schemas (`schema_version=1`), normalized coordinate invariants, and request/config validation.

## Key APIs and Patterns

### Normalized Coordinate & Dimension Validators

`src/panelpress/models.py` enforces finite bounds at deserialization time:
- `_validate_norm_point`: `[x, y]` finite floats in `[0.0, 1.0]`, rounded to 4 decimals.
- `_validate_norm_rect`: `[x0, y0, x1, y1]` finite floats satisfying `0.0 <= x0 < x1 <= 1.0` and `0.0 <= y0 < y1 <= 1.0`.
- `_validate_64px_dim`: `PanelRender.width` / `height` must be `>= 64` and divisible by `64`.
- `_validate_hex_color`: `#RGB` or `#RRGGBB` only (`SfxItem`, `CoverMeta.accent_color`).

### Domain Invariants in `@model_validator`

```python
@model_validator(mode="after")
def _enforce_environment_lora_rule(self) -> Slot:
    if self.panel_type == "environment":
        self.lora_name = None
        self.lora_strength = 0.0
    return self
```

- `Page._validate_slots_against_template`: auto-populates missing slots from `KOMA_TEMPLATES[self.template_id]["slot_ids"]` or rejects mismatched slot keys.
- `EngineConfig._validate_adapter_constraints`: restricts `blueprint` / `draw_things_grpc` to `role="image"`, `lm_studio` / `ollama` / `openai_compat` to `role="writer"`, and requires a non-empty `endpoint` for all non-blueprint adapters.
- `VlmQaReport.enforce_qa_invariants`: forces `passed=False` and caps `score` if any anatomy, coherence, adherence, identity, or 64px-alignment check fails.

### Nullable Field Clearing on Partial Updates

`ProjectPatchRequest` and `EnginePatchRequest` preserve explicit `null` values in `model_fields_set` (checked via `patch.model_fields_set`) so callers can clear `default_writer_engine_id`, `endpoint`, `secret_env`, `device_limits`, or `guard_policy` without treating `None` as "omit field".

## Configuration

**File**: `src/panelpress/models.py`

All persisted projects carry `schema_version: Literal[1] = 1` and validate through `ProjectState.model_validate(...)` before atomic disk write (`atomic_write_json`).

## Common Pitfalls

- **Direct `dict` Mutation Bypassing Validation**: Always re-validate mutated `ProjectState` / `Page` objects through `model_validate` before `save_project` so failed compound `PATCH` calls roll back cleanly with HTTP `422`.
- **Non-Finite Floats (`NaN` / `inf`)**: Handled explicitly in validators and `json_utils.validation_error_detail` because `json.dumps` / `JSONResponse` rejects non-finite floats by default.

## Links

- Official docs: https://docs.pydantic.dev/latest/

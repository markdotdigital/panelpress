"""JSON sanitization helpers for FastAPI and Pydantic validation error responses."""

from __future__ import annotations

import math
from typing import Any

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError


def sanitize_for_json(val: Any) -> Any:
    """Recursively convert non-finite floats into JSON-compliant strings."""
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, dict):
        return {k: sanitize_for_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_for_json(v) for v in val]
    return val


def validation_error_detail(exc: ValidationError | RequestValidationError) -> Any:
    """Encode Pydantic/FastAPI validation errors safely for JSONResponse / HTTPException."""
    encoded = jsonable_encoder(
        exc.errors(),
        custom_encoder={float: lambda v: v if math.isfinite(v) else str(v)},
    )
    return sanitize_for_json(encoded)

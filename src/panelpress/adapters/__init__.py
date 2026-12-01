"""Engine adapter protocols and registry."""

from panelpress.adapters.base import (
    AdapterInpaintRequest,
    AdapterRenderRequest,
    AdapterRenderResult,
    EngineProbeResult,
    EventEmitter,
    ImageEngineAdapter,
    WriterEngineAdapter,
)
from panelpress.adapters.registry import EngineRegistry

__all__ = [
    "AdapterInpaintRequest",
    "AdapterRenderRequest",
    "AdapterRenderResult",
    "EngineProbeResult",
    "EngineRegistry",
    "EventEmitter",
    "ImageEngineAdapter",
    "WriterEngineAdapter",
]

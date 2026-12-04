"""引擎适配器：vLLM（跨版本探测）与本地 torch 引擎。"""

from .base import AdapterChunk, AdapterSampling, EngineAdapter, RequestHandle
from .local import LocalEngineAdapter

__all__ = [
    "AdapterChunk",
    "AdapterSampling",
    "EngineAdapter",
    "RequestHandle",
    "LocalEngineAdapter",
]

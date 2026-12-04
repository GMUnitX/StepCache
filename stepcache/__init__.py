"""StepCache · 面向 vLLM 的步骤级输出缓存。

以“输出缓存”为核心：在生成过程内部用模型自身的输出分布（top-K logprobs
草图）切分步骤，并在每个新步骤首 token 处检索步骤级输出缓存；命中则把
缓存内容直接注入可见回复与上下文（跳过该段内容的逐 token 生成），未命中
照常生成。只做真实推理集成，不引入额外嵌入模型，不读取注意力权重。

与 StepMem 的关系：StepCache 是 StepMem 思路的生产化迁移——同样的“步骤
切分 + 步骤键检索 + 可见注入”，但探针信号从隐藏状态换成了 vLLM 公开 API
可得的输出分布，检索/注入改为“中止+重提”的引擎级编排，并新增非等待
模式、容量淘汰、时间戳清理与异构设备。
"""

from __future__ import annotations

from .adapters.base import AdapterChunk, AdapterSampling, EngineAdapter, RequestHandle
from .adapters.local import LocalEngineAdapter
from .calibrate import calibrate, calibrate_async, CalibrationResult
from .config import (
    CacheConfig,
    DevicesConfig,
    EngineConfig,
    ProbeConfig,
    RetrievalConfig,
    SamplingConfig,
    StepCacheConfig,
    SteppingConfig,
)
from .engine import (
    StepCacheAsyncEngine,
    StepCacheEngine,
    load_seed_dataset,
    validate_seed_record,
)
from .errors import (
    ConfigMismatchError,
    ContextOverflowError,
    DimensionMismatchError,
    EngineError,
    EngineNotSupportedError,
    SketchUnavailableError,
    StepCacheError,
    StoreError,
)
from .sketch import Sketcher
from .stepping import ClosedStep, StepDecision, StepTracker, TrackerSnapshot
from .store import CacheStore
from .types import (
    CacheHit,
    CacheRecord,
    DoneEvent,
    GenerationResult,
    GenerationStats,
    InjectionEvent,
    InjectionInfo,
    ProfileResult,
    PurgeResult,
    RetrievalEvent,
    RetrievalHit,
    RetrievalInfo,
    SeedResult,
    SeedStats,
    StepEndEvent,
    StepInfo,
    StepStartEvent,
    TokenEvent,
)
from .utils import sanitize_memory_text, strip_matched_prefix

__version__ = "1.0.0"

__all__ = [
    "StepCacheEngine",
    "StepCacheAsyncEngine",
    "StepCacheConfig",
    "EngineConfig",
    "ProbeConfig",
    "SteppingConfig",
    "RetrievalConfig",
    "CacheConfig",
    "DevicesConfig",
    "SamplingConfig",
    "CacheStore",
    "Sketcher",
    "StepTracker",
    "ClosedStep",
    "StepDecision",
    "TrackerSnapshot",
    "LocalEngineAdapter",
    "EngineAdapter",
    "RequestHandle",
    "AdapterChunk",
    "AdapterSampling",
    "calibrate",
    "calibrate_async",
    "CalibrationResult",
    "load_seed_dataset",
    "validate_seed_record",
    "sanitize_memory_text",
    "strip_matched_prefix",
    "CacheRecord",
    "CacheHit",
    "RetrievalHit",
    "RetrievalInfo",
    "StepInfo",
    "InjectionInfo",
    "GenerationStats",
    "GenerationResult",
    "ProfileResult",
    "PurgeResult",
    "SeedResult",
    "SeedStats",
    "TokenEvent",
    "StepStartEvent",
    "StepEndEvent",
    "RetrievalEvent",
    "InjectionEvent",
    "DoneEvent",
    "StepCacheError",
    "EngineError",
    "EngineNotSupportedError",
    "SketchUnavailableError",
    "ContextOverflowError",
    "StoreError",
    "DimensionMismatchError",
    "ConfigMismatchError",
    "__version__",
]

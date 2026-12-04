"""StepCache 的数据结构与流式事件。

命名延续了 StepMem 的风格，便于迁移：

* ``CacheRecord`` / ``CacheHit`` —— 缓存库中的条目与检索结果；
* ``StepInfo`` / ``RetrievalInfo`` / ``InjectionInfo`` —— 一次生成的审计轨迹；
* ``TokenEvent`` 等 —— 流式事件，消费方式与 StepMem 一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from .utils import to_jsonable


@dataclass
class CacheRecord:
    """缓存库中的一条输出缓存条目。

    text 保持模型生成时的原始形态（步骤原文）。
    timestamp 在写入时创建，被召回（命中注入）时刷新为当时——容量淘汰
    按该时间戳从旧到新进行，常用条目因此不会过期。
    """

    id: int
    text: str
    session_id: str
    step_index: int
    token_count: int
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheHit:
    """一次检索结果。similarity 为余弦相似度（键已 L2 归一化）。"""

    record: CacheRecord
    similarity: float


# StepMem 风格别名：两个项目的数据结构同名对照。
MemoryRecord = CacheRecord
RetrievalHit = CacheHit


@dataclass
class RetrievalInfo:
    """一次检索决策记录。

    position 是触发检索的步骤首 token 在上下文中的绝对位置。
    held_tokens: 非等待模式下为等待本次检索结果而暂扣（未下发）的
    token 数；等待模式下恒为 0。
    """

    similarity: Optional[float]
    threshold: float
    accepted: bool
    reason: str
    record_id: Optional[int] = None
    record_text: Optional[str] = None
    injected_tokens: int = 0
    position: Optional[int] = None
    held_tokens: int = 0
    waited_ms: float = 0.0


@dataclass
class StepInfo:
    """生成结果中的一个步骤。位置均为上下文中的绝对 token 位置。"""

    index: int
    start_position: int
    end_position: int
    token_ids: list[int]
    text: str
    boundary_similarity: Optional[float]
    boundary_reason: str
    stored: bool = False
    record_id: Optional[int] = None
    retrieval: Optional[RetrievalInfo] = None


@dataclass
class InjectionInfo:
    """一次成功的缓存注入。text 是实际写入回复/上下文的文本。"""

    step_index: int
    record_id: int
    similarity: float
    text: str
    token_count: int
    position: int
    discarded_tokens: int = 0


@dataclass
class GenerationStats:
    """一次完整生成的统计。

    generated_tokens 只统计最终进入可见输出的模型生成 token；
    discarded_tokens 是非等待模式命中后被丢弃的暂扣 token；
    resubmissions 是中止+重提请求的次数（注入命中发生一次至少一次）。
    """

    prompt_tokens: int
    generated_tokens: int
    steps: int
    boundaries: int
    retrievals: int
    injections: int
    injected_tokens: int
    stored_steps: int
    discarded_tokens: int
    resubmissions: int
    cache_hits: int
    evictions: int
    prefix_cache_reuse_tokens: int
    elapsed_seconds: float
    tokens_per_second: float
    finish_reason: str


@dataclass
class GenerationResult:
    """一次完整生成的可审计结果。"""

    text: str
    prompt_text: str
    context_text: str
    steps: list[StepInfo]
    injections: list[InjectionInfo]
    stats: GenerationStats
    session_id: str
    retrievals: list[RetrievalInfo] = field(default_factory=list)

    def to_dict(
        self,
        include_context: bool = True,
        include_token_ids: bool = False,
    ) -> dict[str, Any]:
        data = to_jsonable(self)
        if not include_context:
            data.pop("context_text", None)
        for step in data.get("steps", []):
            tokens = step.get("token_ids") or []
            step["token_count"] = len(tokens)
            if not include_token_ids:
                step.pop("token_ids", None)
        return data


@dataclass
class ProfileResult:
    """用于阈值校准的原始统计结果（基于输出分布草图）。"""

    text: str
    token_ids: list[int]
    token_texts: list[str]
    sketch_similarities: list[Optional[float]]
    sketches: np.ndarray
    finish_reason: str

    def summary(self) -> dict[str, Any]:
        sims = [s for s in self.sketch_similarities if s is not None]
        return {
            "generated_tokens": len(self.token_ids),
            "sketch_similarity_count": len(sims),
            "sketch_similarity_min": float(np.min(sims)) if sims else None,
            "sketch_similarity_max": float(np.max(sims)) if sims else None,
            "finish_reason": self.finish_reason,
        }


@dataclass
class PurgeResult:
    """``purge_before`` 的清理结果。"""

    removed: int
    record_ids: list[int]
    remaining: int
    cutoff: float


@dataclass
class SeedStats:
    """缓存预热/写入的统计。"""

    total: int
    stored: int
    skipped_empty: int = 0
    skipped_duplicate: int = 0
    failed: int = 0
    evictions: int = 0
    elapsed_seconds: float = 0.0
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class SeedResult:
    session_id: str
    stats: SeedStats
    errors: list[str] = field(default_factory=list)
    record_ids: list[int] = field(default_factory=list)


# ----------------------------------------------------------------------------
# 流式事件
# ----------------------------------------------------------------------------


@dataclass
class TokenEvent:
    """新下发一个 token。text 为相对上次事件的增量可见文本。

    ``generated_text`` 是截至当前的完整可见输出（可能包含已注入的缓存文本），
    而不是仅模型生成的 token 文本。非等待模式下被暂扣的 token 不会产生
    该事件，直到释放或丢弃。
    """

    token_id: int
    text: str
    context_position: int
    step_index: int
    generated_text: str


@dataclass
class StepStartEvent:
    step_index: int
    context_position: int
    reason: str  # initial | threshold | max_tokens
    similarity: Optional[float]


@dataclass
class StepEndEvent:
    step_index: int
    text: str
    token_count: int
    stored: bool
    record_id: Optional[int]
    is_final: bool = False


@dataclass
class RetrievalEvent:
    """一次检索决策（含发起与放弃）。非等待模式下该事件在检索结果
    返回时发出（检索发起的时点由 TokenEvent / StepStartEvent 体现）。"""

    step_index: int
    similarity: Optional[float]
    accepted: bool
    reason: str
    record_id: Optional[int] = None
    record_text: Optional[str] = None
    position: Optional[int] = None
    held_tokens: int = 0
    waited_ms: float = 0.0


@dataclass
class InjectionEvent:
    """缓存注入事件：text 同时写入可见回复和上下文（经重提请求进入 KV cache）。

    流式消费方需要把 ``text`` 追加到可见输出；``DoneEvent.result.text`` 已包含它。
    ``discarded_tokens`` 是本次命中丢弃的暂扣 token 数。
    """

    step_index: int
    record_id: int
    similarity: float
    text: str
    token_count: int
    position: int
    discarded_tokens: int = 0


@dataclass
class DoneEvent:
    result: GenerationResult


Event = Union[
    TokenEvent,
    StepStartEvent,
    StepEndEvent,
    RetrievalEvent,
    InjectionEvent,
    DoneEvent,
]

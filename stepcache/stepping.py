"""步骤切分状态机（草图信号版）。

``StepTracker`` 逐 token 消费探针草图 D[i-1]（产生第 i 个 token 的输出分布），
以相邻决策点草图余弦判定步骤边界。与 StepMem 不同的一点是它支持
``checkpoint`` / ``restore``：非等待模式命中后要丢弃暂扣 token，跟踪器状态
必须回滚到检索发起时（步骤首 token 观察完毕）的快照，使注入后的生成
接续在同一个步骤上。

键的约定：步骤 [s..e] 的存储/查询键 = 观察 token s 时收到的草图 D[s-1]，
即“步骤首 token 被采样前的输出意图”。这是缓存键空间的唯一定义，
存储与检索一致使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .config import SteppingConfig
from .sketch import Sketcher


@dataclass
class ClosedStep:
    """已完成步骤的不可变快照。key 为该步骤首 token 观察到的草图。"""

    index: int
    start_position: int
    end_position: int
    token_ids: list[int]
    key: Optional[Any]
    start_reason: str
    start_similarity: Optional[float]


@dataclass
class StepDecision:
    """一次 ``observe`` 的判定结果。"""

    started: bool
    closed: Optional[ClosedStep]
    similarity: Optional[float]
    reason: str  # initial | threshold | max_tokens | ""
    step_index: int


@dataclass
class TrackerSnapshot:
    """``checkpoint`` 的完整可回滚状态。"""

    index: int
    start_pos: int
    start_key: Optional[Any]
    start_reason: str
    start_sim: Optional[float]
    token_ids: tuple[int, ...]
    prev_sketch: Optional[Any]
    last_pos: int
    finished: bool


def _copy_sketch(sketch):
    if sketch is None:
        return None
    if isinstance(sketch, np.ndarray):
        return np.array(sketch, dtype=np.float32, copy=True)
    # torch 张量
    try:
        return sketch.detach().clone()
    except Exception:  # pragma: no cover
        return sketch


class StepTracker:
    """逐 token 的步骤切分状态机。

    生命周期::

        tracker = StepTracker(config, sketcher)
        decision = tracker.observe(token_id, position, sketch)
        ...
        final_step = tracker.finish()

    第一个被观察的 token 永远开启第一个步骤；其草图既是该步骤的键，
    也进入下一次边界比较。
    """

    def __init__(self, config: SteppingConfig, sketcher: Sketcher) -> None:
        self.config = config
        self.sketcher = sketcher
        self.reset()

    def reset(self) -> None:
        self._index = -1
        self._start_pos = 0
        self._start_key = None
        self._start_reason = ""
        self._start_sim: Optional[float] = None
        self._token_ids: list[int] = []
        self._prev_sketch = None
        self._last_pos = 0
        self._finished = False

    # ------------------------------------------------------------------ 状态视图

    @property
    def has_open_step(self) -> bool:
        return self._index >= 0 and not self._finished

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def current_token_count(self) -> int:
        return len(self._token_ids)

    @property
    def current_start_position(self) -> int:
        return self._start_pos

    # ------------------------------------------------------------------ 内部

    def _begin(
        self,
        position: int,
        sketch,
        reason: str,
        similarity: Optional[float],
    ) -> None:
        self._index += 1
        self._start_pos = int(position)
        self._start_key = _copy_sketch(sketch)
        self._start_reason = reason
        self._start_sim = similarity
        self._token_ids = []

    def _close(self, end_position: int) -> ClosedStep:
        return ClosedStep(
            index=self._index,
            start_position=self._start_pos,
            end_position=int(end_position),
            token_ids=list(self._token_ids),
            key=_copy_sketch(self._start_key),
            start_reason=self._start_reason,
            start_similarity=self._start_sim,
        )

    # ------------------------------------------------------------------ 主接口

    def observe(self, token_id: int, position: int, sketch) -> StepDecision:
        """观察一个刚生成（并已 commit 或被暂扣）的 token。

        sketch 为该 token 携带的探针草图 D[position-1]；None 表示探针信号
        缺失（引擎未返回 logprobs），此时不触发边界，步骤照常推进。
        """
        if self._finished:
            raise RuntimeError("StepTracker.finish() 之后不能再 observe")
        position = int(position)
        token_id = int(token_id)

        # 第一个 token：强制开启第一个步骤。
        if self._index < 0:
            self._begin(position, sketch, "initial", None)
            self._token_ids.append(token_id)
            self._prev_sketch = _copy_sketch(sketch)
            self._last_pos = position
            return StepDecision(
                started=True,
                closed=None,
                similarity=None,
                reason="initial",
                step_index=self._index,
            )

        similarity = self.sketcher.cosine(self._prev_sketch, sketch)

        reason = ""
        if (
            self.config.max_step_tokens
            and len(self._token_ids) >= self.config.max_step_tokens
        ):
            reason = "max_tokens"
        elif (
            similarity is not None
            and similarity < self.config.boundary_threshold
            and len(self._token_ids) >= self.config.min_step_tokens
        ):
            reason = "threshold"

        if reason:
            closed = self._close(self._last_pos)
            self._begin(position, sketch, reason, similarity)
            self._token_ids.append(token_id)
            self._prev_sketch = _copy_sketch(sketch)
            self._last_pos = position
            return StepDecision(
                started=True,
                closed=closed,
                similarity=similarity,
                reason=reason,
                step_index=self._index,
            )

        self._token_ids.append(token_id)
        self._prev_sketch = _copy_sketch(sketch)
        self._last_pos = position
        return StepDecision(
            started=False,
            closed=None,
            similarity=similarity,
            reason="",
            step_index=self._index,
        )

    # ------------------------------------------------------------------ 快照

    def checkpoint(self) -> TrackerSnapshot:
        """保存当前状态（用于非等待模式命中后的回滚）。"""
        return TrackerSnapshot(
            index=self._index,
            start_pos=self._start_pos,
            start_key=_copy_sketch(self._start_key),
            start_reason=self._start_reason,
            start_sim=self._start_sim,
            token_ids=tuple(self._token_ids),
            prev_sketch=_copy_sketch(self._prev_sketch),
            last_pos=self._last_pos,
            finished=self._finished,
        )

    def restore(self, snapshot: TrackerSnapshot) -> None:
        """恢复到快照状态（丢弃快照之后的所有观察）。"""
        self._index = snapshot.index
        self._start_pos = snapshot.start_pos
        self._start_key = _copy_sketch(snapshot.start_key)
        self._start_reason = snapshot.start_reason
        self._start_sim = snapshot.start_sim
        self._token_ids = list(snapshot.token_ids)
        self._prev_sketch = _copy_sketch(snapshot.prev_sketch)
        self._last_pos = snapshot.last_pos
        self._finished = snapshot.finished

    def finish(self) -> Optional[ClosedStep]:
        """结束生成，返回尚未关闭的步骤（没有则返回 None）。"""
        if self._finished:
            return None
        self._finished = True
        if self._index < 0 or not self._token_ids:
            return None
        return self._close(self._last_pos)

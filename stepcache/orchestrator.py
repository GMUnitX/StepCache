"""请求编排：步骤切分、检索挂起（等待/非等待）、注入与流式事件。

一次生成被编排为若干次引擎请求：原始提交 + 每次"中止+重提"。重提的
prompt 是完整已提交上下文（prompt + 已下发生成 token + 已注入缓存文本），
vLLM 的前缀缓存让重提几乎不需要重新计算共享前缀；这正是保护 vLLM 原生
前缀缓存与并发调度的集成方式——本模块不做任何引擎内部干预。

语义对齐 StepMem
----------------
* 每个新步骤的首 token 立即下发（可见），随后以该步骤的键发起检索；
* 等待模式（``retrieval.mode="wait"``）：在首 token 处中止请求，等检索
  结果，命中则重提时注入缓存文本，未命中则重提继续生成；
* 非等待模式（``"nonwait"``）：不中止请求，继续生成至多 ``max_hold_tokens``
  个 token 且暂扣不下发；检索结果返回时：命中 → 丢弃暂扣 token、注入
  缓存文本（跟踪器回滚到检索发起时的快照）；未命中 → 释放暂扣 token
  继续生成；暂扣满仍未返回 → 中止请求并等待检索结果。检索结果在暂扣
  未满时提前返回也一样处理（未命中时无需中止，直接续流）；
* 注入的缓存文本进入可见回复与上下文，但不进入任何步骤的 token 序列，
  因此不会在写入模式下被再次入库（被召回内容永不重复入库）；
* 单次回复的首个步骤只用于首次检索，即使写入模式也不入库；
* 被召回条目 ``touch()`` 刷新时间戳（容量淘汰按时间戳从旧到新）；
* 生成结束（EOS/长度/停止串）时仍有检索挂起：取消检索、释放暂扣 token
  （它们是有效输出），推迟的步骤闭合照常入库，但不再发起新检索。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, List, Optional, Sequence, Tuple

from .adapters.base import AdapterSampling, EngineAdapter, RequestHandle
from .config import StepCacheConfig
from .errors import ContextOverflowError
from .sketch import Sketcher
from .stepping import ClosedStep, StepTracker, TrackerSnapshot
from .store import CacheStore
from .types import (
    DoneEvent,
    Event,
    GenerationResult,
    GenerationStats,
    InjectionEvent,
    InjectionInfo,
    RetrievalEvent,
    RetrievalInfo,
    StepEndEvent,
    StepInfo,
    StepStartEvent,
    TokenEvent,
)
from .utils import (
    IncrementalDecoder,
    find_stop_string,
    safe_decode,
    safe_encode,
    sanitize_memory_text,
    strip_matched_prefix,
)

LOGGER = logging.getLogger("stepcache")


@dataclass
class _HeldToken:
    """非等待模式下被暂扣的 token。"""

    token_id: int
    position: int
    sketch: Any
    step_index: int


@dataclass
class _DeferredBoundary:
    """暂扣期间发生、待暂扣解决后处理的边界。

    两种形态：``closed`` 非 None 表示一个步骤闭合（释放后入库/下发事件）；
    ``closed`` 为 None 表示一个新步骤首 token（释放后发起检索，
    ``token_id`` 是该首 token）。
    """

    step_index: int
    position: int
    key_sketch: Any
    reason: str
    similarity: Optional[float]
    token_id: int = 0
    closed: Optional[ClosedStep] = None


@dataclass
class _PendingRetrieval:
    """一次进行中的检索。"""

    task: "asyncio.Task[_RetrievalOutcome]"
    step_index: int
    position: int
    key_sketch: Any
    start_token_id: int
    ctx_len: int
    snapshot: TrackerSnapshot
    steps_len: int
    created_at: float
    aborted_for_wait: bool = False
    held: List[_HeldToken] = field(default_factory=list)
    deferred: List[_DeferredBoundary] = field(default_factory=list)


@dataclass
class _RetrievalOutcome:
    """检索任务的结果（在事件循环上消费）。"""

    accepted: bool
    reason: str
    similarity: Optional[float]
    record_id: Optional[int]
    record_text: Optional[str]
    inject_ids: List[int] = field(default_factory=list)
    inject_text: str = ""


def _miss(reason: str, similarity: Optional[float] = None,
          record_id: Optional[int] = None,
          record_text: Optional[str] = None) -> _RetrievalOutcome:
    return _RetrievalOutcome(
        accepted=False, reason=reason, similarity=similarity,
        record_id=record_id, record_text=record_text,
    )


class StepCacheSession:
    """一次生成的完整编排。以异步生成器产出事件流。"""

    def __init__(
        self,
        config: StepCacheConfig,
        adapter: EngineAdapter,
        store: CacheStore,
        sketcher: Sketcher,
        *,
        prompt_ids: Sequence[int],
        prompt_text: str,
        sampling: Any,
        session_id: Optional[str] = None,
    ) -> None:
        self.cfg = config
        self.adapter = adapter
        self.store = store
        self.sketcher = sketcher
        self.prompt_ids = list(prompt_ids)
        self.prompt_text = prompt_text
        self.sampling = sampling
        self.session_id = session_id or uuid.uuid4().hex[:12]

        # ---- 上下文状态 ----
        # _committed_ids 是已提交上下文的完整 token 序列（prompt + 已提交
        # 生成 token + 已注入缓存文本，按时间顺序），即下一次重提的 prompt。
        # 暂扣中的 token 不在其中（释放时提交，命中时丢弃）。
        self._committed_ids: List[int] = list(self.prompt_ids)
        self._next_position = len(self.prompt_ids)
        self.generated_ids: List[int] = []
        self._budget = int(self.sampling.max_new_tokens)
        self._max_ctx = int(adapter.max_model_len)

        self.tracker = StepTracker(config.stepping, sketcher)
        self.decoder = IncrementalDecoder(
            adapter.tokenizer, skip_special_tokens=True
        )

        # ---- 结果状态 ----
        self.steps: List[StepInfo] = []
        self.retrievals: List[RetrievalInfo] = []
        self.injections: List[InjectionInfo] = []
        self.injected_record_ids: set[int] = set()
        self.last_written_id: Optional[int] = None
        self._memory_spans: List[Tuple[int, str]] = []
        self._emitted_len = 0
        self._final_trim_chars = 0
        self.finish_reason: Optional[str] = None

        # ---- 运行状态 ----
        self._pending: Optional[_PendingRetrieval] = None
        self._request: Optional[RequestHandle] = None
        self._discard_held_count = 0
        self._resubmissions = 0
        self._prefix_reuse_tokens = 0
        self._store_evictions = 0
        self._store_hits = 0
        self._start_time = time.perf_counter()

    # ------------------------------------------------------------------ 上下文辅助

    def _ctx_token_ids(self) -> List[int]:
        """当前已提交上下文的 token 序列（重提 prompt）。"""
        return list(self._committed_ids)

    def _remaining_budget(self) -> int:
        return max(0, self._budget)

    # ------------------------------------------------------------------ 主入口

    async def run(self) -> AsyncIterator[Event]:
        """执行生成，产出事件流，最后产出 DoneEvent。"""
        if len(self.prompt_ids) + 1 > self._max_ctx:
            raise ContextOverflowError(
                f"prompt 长度 {len(self.prompt_ids)} 已达到上限 {self._max_ctx}"
            )
        try:
            async for event in self._run_requests():
                yield event
        finally:
            await self._cleanup_request()

        if self.finish_reason is None:
            self.finish_reason = "max_new_tokens"

        # 结束收尾：关闭最后一步（暂扣此时应已解决）。
        closed = self.tracker.finish()
        if closed is not None:
            async for event in self._close_step(closed, is_final=True):
                yield event

        yield DoneEvent(result=self._build_result())

    # ------------------------------------------------------------------ 请求循环

    async def _run_requests(self) -> AsyncIterator[Event]:
        prompt = self._ctx_token_ids()
        while True:
            if self._remaining_budget() <= 0:
                # 生成预算耗尽：不再提交新请求（防止重提循环失控）。
                if self.finish_reason is None:
                    self.finish_reason = "length"
                return
            request = await self._submit(prompt)
            self._request = request
            action: Optional[List[int]] = None
            finished_normally = False
            try:
                while True:
                    chunk = await request.next_chunk()
                    if chunk is None:
                        finished_normally = True
                        break
                    if chunk.prefix_cache_reuse_tokens:
                        self._prefix_reuse_tokens += chunk.prefix_cache_reuse_tokens
                    events, action = await self._consume_chunk(chunk)
                    for event in events:
                        yield event
                    if action is not None or chunk.finish_reason is not None:
                        finished_normally = (
                            action is None and chunk.finish_reason is not None
                        )
                        break
            finally:
                if not finished_normally:
                    # 重提、异常或取消：中止旧请求，避免引擎侧僵尸生成。
                    try:
                        await request.abort()
                    except Exception as exc:  # pragma: no cover
                        LOGGER.debug("中止请求失败（忽略）: %s", exc)
                    drain = getattr(request, "drain", None)
                    if callable(drain):
                        try:
                            await drain()
                        except Exception:  # pragma: no cover
                            pass
                self._request = None

            if action is None:
                return  # 正常结束（finish_reason 已在消费中记录）
            prompt = action

    async def _submit(self, prompt_ids: List[int]) -> RequestHandle:
        if len(prompt_ids) + 1 > self._max_ctx:
            raise ContextOverflowError(
                f"上下文长度 {len(prompt_ids)} 已达到上限 {self._max_ctx}"
            )
        params = AdapterSampling(
            max_tokens=max(1, self._remaining_budget()),
            temperature=(
                0.0 if not self.sampling.do_sample else self.sampling.temperature
            ),
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
            min_p=self.sampling.min_p,
            repetition_penalty=self.sampling.repetition_penalty,
            no_repeat_ngram_size=self.sampling.no_repeat_ngram_size,
            seed=self.sampling.seed,
            stop=self.sampling.stop_strings,
            stop_token_ids=self.sampling.eos_token_ids,
            logprobs=self.cfg.probe.probe_k,
        )
        request_id = f"stepcache-{self.session_id}-{self._resubmissions}"
        self._resubmissions += 1
        return await self.adapter.submit(prompt_ids, params, request_id)

    async def _cleanup_request(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            if not pending.task.done():
                pending.task.cancel()
                try:
                    await pending.task
                except BaseException:
                    pass

    # ------------------------------------------------------------------ token 消费

    async def _consume_chunk(
        self, chunk
    ) -> Tuple[List[Event], Optional[List[int]]]:
        """消费一个批次，返回 (事件, 可选的重提 prompt)。

        重提 prompt 非 None 表示本请求应被中止并以新上下文重提。
        """
        events: List[Event] = []
        action: Optional[List[int]] = None
        for idx, token_id in enumerate(chunk.token_ids):
            sketch = self.sketcher.sketch(
                chunk.logprobs[idx] if idx < len(chunk.logprobs) else None
            )
            position = self._next_position
            action = await self._consume_token(token_id, position, sketch, events)
            if action is not None:
                return events, action
        if chunk.finish_reason is not None:
            if self._pending is not None:
                # 生成结束时检索仍挂起（非等待模式）：取消检索、释放暂扣。
                events.extend(await self._finalize_pending_at_finish())
            self._record_finish(chunk.finish_reason)
        return events, None

    def _record_finish(self, reason: str) -> None:
        if self.finish_reason is not None:
            return
        if reason == "error":
            self.finish_reason = "error"
        elif reason in ("abort", "cancelled"):
            self.finish_reason = "aborted"
        else:
            self.finish_reason = reason if reason else "stop"

    async def _consume_token(
        self,
        token_id: int,
        position: int,
        sketch: Any,
        events: List[Event],
    ) -> Optional[List[int]]:
        """处理一个生成 token；返回重提 prompt 或 None。"""

        # ---- 暂扣窗口内：只观察，不下发 ----
        if self._pending is not None:
            return await self._hold_token(token_id, position, sketch, events)

        decision = self.tracker.observe(token_id, position, sketch)
        self.generated_ids.append(token_id)
        self._committed_ids.append(token_id)
        self._next_position += 1
        self._budget -= 1

        self.decoder.update(self.generated_ids)
        composed = self._compose_output_text()
        events.append(
            TokenEvent(
                token_id=token_id,
                text=self._emit_delta(composed),
                context_position=position,
                step_index=max(decision.step_index, 0),
                generated_text=composed,
            )
        )

        if decision.closed is not None:
            async for event in self._close_step(decision.closed, is_final=False):
                events.append(event)

        if decision.started:
            self.steps.append(
                StepInfo(
                    index=decision.step_index,
                    start_position=position,
                    end_position=position,
                    token_ids=[],
                    text="",
                    boundary_similarity=decision.similarity,
                    boundary_reason=decision.reason,
                )
            )
            events.append(
                StepStartEvent(
                    step_index=decision.step_index,
                    context_position=position,
                    reason=decision.reason,
                    similarity=decision.similarity,
                )
            )
            should_retrieve = self.cfg.retrieval.enabled and not (
                decision.reason == "initial"
                and not self.cfg.retrieval.retrieve_on_initial_step
            )
            if should_retrieve:
                return await self._initiate_retrieval(
                    decision.step_index, sketch, position, token_id, events
                )
        return None

    # ------------------------------------------------------------------ 暂扣（非等待模式）

    async def _hold_token(
        self,
        token_id: int,
        position: int,
        sketch: Any,
        events: List[Event],
    ) -> Optional[List[int]]:
        pending = self._pending
        assert pending is not None
        decision = self.tracker.observe(token_id, position, sketch)
        # 暂扣 token 只登记在挂起结构中：不进入 _committed_ids /
        # generated_ids（释放时提交，命中时丢弃），也不更新解码器。
        self._next_position += 1
        self._budget -= 1
        pending.held.append(
            _HeldToken(token_id, position, sketch, decision.step_index)
        )

        if decision.closed is not None:
            # 暂扣期间关闭的步骤：推迟到暂扣解决后入库/下发事件。
            pending.deferred.append(
                _DeferredBoundary(
                    step_index=decision.closed.index,
                    position=decision.closed.end_position,
                    key_sketch=decision.closed.key,
                    reason=decision.closed.start_reason,
                    similarity=decision.closed.start_similarity,
                    token_id=int(token_id),
                    closed=decision.closed,
                )
            )

        if decision.started:
            # 暂扣期间出现的新步骤首 token：StepInfo 立即登记（与正常
            # 路径一致），检索推迟到暂扣解决后发起。
            self.steps.append(
                StepInfo(
                    index=decision.step_index,
                    start_position=position,
                    end_position=position,
                    token_ids=[],
                    text="",
                    boundary_similarity=decision.similarity,
                    boundary_reason=decision.reason,
                )
            )
            pending.deferred.append(
                _DeferredBoundary(
                    step_index=decision.step_index,
                    position=position,
                    key_sketch=sketch,
                    reason=decision.reason,
                    similarity=decision.similarity,
                    token_id=int(token_id),
                )
            )

        # 检索结果已提前返回：立即解决（未命中可直接续流，无需中止）。
        if pending.task.done():
            outcome = self._collect_task(pending)
            return await self._resolve_pending(pending, outcome, events)

        if len(pending.held) >= self.cfg.retrieval.max_hold_tokens:
            # 暂扣已满：中止请求，等待检索结果。
            await self._abort_current()
            pending.aborted_for_wait = True
            outcome = await self._await_pending(pending)
            return await self._resolve_pending(pending, outcome, events)

        return None

    def _collect_task(self, pending: _PendingRetrieval) -> _RetrievalOutcome:
        try:
            return pending.task.result()
        except Exception as exc:
            LOGGER.error("检索任务异常: %s", exc)
            return _miss("store_error")

    # ------------------------------------------------------------------ 检索发起/解决

    async def _initiate_retrieval(
        self,
        step_index: int,
        key_sketch: Any,
        position: int,
        start_token_id: int,
        events: List[Event],
    ) -> Optional[List[int]]:
        cfg = self.cfg.retrieval
        # 在发起时固化检索需要的会话状态：非等待模式下请求会继续跑，
        # 这些值在任务执行期间可能变化。
        start_token_id = int(start_token_id)
        ctx_len = self._next_position
        task = asyncio.create_task(
            self._run_retrieval(
                step_index, key_sketch, position, start_token_id, ctx_len
            )
        )
        pending = _PendingRetrieval(
            task=task,
            step_index=step_index,
            position=position,
            key_sketch=key_sketch,
            start_token_id=start_token_id,
            ctx_len=ctx_len,
            snapshot=self.tracker.checkpoint(),
            steps_len=len(self.steps),
            created_at=time.perf_counter(),
        )
        self._pending = pending

        if cfg.mode == "wait":
            # 等待模式：立即中止请求，暂停生成直到检索结果返回。
            await self._abort_current()
            pending.aborted_for_wait = True
            outcome = await self._await_pending(pending)
            return await self._resolve_pending(pending, outcome, events)

        # 非等待模式：请求继续跑，token 进入暂扣窗口。
        return None

    async def _abort_current(self) -> None:
        if self._request is not None:
            request, self._request = self._request, None
            try:
                await request.abort()
            except Exception as exc:  # pragma: no cover
                LOGGER.debug("中止请求失败（忽略）: %s", exc)

    async def _await_pending(
        self, pending: _PendingRetrieval
    ) -> _RetrievalOutcome:
        timeout = self.cfg.retrieval.timeout_seconds
        try:
            return await asyncio.wait_for(
                asyncio.shield(pending.task), timeout=timeout
            )
        except asyncio.TimeoutError:
            pending.task.cancel()
            LOGGER.debug("检索超时（%.1fs），按未命中继续", timeout)
            return _miss("timeout")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOGGER.error("检索任务异常: %s", exc)
            return _miss("store_error")

    async def _run_retrieval(
        self,
        step_index: int,
        key_sketch: Any,
        position: int,
        start_token_id: int,
        ctx_len: int,
    ) -> _RetrievalOutcome:
        """检索 + 门控 + 注入文本准备。

        重计算部分（矩阵检索）在线程池执行；读取的会话状态均为发起时
        固化的值或只读字段。
        """
        cfg = self.cfg.retrieval
        if key_sketch is None:
            return _miss("no_probe")
        excluded: set[int] = set()
        if cfg.exclude_injected:
            excluded.update(self.injected_record_ids)
        if cfg.exclude_last_written and self.last_written_id is not None:
            excluded.add(self.last_written_id)

        top_k = 2 if cfg.min_score_margin > 0.0 else 1
        try:
            hits = await self.store.search_async(
                key_sketch,
                top_k=top_k,
                exclude_ids=excluded,
                exclude_session=self.session_id if cfg.exclude_session else None,
            )
        except Exception as exc:
            LOGGER.error("StepCache 检索失败: %s", exc)
            return _miss("store_error")

        if not hits:
            return _miss("no_candidates")

        best = hits[0]
        similarity = float(best.similarity)
        if not (similarity > cfg.threshold):
            return _miss(
                "below_threshold", similarity, best.record.id, best.record.text
            )

        if cfg.min_score_margin > 0.0 and len(hits) > 1:
            margin = similarity - float(hits[1].similarity)
            if margin < cfg.min_score_margin:
                LOGGER.debug(
                    "缓存召回歧义: top1=%.4f top2=%.4f margin=%.4f < %.4f",
                    similarity,
                    float(hits[1].similarity),
                    margin,
                    cfg.min_score_margin,
                )
                return _miss(
                    "ambiguous", similarity, best.record.id, best.record.text
                )

        memory_text = self._clean_text(best.record.text)
        if not memory_text.strip():
            return _miss("empty_text", similarity, best.record.id, best.record.text)

        first_piece = self._decode_one(start_token_id)
        visible_memory = (
            strip_matched_prefix(memory_text, first_piece)
            if cfg.strip_first_token
            else memory_text
        )
        if not visible_memory.strip():
            return _miss(
                "nothing_to_inject", similarity, best.record.id, best.record.text
            )

        inject_text = f"{cfg.prefix}{visible_memory}{cfg.suffix}"
        try:
            inject_ids = self._encode_text(inject_text)
        except Exception as exc:
            LOGGER.error("缓存文本 token 化失败: %s", exc)
            return _miss("encode_error", similarity, best.record.id, best.record.text)
        if not inject_ids:
            return _miss("empty_text", similarity, best.record.id, best.record.text)
        if len(inject_ids) > cfg.max_inject_tokens:
            inject_ids = inject_ids[: cfg.max_inject_tokens]
        # 以实际进入上下文的 token 的解码结果作为可见文本，保证回复与上下文一致。
        inject_text = self._decode_many(inject_ids)
        if not inject_text.strip():
            return _miss(
                "nothing_to_inject", similarity, best.record.id, best.record.text
            )
        if ctx_len + len(inject_ids) + 1 > self._max_ctx:
            return _miss(
                "context_limit", similarity, best.record.id, best.record.text
            )

        # 召回刷新时间戳：常用条目不会因容量淘汰而丢失。
        try:
            self.store.touch(best.record.id)
        except Exception as exc:  # pragma: no cover
            LOGGER.debug("刷新时间戳失败: %s", exc)

        return _RetrievalOutcome(
            accepted=True, reason="injected", similarity=similarity,
            record_id=best.record.id, record_text=best.record.text,
            inject_ids=list(inject_ids), inject_text=inject_text,
        )

    # ------------------------------------------------------------------ 检索解决

    async def _resolve_pending(
        self,
        pending: _PendingRetrieval,
        outcome: _RetrievalOutcome,
        events: List[Event],
    ) -> Optional[List[int]]:
        self._pending = None
        held_count = len(pending.held)
        waited_ms = (time.perf_counter() - pending.created_at) * 1000.0

        info = RetrievalInfo(
            similarity=outcome.similarity,
            threshold=self.cfg.retrieval.threshold,
            accepted=outcome.accepted,
            reason=outcome.reason,
            record_id=outcome.record_id,
            record_text=outcome.record_text,
            position=pending.position,
            held_tokens=held_count,
            waited_ms=waited_ms,
        )
        self.retrievals.append(info)
        for step in self.steps:
            if step.index == pending.step_index and step.retrieval is None:
                step.retrieval = info
        events.append(
            RetrievalEvent(
                step_index=pending.step_index,
                similarity=info.similarity,
                accepted=info.accepted,
                reason=info.reason,
                record_id=info.record_id,
                record_text=info.record_text,
                position=info.position,
                held_tokens=held_count,
                waited_ms=waited_ms,
            )
        )

        if outcome.accepted:
            return await self._apply_injection(pending, outcome, events)

        # ---- 未命中：释放暂扣 token，处理推迟的边界 ----
        self._release_held(pending, events)
        needs_resubmit = pending.aborted_for_wait
        if pending.deferred:
            fired = await self._fire_deferred(pending, events)
            if fired is not None:
                return fired
            # 注意：推迟的边界可能已发起新检索（新挂起接管暂扣窗口），
            # 但旧请求若已中止，仍必须重提——不能让返回值遮蔽该信号。
        if needs_resubmit:
            return self._ctx_token_ids()
        return None

    async def _apply_injection(
        self,
        pending: _PendingRetrieval,
        outcome: _RetrievalOutcome,
        events: List[Event],
    ) -> Optional[List[int]]:
        """命中：丢弃暂扣 token，跟踪器回滚，注入缓存文本并重提。"""
        # 丢弃暂扣 token：它们从未提交（不在 _committed_ids/generated_ids），
        # 只需回滚位置游标、步骤列表与跟踪器状态。
        discarded = len(pending.held)
        self._discard_held_count += discarded
        self._next_position = pending.ctx_len
        del self.steps[pending.steps_len:]
        self.tracker.restore(pending.snapshot)
        pending.held.clear()
        pending.deferred.clear()

        # 注入文本提交进上下文；注入位置在可见文本末尾（步骤首 token 之后）。
        start = self._next_position
        self._committed_ids.extend(outcome.inject_ids)
        self._next_position += len(outcome.inject_ids)
        self._memory_spans.append((len(self.decoder.text), outcome.inject_text))
        self.injected_record_ids.add(int(outcome.record_id))
        self._store_hits += 1
        self.injections.append(
            InjectionInfo(
                step_index=pending.step_index,
                record_id=int(outcome.record_id),
                similarity=float(outcome.similarity or 0.0),
                text=outcome.inject_text,
                token_count=len(outcome.inject_ids),
                position=start,
                discarded_tokens=discarded,
            )
        )
        composed = self._compose_output_text()
        # 注入文本由 InjectionEvent 单独下发，这里推进流式游标避免重复。
        self._emitted_len = len(composed)
        events.append(
            InjectionEvent(
                step_index=pending.step_index,
                record_id=int(outcome.record_id),
                similarity=float(outcome.similarity or 0.0),
                text=outcome.inject_text,
                token_count=len(outcome.inject_ids),
                position=start,
                discarded_tokens=discarded,
            )
        )
        return self._ctx_token_ids()

    def _release_held(self, pending: _PendingRetrieval, events: List[Event]) -> None:
        """未命中：按序提交并释放暂扣 token（补发事件）。"""
        for held in pending.held:
            self.generated_ids.append(held.token_id)
            self._committed_ids.append(held.token_id)
            self.decoder.update(self.generated_ids)
            composed = self._compose_output_text()
            events.append(
                TokenEvent(
                    token_id=held.token_id,
                    text=self._emit_delta(composed),
                    context_position=held.position,
                    step_index=held.step_index,
                    generated_text=composed,
                )
            )
        pending.held.clear()

    async def _fire_deferred(
        self, pending: _PendingRetrieval, events: List[Event]
    ) -> Optional[List[int]]:
        """处理暂扣期间推迟的闭合与新步骤首 token（未命中路径）。"""
        for item in pending.deferred:
            if item.closed is not None:
                # 闭合事件：token 已释放，现在解码文本并入库。
                async for event in self._close_deferred(item):
                    events.append(event)
            else:
                # 新步骤首 token：现在发起检索（再次进入挂起窗口）。
                step = self._find_step(item.step_index)
                if step is None:
                    continue
                events.append(
                    StepStartEvent(
                        step_index=item.step_index,
                        context_position=item.position,
                        reason=item.reason,
                        similarity=item.similarity,
                    )
                )
                should_retrieve = self.cfg.retrieval.enabled and not (
                    item.reason == "initial"
                    and not self.cfg.retrieval.retrieve_on_initial_step
                )
                if should_retrieve and item.key_sketch is not None:
                    pending.deferred.clear()
                    return await self._initiate_retrieval(
                        item.step_index,
                        item.key_sketch,
                        item.position,
                        item.token_id,
                        events,
                    )
        pending.deferred.clear()
        return None

    async def _close_deferred(self, item: _DeferredBoundary) -> AsyncIterator:
        """推迟闭合的步骤：解码文本、入库、下发 StepEndEvent。"""
        closed = item.closed
        assert closed is not None
        step = self._find_step(closed.index)
        if step is None:
            step = StepInfo(
                index=closed.index,
                start_position=closed.start_position,
                end_position=closed.end_position,
                token_ids=[],
                text="",
                boundary_similarity=closed.start_similarity,
                boundary_reason=closed.start_reason,
            )
            self.steps.append(step)
        text = self._clean_text(self._decode_many(closed.token_ids))
        step.text = text
        step.token_ids = list(closed.token_ids)
        step.end_position = int(closed.end_position)

        stored = False
        record_id: Optional[int] = None
        if closed.start_reason != "initial" and self._should_store_text(
            text, len(closed.token_ids)
        ):
            record = await self._store_key_text(
                closed.key,
                text,
                closed.index,
                len(closed.token_ids),
                closed.start_reason,
                closed.start_similarity,
            )
            if record is not None:
                stored = True
                record_id = record.id
                self.last_written_id = record.id
                step.stored = True
                step.record_id = record.id
        yield StepEndEvent(
            step_index=closed.index,
            text=text,
            token_count=len(closed.token_ids),
            stored=stored,
            record_id=record_id,
            is_final=False,
        )

    def _resubmit_prompt_if_needed(
        self, pending: _PendingRetrieval
    ) -> Optional[List[int]]:
        """暂扣解决前请求已被中止时，需要重提以继续生成。"""
        if pending.aborted_for_wait:
            return self._ctx_token_ids()
        # 非等待模式暂扣未满就收到结果：请求仍在运行，无需重提。
        return None

    async def _finalize_pending_at_finish(self) -> List[Event]:
        """生成结束时检索仍挂起：取消检索、释放暂扣、闭合入库。"""
        pending, self._pending = self._pending, None
        events: List[Event] = []
        if not pending.task.done():
            pending.task.cancel()
            try:
                await pending.task
            except BaseException:
                pass
        # 释放暂扣 token（它们是有效输出；检索不再等待）。
        self._release_held(pending, events)
        # 推迟的闭合照常入库；推迟的新步骤首 token 只发事件、不再检索。
        for item in pending.deferred:
            if item.closed is not None:
                async for event in self._close_deferred(item):
                    events.append(event)
            else:
                events.append(
                    StepStartEvent(
                        step_index=item.step_index,
                        context_position=item.position,
                        reason=item.reason,
                        similarity=item.similarity,
                    )
                )
        pending.deferred.clear()
        return events

    def _find_step(self, index: int) -> Optional[StepInfo]:
        for step in self.steps:
            if step.index == index:
                return step
        return None

    # ------------------------------------------------------------------ 步骤入库

    async def _close_step(self, closed: ClosedStep, *, is_final: bool) -> AsyncIterator:
        step = self._find_step(closed.index)
        if step is None:
            step = StepInfo(
                index=closed.index,
                start_position=closed.start_position,
                end_position=closed.end_position,
                token_ids=[],
                text="",
                boundary_similarity=closed.start_similarity,
                boundary_reason=closed.start_reason,
            )
            self.steps.append(step)
        text = self._decode_many(closed.token_ids)
        if is_final and self._final_trim_chars > 0:
            trim = self._final_trim_chars
            text = text[:-trim] if trim < len(text) else ""
        text = self._clean_text(text)
        step.text = text
        step.token_ids = list(closed.token_ids)
        step.end_position = int(closed.end_position)

        stored = False
        record_id: Optional[int] = None
        # 单次回复的首个步骤（initial）只用于首次检索的键，不入库。
        if closed.start_reason != "initial" and self._should_store_text(
            text, len(closed.token_ids)
        ):
            if self._is_final_step_allowed(is_final):
                record = await self._store_key_text(
                    closed.key,
                    text,
                    closed.index,
                    len(closed.token_ids),
                    closed.start_reason,
                    closed.start_similarity,
                )
                if record is not None:
                    stored = True
                    record_id = record.id
                    self.last_written_id = record.id
                    step.stored = True
                    step.record_id = record.id
        yield StepEndEvent(
            step_index=closed.index,
            text=text,
            token_count=len(closed.token_ids),
            stored=stored,
            record_id=record_id,
            is_final=is_final,
        )

    def _should_store_text(self, text: str, token_count: int) -> bool:
        if self.store.read_only:
            return False
        if not text.strip():
            return False
        if token_count < self.cfg.cache.min_tokens_to_store:
            return False
        return True

    def _is_final_step_allowed(self, is_final: bool) -> bool:
        return bool(self.cfg.cache.store_final_step) if is_final else True

    async def _store_key_text(
        self,
        key: Any,
        text: str,
        step_index: int,
        token_count: int,
        start_reason: str,
        start_similarity: Optional[float],
    ):
        """写入缓存条目（在线程池执行，失败只记录不中断生成）。"""
        if key is None:
            return None
        model_name = (
            getattr(self.adapter, "model_id", None) or self.cfg.engine.model
        )

        def _add():
            return self.store.add(
                key,
                text,
                session_id=self.session_id,
                step_index=step_index,
                token_count=token_count,
                metadata={
                    "model": model_name,
                    "start_reason": start_reason,
                    "start_similarity": start_similarity,
                },
            )

        try:
            record = await asyncio.to_thread(_add)
        except Exception as exc:
            LOGGER.error("写入缓存条目失败: %s", exc)
            return None
        if self.store._total_evictions:
            self._store_evictions = self.store._total_evictions
        return record

    # ------------------------------------------------------------------ 文本与流式

    def _decode_many(self, ids: Sequence[int]) -> str:
        return safe_decode(
            self.adapter.tokenizer,
            ids,
            skip_special_tokens=self.cfg.cache.skip_special_tokens,
        )

    def _decode_one(self, token_id: int) -> str:
        return safe_decode(
            self.adapter.tokenizer, [token_id], skip_special_tokens=True
        )

    def _encode_text(self, text: str) -> List[int]:
        return safe_encode(self.adapter.tokenizer, text, add_special_tokens=False)

    def _clean_text(self, text: str) -> str:
        if not self.cfg.cache.sanitize_special_tokens:
            return text
        return sanitize_memory_text(
            text,
            self.adapter.tokenizer,
            self.cfg.cache.extra_special_tokens,
            strip=False,
        )

    def _compose_output_text(self, generated_text: Optional[str] = None) -> str:
        """把模型生成文本与注入的缓存片段按插入位置组合成可见输出。"""
        gen = self.decoder.text if generated_text is None else generated_text
        if not self._memory_spans:
            return gen
        parts: List[str] = []
        last = 0
        for position, text in self._memory_spans:
            position = max(0, min(int(position), len(gen)))
            if position < last:
                position = last
            parts.append(gen[last:position])
            parts.append(text)
            last = position
        parts.append(gen[last:])
        return "".join(parts)

    def _emit_delta(self, visible_text: str) -> str:
        if len(visible_text) < self._emitted_len:
            # decode 修正导致文本回缩：重发修正后的内容。
            self._emitted_len = 0
        delta = visible_text[self._emitted_len:]
        self._emitted_len = len(visible_text)
        return delta

    # ------------------------------------------------------------------ 结果

    def _build_result(self) -> GenerationResult:
        elapsed = time.perf_counter() - self._start_time
        generated_view = self.decoder.text
        if self.finish_reason == "stop" and self.sampling.stop_strings:
            stop = find_stop_string(generated_view, self.sampling.stop_strings)
            if stop is not None:
                generated_view = generated_view[: stop[0]]
        text = self._compose_output_text(generated_view)
        generated = len(self.generated_ids)
        stats = GenerationStats(
            prompt_tokens=len(self.prompt_ids),
            generated_tokens=generated,
            steps=len(self.steps),
            boundaries=sum(
                1
                for step in self.steps
                if step.boundary_reason in {"threshold", "max_tokens"}
            ),
            retrievals=len(self.retrievals),
            injections=len(self.injections),
            injected_tokens=sum(i.token_count for i in self.injections),
            stored_steps=sum(1 for step in self.steps if step.stored),
            discarded_tokens=self._discard_held_count,
            resubmissions=self._resubmissions,
            cache_hits=self._store_hits,
            evictions=self._store_evictions,
            prefix_cache_reuse_tokens=self._prefix_reuse_tokens,
            elapsed_seconds=elapsed,
            tokens_per_second=(generated / elapsed) if elapsed > 0 else 0.0,
            finish_reason=self.finish_reason or "max_new_tokens",
        )
        return GenerationResult(
            text=text,
            prompt_text=self.prompt_text,
            context_text=self._decode_many(self._ctx_token_ids()),
            steps=list(self.steps),
            injections=list(self.injections),
            stats=stats,
            session_id=self.session_id,
            retrievals=list(self.retrievals),
        )

"""StepCache 引擎门面：异步核心 + 同步桥接。

``StepCacheAsyncEngine`` 是核心：在调用方的事件循环里运行，直接暴露
异步生成 API（适合 FastAPI 等服务）。
``StepCacheEngine`` 是同步桥接：在自己的后台事件循环线程上驱动同一个
核心，以阻塞 API 服务脚本 / CLI / 离线测试。

两者共享：适配器创建（vLLM / 本地，带版本探测）、缓存库（容量/淘汰/
持久化）、草图器（异构设备）、预热写入、统计与清理。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
import uuid
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

from .adapters.base import AdapterSampling, EngineAdapter
from .adapters.local import LocalEngineAdapter
from .config import SamplingConfig, StepCacheConfig
from .errors import StepCacheError, StoreError
from .orchestrator import StepCacheSession
from .sketch import Sketcher
from .store import CacheStore
from .types import (
    DoneEvent,
    Event,
    GenerationResult,
    ProfileResult,
    PurgeResult,
    SeedResult,
    SeedStats,
)
from .utils import safe_decode, safe_encode, sanitize_memory_text

LOGGER = logging.getLogger("stepcache")


def _normalize_messages(messages) -> list[dict[str, str]]:
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    elif isinstance(messages, Mapping):
        messages = [messages]
    try:
        items = list(messages)
    except TypeError as exc:
        raise TypeError("messages 必须是 str、dict 或消息列表") from exc
    if not items:
        raise ValueError("messages 不能为空")
    normalized: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise TypeError("每条消息必须是 dict")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not role:
            raise ValueError("消息缺少合法 role")
        if not isinstance(content, str):
            raise TypeError("StepCache 只支持文本 content")
        normalized.append({"role": role, "content": content})
    return normalized


def _merge_sampling(base: SamplingConfig, sampling) -> SamplingConfig:
    if sampling is None:
        return base
    if isinstance(sampling, SamplingConfig):
        return sampling
    if isinstance(sampling, Mapping):
        allowed = {f.name for f in fields(SamplingConfig)}
        unknown = sorted(set(sampling) - allowed)
        if unknown:
            raise ValueError(f"未知采样参数: {unknown}")
        values = {f.name: getattr(base, f.name) for f in fields(SamplingConfig)}
        values.update(sampling)
        return SamplingConfig(**values)
    raise TypeError("sampling 必须是 SamplingConfig、dict 或 None")


def load_seed_dataset(source) -> list[dict[str, Any]]:
    """加载预热/写入数据集：``{"prompt": ..., "output": ...}`` 记录。

    支持字段别名 prompt/user/query 与 output/response/assistant/text，
    以及可选 metadata 对象。接受 JSONL/JSON 路径、JSON 文本、dict 或
    dict 可迭代对象。
    """
    if isinstance(source, Mapping):
        return [dict(source)]
    if isinstance(source, (str, Path)):
        raw = str(source)
        path = Path(raw)
        if path.exists():
            if not path.is_file():
                raise ValueError(f"数据集路径不是文件: {path}")
            text = path.read_text(encoding="utf-8-sig")
            return _parse_seed_text(text, path.suffix.lower())
        if "\n" in raw or raw.lstrip().startswith(("{", "[")):
            return _parse_seed_text(raw)
        raise FileNotFoundError(f"找不到数据集文件: {raw}")
    if isinstance(source, Iterable):
        records = []
        for item in source:
            if not isinstance(item, Mapping):
                raise ValueError("数据集元素必须是 JSON object")
            records.append(dict(item))
        return records
    raise TypeError("dataset 必须是路径、JSON 文本、dict 或 dict 可迭代对象")


def _parse_seed_text(text: str, suffix: str = "") -> list[dict[str, Any]]:
    text = text.lstrip("﻿")
    stripped = text.strip()
    if not stripped:
        return []
    if suffix == ".json" or stripped.startswith("["):
        data = json.loads(text)
        if isinstance(data, Mapping):
            data = [data]
        if not isinstance(data, list):
            raise ValueError("JSON 数据集必须是对象或对象数组")
        return [dict(item) if isinstance(item, Mapping) else item for item in data]
    if stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, Mapping):
            return [dict(data)]
        if isinstance(data, list):
            return [dict(item) if isinstance(item, Mapping) else item for item in data]
        if data is not None:
            raise ValueError("JSON 数据集必须是对象或对象数组")
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_no} 行不是合法 JSON: {exc}") from exc
        if not isinstance(item, Mapping):
            raise ValueError(f"第 {line_no} 行必须是 JSON object")
        records.append(dict(item))
    return records


def validate_seed_record(record: Any, index: int = 0) -> tuple[str, str, dict[str, Any]]:
    """校验一条 ``{"prompt": ..., "output": ...}`` 记录（含字段别名）。"""
    if not isinstance(record, Mapping):
        raise ValueError("记录必须是 JSON object")
    prompt = record.get("prompt", record.get("user", record.get("query")))
    output = record.get(
        "output", record.get("response", record.get("assistant", record.get("text")))
    )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt/user/query 必须是非空字符串")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("output/response/assistant/text 必须是非空字符串")
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata 必须是 JSON object")
    return prompt, output, dict(metadata)


class StepCacheAsyncEngine:
    """StepCache 异步引擎（在调用方事件循环中运行）。"""

    def __init__(
        self,
        config: StepCacheConfig | Mapping[str, Any] | str,
        *,
        adapter: Optional[EngineAdapter] = None,
        store: Optional[CacheStore] = None,
    ) -> None:
        if isinstance(config, StepCacheConfig):
            self.config = config
        elif isinstance(config, str):
            self.config = StepCacheConfig()
            self.config.engine.model = config
        else:
            self.config = StepCacheConfig.from_dict(dict(config))
        self.config.validate()

        logging.basicConfig(level=getattr(logging, self.config.log_level, logging.WARNING))
        LOGGER.setLevel(getattr(logging, self.config.log_level, logging.WARNING))

        self._adapter_injected = adapter
        self._store_injected = store
        self.adapter: Optional[EngineAdapter] = adapter
        self.store: Optional[CacheStore] = store
        self.sketcher: Optional[Sketcher] = None
        self._started = False
        self._closed = False
        self.model_id: str = self.config.engine.model

    # ------------------------------------------------------------------ 生命周期

    async def start(self) -> "StepCacheAsyncEngine":
        if self._started:
            return self
        await self._ensure_adapter()
        await self._ensure_store()
        self._started = True
        LOGGER.info(
            "StepCache 就绪: model=%s engine=%s%s device=%s sketch=%s cache=%s mode=%s",
            self.model_id,
            self.adapter.engine_kind,
            (
                f"({self.adapter.engine_version})"
                if self.adapter.engine_version
                else ""
            ),
            self.adapter.model_device,
            self.sketcher.device,
            len(self.store),
            "read-only" if self.config.cache.read_only else "write",
        )
        return self

    async def _ensure_adapter(self) -> None:
        if self.adapter is not None:
            # 注入的适配器也可能需要显式启动
            starter = getattr(self.adapter, "start", None)
            if callable(starter):
                result = starter()
                if inspect.isawaitable(result):
                    await result
            return
        kind = self.config.engine.kind
        if kind == "local":
            adapter = LocalEngineAdapter(self.config.engine, sampling_cfg=self.config.sampling)
            await adapter.start()
        elif kind == "vllm":
            from .adapters.vllm_adapter import create_vllm_adapter

            adapter = await create_vllm_adapter(
                self.config.engine, probe_k=self.config.probe.probe_k
            )
        else:
            adapter = await _auto_create_adapter(self.config)
        self.adapter = adapter
        if not self.config.engine.model:
            inferred = getattr(self.adapter, "model_id", None)
            if inferred:
                self.config.engine.model = str(inferred)
                self.model_id = str(inferred)
        if not self.model_id:
            self.model_id = (
                self.config.engine.model
                or getattr(self.adapter, "model_id", None)
                or self.adapter.engine_kind
            )

    async def _ensure_store(self) -> None:
        cfg = self.config
        assert self.adapter is not None
        self.sketcher = Sketcher(cfg.probe, resolve_device_for(
            cfg.devices.stepping, self.adapter.model_device
        ))
        retrieval_device = resolve_device_for(
            cfg.devices.retrieval, self.adapter.model_device
        )
        probe_meta = {
            "sketch_dim": cfg.probe.sketch_dim,
            "sketch_seed": cfg.probe.sketch_seed,
            "probe_k": cfg.probe.probe_k,
        }
        if self.store is not None:
            if int(self.store.dim) != int(cfg.probe.sketch_dim):
                from .errors import DimensionMismatchError

                raise DimensionMismatchError(
                    f"注入的 CacheStore 维度 {self.store.dim} 与 probe.sketch_dim "
                    f"{cfg.probe.sketch_dim} 不一致"
                )
        elif cfg.cache.path:
            self.store = CacheStore.open(
                cfg.cache.path,
                cfg.probe.sketch_dim,
                cfg.cache,
                probe_meta=probe_meta,
                model_id=self.model_id,
                device=retrieval_device,
            )
        else:
            self.store = CacheStore(
                cfg.probe.sketch_dim,
                cfg.cache,
                probe_meta=probe_meta,
                model_id=self.model_id,
                device=retrieval_device,
            )

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.store is not None and not self.store.read_only:
                if self.config.cache.path:
                    self.store.save()
        except Exception as exc:
            LOGGER.error("保存 StepCache 缓存失败: %s", exc)
        if self.adapter is not None:
            try:
                await self.adapter.aclose()
            except Exception as exc:  # pragma: no cover
                LOGGER.error("关闭推理引擎失败: %s", exc)

    async def __aenter__(self) -> "StepCacheAsyncEngine":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    # ------------------------------------------------------------------ 提示编码

    def format_chat(self, messages) -> str:
        """把消息列表套用 tokenizer 的 chat template，返回待编码文本。"""
        assert self.adapter is not None
        msgs = _normalize_messages(messages)
        if self.config.system_prompt and (
            not msgs or msgs[0].get("role") != "system"
        ):
            msgs = [{"role": "system", "content": self.config.system_prompt}] + msgs

        tokenizer = self.adapter.tokenizer
        if not hasattr(tokenizer, "apply_chat_template"):
            raise ValueError(
                "当前 tokenizer 不支持 chat template；请使用 complete() 直接传入文本，"
                "或在 StepCacheConfig.chat_template 中提供模板"
            )
        if self.config.chat_template is None and getattr(
            tokenizer, "chat_template", None
        ) is None:
            raise ValueError(
                "tokenizer 没有 chat template；请使用 complete() 或配置 chat_template"
            )

        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.config.chat_template:
            kwargs["chat_template"] = self.config.chat_template
        try:
            rendered = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            if not self.config.chat_template:
                raise
            old = getattr(tokenizer, "chat_template", None)
            try:
                tokenizer.chat_template = self.config.chat_template
                rendered = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            finally:
                tokenizer.chat_template = old
        if not isinstance(rendered, str) or not rendered:
            raise ValueError("chat template 渲染结果为空")
        return rendered

    def _encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert self.adapter is not None
        ids = safe_encode(self.adapter.tokenizer, text, add_special_tokens)
        if not ids:
            raise ValueError("prompt 编码结果为空")
        return ids

    # ------------------------------------------------------------------ 生成 API（异步）

    async def stream_chat(self, messages, sampling=None) -> AsyncIterator[Event]:
        """按 chat template 生成，异步产出事件流。"""
        prompt_text = self.format_chat(messages)
        prompt_ids = self._encode(prompt_text, add_special_tokens=False)
        async for event in self._stream_ids(prompt_ids, prompt_text, sampling):
            yield event

    async def chat(self, messages, sampling=None) -> GenerationResult:
        result = None
        async for event in self.stream_chat(messages, sampling=sampling):
            if isinstance(event, DoneEvent):
                result = event.result
        if result is None:  # pragma: no cover
            raise StepCacheError("生成结束但未收到 DoneEvent")
        return result

    async def stream_complete(self, prompt: str, sampling=None) -> AsyncIterator[Event]:
        """按原始文本补全（不套 chat template）。"""
        if not isinstance(prompt, str):
            raise TypeError("prompt 必须是 str；对话请使用 chat()/stream_chat()")
        prompt_ids = self._encode(prompt, add_special_tokens=True)
        async for event in self._stream_ids(prompt_ids, prompt, sampling):
            yield event

    async def complete(self, prompt: str, sampling=None) -> GenerationResult:
        result = None
        async for event in self.stream_complete(prompt, sampling=sampling):
            if isinstance(event, DoneEvent):
                result = event.result
        if result is None:  # pragma: no cover
            raise StepCacheError("生成结束但未收到 DoneEvent")
        return result

    async def _stream_ids(
        self, prompt_ids: list[int], prompt_text: str, sampling
    ) -> AsyncIterator[Event]:
        assert self.adapter is not None and self.store is not None
        assert self.sketcher is not None
        if not self._started:
            await self.start()
        sampling_cfg = _merge_sampling(self.config.sampling, sampling)
        if self.config.engine.kind != "vllm" and sampling_cfg.no_repeat_ngram_size:
            pass  # 本地引擎支持
        session = StepCacheSession(
            self.config,
            self.adapter,
            self.store,
            self.sketcher,
            prompt_ids=prompt_ids,
            prompt_text=prompt_text,
            sampling=sampling_cfg,
        )
        async for event in session.run():
            yield event

    # ------------------------------------------------------------------ 预热写入（seed）

    async def seed_from_pairs(
        self,
        dataset,
        *,
        use_chat_template: bool = True,
        system_prompt: Optional[str] = None,
        max_samples: Optional[int] = None,
        dedupe: bool = True,
        strict: bool = False,
        dry_run: bool = False,
        save: bool = True,
        sampling=None,
        progress=None,
    ) -> SeedResult:
        """把 (提示, 输出) 数据对写入缓存库（生产预热路径）。

        每条记录：编码 prompt（默认套 chat template）→ 引擎前向并采样
        1 个 token，取该 token 携带的 top-K 输出分布作为存储键 → 输出
        文本（净化特殊 token）入库。**不生成答案本身**，也不更新模型参数。
        推理时相同意图的输出分布会命中这些条目并注入缓存内容。

        sampling:
            键取决于前向时的采样处理；默认沿用引擎采样配置。为保证键
            一致性，预热与线上服务应使用相同的采样配置。
        """
        assert self.adapter is not None and self.store is not None and self.sketcher is not None
        if self.store.read_only:
            raise StoreError("缓存库处于只读模式，无法写入")
        records = load_seed_dataset(dataset)
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < 1:
                raise ValueError("max_samples 必须 >= 1")
            records = records[:max_samples]
        total = len(records)
        session_id = f"seed-{uuid.uuid4().hex[:8]}"
        started = time.perf_counter()
        errors: list[str] = []
        record_ids: list[int] = []

        sampling_cfg = _merge_sampling(self.config.sampling, sampling)
        stored = 0
        skipped_empty = 0
        skipped_duplicate = 0
        failed = 0
        evictions_before = self.store._total_evictions
        seen: set[tuple[str, str]] = set()

        for index, raw_record in enumerate(records):
            def notify() -> None:
                if progress is not None:
                    progress(index + 1, total, stored)

            try:
                prompt_text, output_text, extra_metadata = validate_seed_record(
                    raw_record, index
                )
            except Exception as exc:
                failed += 1
                errors.append(f"#{index}: {exc}")
                if strict:
                    raise ValueError(f"第 {index + 1} 条预热记录无效: {exc}") from exc
                notify()
                continue

            clean_output = sanitize_memory_text(
                output_text,
                self.adapter.tokenizer,
                self.config.cache.extra_special_tokens,
                strip=True,
            )
            if not clean_output:
                skipped_empty += 1
                notify()
                continue
            dedupe_key = (prompt_text, clean_output)
            if dedupe and dedupe_key in seen:
                skipped_duplicate += 1
                notify()
                continue

            try:
                if use_chat_template:
                    messages: list[dict[str, str]] = []
                    if system_prompt:
                        messages.append({"role": "system", "content": system_prompt})
                    messages.append({"role": "user", "content": prompt_text})
                    rendered = self.format_chat(messages)
                    prompt_ids = self._encode(rendered, add_special_tokens=False)
                else:
                    body = (
                        f"{system_prompt}\n\n{prompt_text}"
                        if system_prompt
                        else prompt_text
                    )
                    prompt_ids = self._encode(body, add_special_tokens=True)
                if len(prompt_ids) + 1 > self.adapter.max_model_len:
                    raise ValueError(
                        f"prompt 长度 {len(prompt_ids)} 超过上限 "
                        f"{self.adapter.max_model_len}"
                    )
                if dry_run:
                    if dedupe:
                        seen.add(dedupe_key)
                    notify()
                    continue

                key_sketch = await self._probe_key(prompt_ids, sampling_cfg)
                if key_sketch is None:
                    raise ValueError("引擎未返回 logprobs，无法构造存储键")

                metadata = dict(extra_metadata)
                metadata.update(
                    {
                        "source": "seed",
                        "seed_session": session_id,
                        "dataset_index": index,
                        "chat_template": bool(use_chat_template),
                        "prompt_preview": prompt_text[:200],
                    }
                )
                record = await asyncio.to_thread(
                    lambda: self.store.add(
                        key_sketch,
                        clean_output,
                        session_id=session_id,
                        step_index=index,
                        token_count=0,
                        metadata=metadata,
                        autosave=False,
                    )
                )
                record_ids.append(record.id)
                stored += 1
                if dedupe:
                    seen.add(dedupe_key)
            except Exception as exc:
                failed += 1
                errors.append(f"#{index}: {exc}")
                if strict:
                    raise RuntimeError(f"第 {index + 1} 条预热记录失败: {exc}") from exc
                LOGGER.warning("预热记录 #%d 失败: %s", index + 1, exc)
            notify()

        if not dry_run and save and not self.store.read_only and self.config.cache.path:
            self.store.save()

        stats = SeedStats(
            total=total,
            stored=stored,
            skipped_empty=skipped_empty,
            skipped_duplicate=skipped_duplicate,
            failed=failed,
            evictions=self.store._total_evictions - evictions_before,
            elapsed_seconds=time.perf_counter() - started,
            dry_run=bool(dry_run),
        )
        return SeedResult(
            session_id=session_id, stats=stats, errors=errors, record_ids=record_ids
        )

    async def _probe_key(self, prompt_ids: list[int], sampling_cfg: SamplingConfig):
        """对 prompt 做一次 1-token 前向，取首个 token 的输出分布作为键。"""
        assert self.adapter is not None
        params = AdapterSampling(
            max_tokens=1,
            temperature=(
                0.0 if not sampling_cfg.do_sample else sampling_cfg.temperature
            ),
            top_p=sampling_cfg.top_p,
            top_k=sampling_cfg.top_k,
            min_p=sampling_cfg.min_p,
            repetition_penalty=sampling_cfg.repetition_penalty,
            no_repeat_ngram_size=sampling_cfg.no_repeat_ngram_size,
            seed=sampling_cfg.seed,
            stop=(),
            stop_token_ids=(),
            logprobs=self.config.probe.probe_k,
        )
        request_id = f"stepcache-probe-{uuid.uuid4().hex[:10]}"
        handle = await self.adapter.submit(list(prompt_ids), params, request_id)
        key = None
        try:
            while True:
                chunk = await handle.next_chunk()
                if chunk is None:
                    break
                if chunk.token_ids and chunk.logprobs and chunk.logprobs[0]:
                    key = self.sketcher.sketch(chunk.logprobs[0])
                    break
                if chunk.finish_reason is not None:
                    break
        finally:
            try:
                await handle.abort()
            except Exception:  # pragma: no cover
                pass
        return key

    async def warmup(
        self,
        prompts: Sequence[str],
        *,
        sampling=None,
        use_chat_template: bool = True,
        system_prompt: Optional[str] = None,
        save: bool = True,
    ) -> list[GenerationResult]:
        """用真实生成预热缓存库（写入模式逐条生成并入库步骤）。

        与 ``seed_from_pairs`` 互补：seed 适合"已知问答对"，warmup 适合
        "只有 prompt 清单、希望按真实输出填充缓存"。
        """
        assert self.store is not None
        results: list[GenerationResult] = []
        for prompt in prompts:
            if use_chat_template:
                messages: list[dict[str, str]] = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                result = await self.chat(messages, sampling=sampling)
            else:
                result = await self.complete(prompt, sampling=sampling)
            results.append(result)
        if save and not self.store.read_only and self.config.cache.path:
            self.store.save()
        return results

    # ------------------------------------------------------------------ 维护/统计

    async def purge_before(self, cutoff: float) -> PurgeResult:
        """删除时间戳早于 cutoff 的所有条目（单次清理）。"""
        assert self.store is not None
        return await asyncio.to_thread(self.store.purge_before, float(cutoff))

    async def save(self) -> None:
        assert self.store is not None
        if self.store.read_only:
            LOGGER.debug("缓存库处于只读模式，跳过保存")
            return
        if self.config.cache.path:
            await asyncio.to_thread(self.store.save)

    async def stats(self) -> dict[str, Any]:
        assert self.store is not None
        info = await asyncio.to_thread(self.store.info)
        info["engine_kind"] = self.adapter.engine_kind if self.adapter else None
        info["engine_version"] = self.adapter.engine_version if self.adapter else None
        info["model_id"] = self.model_id
        info["retrieval_mode"] = self.config.retrieval.mode
        info["max_hold_tokens"] = self.config.retrieval.max_hold_tokens
        return info

    # ------------------------------------------------------------------ 校准

    async def profile(
        self,
        prompt: Optional[str] = None,
        messages=None,
        max_new_tokens: int = 64,
        sampling=None,
    ) -> ProfileResult:
        """无检索、无注入地跑一段生成，采集相邻 token 的草图余弦相似度。

        用于 ``stepcache calibrate`` 估计步骤边界阈值与检索阈值。
        """
        assert self.adapter is not None and self.sketcher is not None
        if messages is not None:
            prompt_text = self.format_chat(messages)
            prompt_ids = self._encode(prompt_text, add_special_tokens=False)
        else:
            if not isinstance(prompt, str) or not prompt:
                raise ValueError("profile 需要非空 prompt 或 messages")
            prompt_text = prompt
            prompt_ids = self._encode(prompt, add_special_tokens=True)
        sampling_cfg = _merge_sampling(self.config.sampling, sampling)
        sampling_cfg = replace(sampling_cfg, max_new_tokens=int(max_new_tokens))

        params = AdapterSampling(
            max_tokens=max(1, sampling_cfg.max_new_tokens),
            temperature=(
                0.0 if not sampling_cfg.do_sample else sampling_cfg.temperature
            ),
            top_p=sampling_cfg.top_p,
            top_k=sampling_cfg.top_k,
            min_p=sampling_cfg.min_p,
            repetition_penalty=sampling_cfg.repetition_penalty,
            no_repeat_ngram_size=sampling_cfg.no_repeat_ngram_size,
            seed=sampling_cfg.seed,
            stop=sampling_cfg.stop_strings,
            stop_token_ids=sampling_cfg.eos_token_ids,
            logprobs=self.config.probe.probe_k,
        )
        request_id = f"stepcache-profile-{uuid.uuid4().hex[:10]}"
        handle = await self.adapter.submit(list(prompt_ids), params, request_id)
        ctx = list(prompt_ids)
        token_ids: list[int] = []
        sketches: list[Any] = []
        similarities: list[Optional[float]] = []
        previous = None
        finish_reason = "max_new_tokens"
        try:
            while len(token_ids) < sampling_cfg.max_new_tokens:
                chunk = await handle.next_chunk()
                if chunk is None:
                    finish_reason = "eos"
                    break
                for idx, token in enumerate(chunk.token_ids):
                    sketch = self.sketcher.sketch(
                        chunk.logprobs[idx] if idx < len(chunk.logprobs) else None
                    )
                    sim = self.sketcher.cosine(previous, sketch)
                    similarities.append(sim)
                    previous = sketch
                    sketches.append(sketch)
                    token_ids.append(int(token))
                    ctx.append(int(token))
                if chunk.finish_reason is not None:
                    finish_reason = chunk.finish_reason or "stop"
                    break
        finally:
            try:
                await handle.abort()
            except Exception:  # pragma: no cover
                pass

        token_texts = [
            safe_decode(self.adapter.tokenizer, [t], skip_special_tokens=True)
            for t in token_ids
        ]
        stacked = _stack_sketches(sketches, self.config.probe.sketch_dim)
        return ProfileResult(
            text=safe_decode(self.adapter.tokenizer, token_ids, skip_special_tokens=True),
            token_ids=token_ids,
            token_texts=token_texts,
            sketch_similarities=similarities,
            sketches=stacked,
            finish_reason=finish_reason,
        )


def resolve_device_for(requested: str, inherit: str) -> str:
    """解析设备配置：``inherit`` 继承模型设备，``auto`` 选最佳设备。"""
    from .utils import resolve_torch_device

    requested = (requested or "inherit").strip().lower()
    if requested == "inherit":
        return inherit or "cpu"
    return resolve_torch_device(requested)


def _stack_sketches(sketches: list[Any], dim: int):
    if not sketches:
        return np.empty((0, dim), dtype=np.float32)
    first = sketches[0]
    if hasattr(first, "detach"):  # torch
        import torch

        return torch.stack([s.detach().to(torch.float32).reshape(-1) for s in sketches])
    return np.stack([np.asarray(s, dtype=np.float32).reshape(-1) for s in sketches])


async def _auto_create_adapter(config: StepCacheConfig) -> EngineAdapter:
    """``engine.kind="auto"``：可导入 vLLM 时用它（失败则错误明确传播，
    不静默退回本地引擎——避免实际引擎与预期不符）；否则退回本地引擎。"""
    try:
        import vllm  # noqa: F401

        has_vllm = True
    except Exception:
        has_vllm = False
    if has_vllm:
        from .adapters.vllm_adapter import create_vllm_adapter

        return await create_vllm_adapter(
            config.engine, probe_k=config.probe.probe_k
        )
    adapter = LocalEngineAdapter(config.engine, sampling_cfg=config.sampling)
    await adapter.start()
    return adapter


# ----------------------------------------------------------------------------
# 同步门面
# ----------------------------------------------------------------------------


class StepCacheEngine:
    """StepCache 同步引擎：后台事件循环线程驱动 :class:`StepCacheAsyncEngine`。

    适合脚本、CLI 与离线测试。服务部署请直接用异步引擎
    （参考 examples/cache_service.py）。
    """

    def __init__(
        self,
        config: StepCacheConfig | Mapping[str, Any] | str,
        *,
        adapter: Optional[EngineAdapter] = None,
        store: Optional[CacheStore] = None,
    ) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="stepcache-loop", daemon=True
        )
        self._thread.start()
        self._core = StepCacheAsyncEngine(config, adapter=adapter, store=store)
        self._closed = False
        try:
            self._run_coro(self._core.start(), timeout=None)
        except BaseException:
            self._shutdown_loop()
            raise

    # ------------------------------------------------------------------ 循环桥接

    def _run_coro(self, coro, timeout: Optional[float]):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout)

    def _shutdown_loop(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:  # pragma: no cover
            pass
        self._thread.join(timeout=5.0)
        try:
            self._loop.close()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ 属性

    @property
    def config(self) -> StepCacheConfig:
        return self._core.config

    @property
    def store(self) -> CacheStore:
        assert self._core.store is not None
        return self._core.store

    @property
    def adapter(self) -> EngineAdapter:
        assert self._core.adapter is not None
        return self._core.adapter

    @property
    def model_id(self) -> str:
        return self._core.model_id

    # ------------------------------------------------------------------ 生成 API（同步）

    def stream_chat(self, messages, sampling=None) -> Iterator[Event]:
        return self._iterate(self._core.stream_chat(messages, sampling=sampling))

    def chat(self, messages, sampling=None) -> GenerationResult:
        return self._collect(self._core.stream_chat(messages, sampling=sampling))

    def stream_complete(self, prompt: str, sampling=None) -> Iterator[Event]:
        return self._iterate(self._core.stream_complete(prompt, sampling=sampling))

    def complete(self, prompt: str, sampling=None) -> GenerationResult:
        return self._collect(self._core.stream_complete(prompt, sampling=sampling))

    def _iterate(self, agen: AsyncIterator[Event]) -> Iterator[Event]:
        queue: "asyncio.Queue[Optional[Event]]" = asyncio.Queue(maxsize=1024)

        async def _pump() -> None:
            try:
                async for event in agen:
                    await queue.put(event)
            except Exception as exc:
                await queue.put(exc)
            finally:
                await queue.put(None)

        task = asyncio.run_coroutine_threadsafe(_pump(), self._loop)
        try:
            while True:
                item = self._run_coro(queue.get(), timeout=None)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            if not task.done():
                task.cancel()

    def _collect(self, agen: AsyncIterator[Event]) -> GenerationResult:
        result = None
        for event in self._iterate(agen):
            if isinstance(event, DoneEvent) and not isinstance(
                event.result, _SentinelResult
            ):
                result = event.result
        if result is None:  # pragma: no cover
            raise StepCacheError("生成结束但未收到 DoneEvent")
        return result

    # ------------------------------------------------------------------ 预热/维护（同步）

    def seed_from_pairs(self, dataset, **kwargs) -> SeedResult:
        return self._run_coro(self._core.seed_from_pairs(dataset, **kwargs), timeout=None)

    def warmup(self, prompts, **kwargs) -> list[GenerationResult]:
        return self._run_coro(self._core.warmup(prompts, **kwargs), timeout=None)

    def purge_before(self, cutoff: float) -> PurgeResult:
        return self._run_coro(self._core.purge_before(cutoff), timeout=None)

    def save(self) -> None:
        self._run_coro(self._core.save(), timeout=None)

    def stats(self) -> dict[str, Any]:
        return self._run_coro(self._core.stats(), timeout=None)

    def profile(self, prompt=None, messages=None, max_new_tokens: int = 64, sampling=None):
        return self._run_coro(
            self._core.profile(
                prompt=prompt,
                messages=messages,
                max_new_tokens=max_new_tokens,
                sampling=sampling,
            ),
            timeout=None,
        )

    # ------------------------------------------------------------------ 生命周期

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._run_coro(self._core.aclose(), timeout=30.0)
        except Exception as exc:
            LOGGER.error("关闭 StepCache 失败: %s", exc)
        finally:
            self._shutdown_loop()

    def __enter__(self) -> "StepCacheEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _SentinelResult:  # pragma: no cover - 流结束哨兵
    pass
